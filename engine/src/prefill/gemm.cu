// src/prefill/gemm.cu - see include/strata/prefill/gemm.hpp.
#include "strata/prefill/gemm.hpp"
#include "dense_dp4a.cuh"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/core/arch_defaults.hpp"   // prompt_f16_resolve (inline)
#include "strata/core/emulate.hpp"
#include "strata/core/r9700_q4_pf.hpp"


#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
// After <cuda_runtime.h>: gemm_r9700.inc uses the CUDA names (cudaGetDevice, cudaSuccess, cudaStream_t and
// the <<<>>> launch). In a HIP build those come from platform/hip_compat/strata_hip.h, which
// <cuda_runtime.h> pulls in - so included before it, the file does not compile in ANY HIP build.
#include "gemm_r9700.inc"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/prefill/dense_fp4_tc.hpp"
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
#ifdef STRATA_RTX30_CUDA
#include "gemm_ampere_i8.cuh"
#endif  // STRATA_RTX30_CUDA
#include "gemm_mxfp8.cuh"
#endif

#include <algorithm>
#include <atomic>


#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>



namespace strata::prefill {
namespace {
// Per-row symmetric FP16 -> INT8 quantization + in-place INT32 -> FP32 rescale for STRATA_PF_GEMM_W8A8=1.
__device__ __forceinline__ unsigned f16x2_nonfinite(uint32_t u) {
    return (((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u)) ? 1u : 0u;
}

__global__ void quant_f16_to_i8_rows_kernel(const __half* __restrict__ src, int8_t* __restrict__ dst,
                                            float* __restrict__ scales, int64_t rows, int64_t cols) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const __half* sr = src + r * cols;
    int8_t* dr = dst + r * cols;
    __shared__ float sm[8];
    __shared__ unsigned sm_bad[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (cols == 2048 || cols == 4096) {
        // Fast single-pass register path: 256 threads x 8 (or 16) halves via uint4 loads (halves DRAM reads).
        const int n_u4 = (cols == 2048) ? 1 : 2;
        const uint4* sr8 = reinterpret_cast<const uint4*>(sr);
        uint2* dr8 = reinterpret_cast<uint2*>(dr);
        float v[16];
        float amax = 0.0f;
        unsigned bad = 0u;
#pragma unroll
        for (int k = 0; k < n_u4; ++k) {
            const uint4 raw = sr8[k * 256 + threadIdx.x];
            bad |= f16x2_nonfinite(raw.x) | f16x2_nonfinite(raw.y) | f16x2_nonfinite(raw.z) | f16x2_nonfinite(raw.w);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
            v[k * 8 + 0] = f0.x; v[k * 8 + 1] = f0.y; v[k * 8 + 2] = f1.x; v[k * 8 + 3] = f1.y;
            v[k * 8 + 4] = f2.x; v[k * 8 + 5] = f2.y; v[k * 8 + 6] = f3.x; v[k * 8 + 7] = f3.y;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned warp_bad = __any_sync(0xffffffffu, bad != 0u) ? 1u : 0u;
        if (lane == 0) {
            sm[warp] = amax;
            sm_bad[warp] = warp_bad;
        }
        __syncthreads();
        if (warp == 0) {
            amax = lane < 8 ? sm[lane] : 0.0f;
            const unsigned b = lane < 8 ? sm_bad[lane] : 0u;
            for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const unsigned row_bad = __any_sync(0xffffffffu, b != 0u) ? 1u : 0u;
            if (lane == 0) {
                sm[0] = amax;
                sm_bad[0] = row_bad;
            }
        }
        __syncthreads();
        const bool nonfinite = sm_bad[0] != 0u;
        const float row_amax = sm[0];
        const float scale = nonfinite ? __int_as_float(0x7fc00000) : (row_amax / 127.0f);
        const float inv = (!nonfinite && row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        if (threadIdx.x == 0) scales[r] = scale;
#pragma unroll
        for (int k = 0; k < n_u4; ++k) {
            uint2 out = make_uint2(0u, 0u);
            if (!nonfinite) {
                char4 c0, c1;
                c0.x = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 0] * inv)));
                c0.y = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 1] * inv)));
                c0.z = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 2] * inv)));
                c0.w = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 3] * inv)));
                c1.x = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 4] * inv)));
                c1.y = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 5] * inv)));
                c1.z = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 6] * inv)));
                c1.w = (signed char) max(-127, min(127, __float2int_rn(v[k * 8 + 7] * inv)));
                out.x = *reinterpret_cast<const uint32_t*>(&c0);
                out.y = *reinterpret_cast<const uint32_t*>(&c1);
            }
            dr8[k * 256 + threadIdx.x] = out;
        }
        return;
    }
    float amax = 0.0f;
    unsigned bad = 0u;
    const int64_t cols2 = cols >> 1;
    const uint32_t* sr2u = reinterpret_cast<const uint32_t*>(sr);
    for (int64_t i = threadIdx.x; i < cols2; i += blockDim.x) {
        const uint32_t raw = sr2u[i];
        bad |= f16x2_nonfinite(raw);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&raw));
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const unsigned warp_bad = __any_sync(0xffffffffu, bad != 0u) ? 1u : 0u;
    if (lane == 0) {
        sm[warp] = amax;
        sm_bad[warp] = warp_bad;
    }
    __syncthreads();
    if (warp == 0) {
        amax = lane < 8 ? sm[lane] : 0.0f;
        const unsigned b = lane < 8 ? sm_bad[lane] : 0u;
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned row_bad = __any_sync(0xffffffffu, b != 0u) ? 1u : 0u;
        if (lane == 0) {
            sm[0] = amax;
            sm_bad[0] = row_bad;
        }
    }
    __syncthreads();
    const bool nonfinite = sm_bad[0] != 0u;
    const float row_amax = sm[0];
    const float scale = nonfinite ? __int_as_float(0x7fc00000) : (row_amax / 127.0f);
    const float inv = (!nonfinite && row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (threadIdx.x == 0) scales[r] = scale;
    const int64_t cols4 = cols >> 2;
    const uint2* sr4 = reinterpret_cast<const uint2*>(sr);
    char4* dr4 = reinterpret_cast<char4*>(dr);
    for (int64_t i = threadIdx.x; i < cols4; i += blockDim.x) {
        char4 out = make_char4(0, 0, 0, 0);
        if (!nonfinite) {
            const uint2 raw = sr4[i];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            out.x = (signed char) max(-127, min(127, __float2int_rn(f0.x * inv)));
            out.y = (signed char) max(-127, min(127, __float2int_rn(f0.y * inv)));
            out.z = (signed char) max(-127, min(127, __float2int_rn(f1.x * inv)));
            out.w = (signed char) max(-127, min(127, __float2int_rn(f1.y * inv)));
        }
        dr4[i] = out;
    }
}

__global__ void w8a8_rescale_i32_to_f32_kernel(float* __restrict__ Y, const float* __restrict__ w_scale,
                                               const float* __restrict__ x_scale, int64_t T, int64_t N, int64_t ldy) {
    const int64_t n4 = N >> 2;
    const int64_t c4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float4 ws = reinterpret_cast<const float4*>(w_scale)[c4];
    for (int64_t t = blockIdx.y; t < T; t += gridDim.y) {
        const float xs = x_scale[t];
        float* row = Y + t * ldy + (c4 << 2);
        const int4 iv = *reinterpret_cast<const int4*>(row);
        float4 fv;
        fv.x = (float) iv.x * ws.x * xs;
        fv.y = (float) iv.y * ws.y * xs;
        fv.z = (float) iv.z * ws.z * xs;
        fv.w = (float) iv.w * ws.w * xs;
        *reinterpret_cast<float4*>(row) = fv;
    }
}

bool w8a8_arch_ok() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> ready[64];   // 0 = unchecked, 1 = ok (sm_75+), -1 = unsupported
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int major = 0, minor = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        (major > 7 || (major == 7 && minor >= 5));
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

bool run_w8a8_f16_prequant(cublasHandle_t handle, cudaStream_t stream, const int8_t* X_i8, const float* X_scale,
                           const int8_t* W_i8, const float* W_scale, float* Y, int64_t T, int64_t N, int64_t K,
                           int64_t ldy) {
    if (handle == nullptr || X_i8 == nullptr || X_scale == nullptr || W_i8 == nullptr || W_scale == nullptr ||
        Y == nullptr)
        return false;
    if (T <= 0 || N <= 0 || K <= 0 || (N & 3) != 0 || (K & 3) != 0) return false;
    if (ldy <= 0) ldy = N;
    if ((ldy & 3) != 0 || T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX) return false;
    if ((((uintptr_t) X_i8 | (uintptr_t) X_scale | (uintptr_t) W_i8 | (uintptr_t) W_scale | (uintptr_t) Y) & 15u) != 0)
        return false;
    const int32_t i1 = 1, i0 = 0;
    const cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &i1,
        W_i8, CUDA_R_8I, (int) K, X_i8, CUDA_R_8I, (int) K, &i0, Y, CUDA_R_32I, (int) ldy,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        (void) cudaGetLastError();
        return false;
    }
    const int64_t n4 = N >> 2;
    const dim3 grid((unsigned) ((n4 + 255) / 256), (unsigned) std::min<int64_t>(T, 65535));
    w8a8_rescale_i32_to_f32_kernel<<<grid, 256, 0, stream>>>(Y, W_scale, X_scale, T, N, ldy);
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

bool run_w8a8_f16(cublasHandle_t handle, cudaStream_t stream, const uint16_t* X, const int8_t* W_i8,
                  const float* W_scale, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, void* x_scratch,
                  size_t x_scratch_bytes) {
    if (handle == nullptr || X == nullptr || W_i8 == nullptr || W_scale == nullptr || Y == nullptr ||
        x_scratch == nullptr)
        return false;
    if (T <= 0 || N <= 0 || K <= 0 || (N & 3) != 0 || (K & 3) != 0) return false;
    if (ldy <= 0) ldy = N;
    if ((ldy & 3) != 0 || T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX) return false;
    if ((((uintptr_t) X | (uintptr_t) W_i8 | (uintptr_t) W_scale | (uintptr_t) Y | (uintptr_t) x_scratch) & 15u) != 0)
        return false;
    const size_t x_i8_bytes = ((size_t) T * (size_t) K + 255u) & ~size_t(255u);
    const size_t x_s_bytes = (size_t) T * sizeof(float);
    if (x_i8_bytes + x_s_bytes > x_scratch_bytes) return false;
    int8_t* X_i8 = static_cast<int8_t*>(x_scratch);
    float* X_scale = reinterpret_cast<float*>(static_cast<uint8_t*>(x_scratch) + x_i8_bytes);
    quant_f16_to_i8_rows_kernel<<<(unsigned) T, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(X), X_i8, X_scale, T, K);
    if (cudaGetLastError() != cudaSuccess) return false;
    return run_w8a8_f16_prequant(handle, stream, X_i8, X_scale, W_i8, W_scale, Y, T, N, K, ldy);
}
}  // namespace

void gemm_set_f16_range(bool on) {
    (void) on;
}
bool gemm_f16_range_read(float max_abs[2], unsigned long long over[2], bool reset) {
    (void) max_abs; (void) over; (void) reset;
    return false;
}

namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d\n", what, (int) s);
        std::exit(1);
    }
}

// #247/#325: on Windows (seen on gfx1201), hipBLAS can return success with the correct BF16/FP16 product for some
// shapes (hc up once T >= 96, the router) and still leave hipErrorInvalidValue set, which the next kernel's error
// check turns into an exit. The multiply has finished, so that one stale error is cleared after a GEMM that succeeded;
// any other error still stops the engine. Windows only: on Linux a stale hipErrorInvalidValue is a real error from
// an earlier call and keeps being reported. A no-op everywhere else (CUDA compiles none of it).
#define STRATA_ABSORB_HIPBLAS_STICKY(what) ((void) 0)

// A setup call whose failure the engine survives (the handle keeps its defaults), as before #240 - but said.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d (continuing)\n", what, (int) s);
}



}  // namespace

bool prompt_f16() {
    return false;
}

// A padded X (ldx > K) no kernel took: its rows copied to a contiguous FP16 buffer of stride K.  Grown, never shrunk
// (one buffer per Gemm; a padded X only arrives from STRATA_PF_PAD's producers).  One 2-D copy: the same values, and
// the ordinary paths below then read them exactly as if the producer had written them unpadded.
const uint16_t* Gemm::unpad_x(const uint16_t* X, int64_t T, int64_t K, int64_t ldx) {
    if (X == nullptr || T <= 0 || K <= 0 || ldx <= K) return nullptr;
    const int64_t need = T * K;
    if (need > unpadded_x_elems_) {
        if (unpadded_x_ != nullptr) { cudaFree(unpadded_x_); unpadded_x_ = nullptr; unpadded_x_elems_ = 0; }
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) need * sizeof(uint16_t)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        unpadded_x_ = (uint16_t*) p;
        unpadded_x_elems_ = need;
    }
    if (cudaMemcpy2DAsync(unpadded_x_, (size_t) K * sizeof(uint16_t), X, (size_t) ldx * sizeof(uint16_t),
                          (size_t) K * sizeof(uint16_t), (size_t) T, cudaMemcpyDeviceToDevice,
                          (cudaStream_t) stream_) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return unpadded_x_;
}

bool gemm_dequant_side() {
    static const bool on = [] { const char* v = std::getenv("STRATA_DEQUANT_SIDE"); return v && v[0] == '1'; }();
    return on;
}

Gemm::~Gemm() {
    for (W16Entry& e : w16_) if (e.d) (void) cudaFree(e.d);
    for (WCatEntry& e : wcat_) if (e.d) (void) cudaFree(e.d);
    for (W8A8Entry& e : w8a8_) if (e.wi8) (void) cudaFree(e.wi8);
    if (w8a8_x_buf_) (void) cudaFree(w8a8_x_buf_);
    for (void* e : side_ready_)
        if (e) (void) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : side_free_)
        if (e) (void) cudaEventDestroy((cudaEvent_t) e);
    if (side_stream_) (void) cudaStreamDestroy((cudaStream_t) side_stream_);
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    delete static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
#ifdef STRATA_RTX30_CUDA
    delete static_cast<strata::prefill::ampere_i8::State*>(ampere_i8_state_);
#endif  // STRATA_RTX30_CUDA
#endif
#ifdef STRATA_RTX30_CUDA
    if (q81_buf_) cudaFree(q81_buf_);
#endif  // STRATA_RTX30_CUDA
    if (handle_nows_) cublasDestroy((cublasHandle_t) handle_nows_);
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (tc_w_) cudaFree(tc_w_);
    if (tc_x_) cudaFree(tc_x_);
    if (unpadded_x_) cudaFree(unpadded_x_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    return true;
}

#ifdef STRATA_RTX30_CUDA
void Gemm::invalidate_x_cache() {
    ++x_epoch_;
    q81_x_ = nullptr;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    w8a8_x_ptr_ = nullptr;
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if (ampere_i8_state_) {
        static_cast<strata::prefill::ampere_i8::State*>(ampere_i8_state_)->invalidate_x();
    }
#endif
}

#endif  // STRATA_RTX30_CUDA
void Gemm::set_stream(void* stream, void* side_override) {
    stream_ = stream;
    side_stream_override_ = side_override;
#ifdef STRATA_RTX30_CUDA
    invalidate_x_cache();
#endif  // STRATA_RTX30_CUDA
    if (handle_ != nullptr) {
        auto h = (cublasHandle_t) handle_;
        note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
        // cublasSetStream resets the workspace on both entry and return.
        note(cublasSetWorkspace(h, workspace_, ws_bytes_), "cublasSetWorkspace");
    }
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
#ifdef STRATA_RTX30_CUDA
    invalidate_x_cache();
#endif  // STRATA_RTX30_CUDA
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if (mxfp8_state_) {
        static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_)->rebind_ws(workspace_, ws_bytes);
    }
#ifdef STRATA_RTX30_CUDA
    if (ampere_i8_state_) {
        static_cast<strata::prefill::ampere_i8::State*>(ampere_i8_state_)->rebind_ws(workspace_, ws_bytes);
    }
#endif  // STRATA_RTX30_CUDA
#endif
}

bool Gemm::set_dequant_side(uint16_t* scratch2, std::string& err) {
    side_scratch_ = scratch2;
    side_cur_ = 0;
    if (scratch2 == nullptr) return true;
    if (side_stream_ == nullptr) {   // once: the stream and the four events outlive every rebind
        cudaStream_t s = nullptr;
        if (const cudaError_t e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking); e != cudaSuccess) {
            err = std::string("prefill gemm: dequant side stream: ") + cudaGetErrorString(e);
            side_scratch_ = nullptr;
            return false;
        }
        side_stream_ = s;
        for (int i = 0; i < 2; ++i) {
            cudaEvent_t r = nullptr, f = nullptr;
            const bool made = cudaEventCreateWithFlags(&r, cudaEventDisableTiming) == cudaSuccess &&
                              cudaEventCreateWithFlags(&f, cudaEventDisableTiming) == cudaSuccess;
            side_ready_[i] = r;   // kept even on a failure: the destructor frees what was made
            side_free_[i] = f;
            if (!made) {
                err = "prefill gemm: dequant side events";
                side_scratch_ = nullptr;
                return false;
            }
        }
    }
    // both scratches are free once what the compute stream holds now is done (a rebind follows a stream sync, so
    // this is belt and braces; a wait on an event never recorded would pass anyway)
    for (int i = 0; i < 2; ++i)
        (void) cudaEventRecord((cudaEvent_t) side_free_[i], (cudaStream_t) stream_);
    return true;
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    // #240: every failure names the call and the real status, so "no VRAM" can be told from a broken install
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    ws_bytes_ = ws;
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

// ---- below sm_80: BF16 GEMMs without BF16 tensor cores (PR #655, #540, #395) ----------------------------------------
// Turing and Volta have no BF16 tensor cores: cublasGemmEx on CUDA_R_16BF inputs falls back to a SIMT fp32 kernel
// (magma_sgemmEx), a fifth of a 4K prompt on an RTX 2080 Ti (#655) and ~10% of a V100's prompt (#540).  BF16 -> FP16
// is exact for every value inside FP16's normal range (the 7-bit mantissa fits in 10 bits); weights and normalized
// activations sit there.  With the FP16 path, the weight is converted once per call and the activations in row
// slices, into the instance's own buffers, and the product runs as the FP16 GEMM (fp32 accumulate) on the tensor
// cores.  Finite values beyond FP16's range are clamped to +-65504 (#540) instead of becoming Inf.  A beta = 1
// product (STRATA_PREFILL_BF16X2's remainder, ~2^-9 of the original, deep in FP16's subnormal band) keeps cuBLAS.
//   Default: on for compute capability 7.0 - 7.4 (Volta: only the experimental STRATA_EXPERIMENTAL_SM60 build runs
//   there), OFF for 7.5 (RTX 20 in the ready-made engine: the sums round differently, so it is opt-in until it has
//   been gated).  STRATA_BF16_TC=1 / =0 turns it on / off on any 7.x card (=2, a test mode: on any card).
// Pascal (6.x) has no tensor cores and cuBLAS has no BF16 GEMM for it (#395, measured NOT_SUPPORTED on a P40): both
// operands are widened to fp32 by an exact shift and the product is cublasSgemm with the same fp32 accumulator.
namespace {
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float f = __uint_as_float((uint32_t) in[i] << 16);
        if (f > 65504.0f && !isinf(f)) f = 65504.0f;
        else if (f < -65504.0f && !isinf(f)) f = -65504.0f;
        out[i] = __float2half_rn(f);
    }
}
void bf16_to_f16(const uint16_t* in, uint16_t* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, reinterpret_cast<__half*>(out), n);
}
#if defined(STRATA_EXPERIMENTAL_SM60)   // Pascal runs only the experimental build
__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
void bf16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
#endif
// The current device's compute capability as 10 * major + minor, per device (a layer split can mix cards); 0: not
// known, read as "not an old card" so a failed query keeps the cuBLAS BF16 call.
int current_cc() {
    static std::atomic<int> cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    int v = cc[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        v = strata::cc_of(major, minor);
        cc[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}
// 0: cuBLAS's BF16 GEMM, 1: through FP16 (tensor cores), 2: through FP32 (Pascal)
int bf16_path() {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_BF16_TC");
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : -1;
    }();
    const int cc = current_cc();
    if (forced == 2 && cc > 0) return 1;   // a test mode: the FP16 path on any card (gemm_bf16_parity on sm_80+)
    if (cc <= 0 || cc >= 80) return 0;
    if (cc < 70) return 2;
    if (forced >= 0) return forced != 0 ? 1 : 0;
    return cc < 75 ? 1 : 0;
}
bool grow(uint16_t*& p, int64_t& have, int64_t want) {   // `have`, `want`: 2-byte elements
    if (have >= want) return true;
    if (p) cudaFree(p);
    p = nullptr;
    have = 0;
    if (cudaMalloc((void**) &p, (size_t) want * 2) != cudaSuccess) { cudaGetLastError(); p = nullptr; return false; }
    have = want;
    return true;
}
constexpr int64_t kXSliceElems = 16ll << 20;   // 32 MiB of FP16 activations per slice (64 MiB as fp32)

#if defined(STRATA_EXPERIMENTAL_SM60)
// ---- Pascal, opt-in (STRATA_DENSE_F32=1): the dense projections' FP16-operand GEMMs as cublasSgemm ----------------
// Measured on a Tesla P40 (sm_61) with cuBLAS 12.4.5.8 (bench/results/2026-10-12-p40-sm61-kernels).  For FP16
// operands with FP32 sums cuBLAS has two Maxwell kernels there, maxwell_sgemm_fp16_64x64 and _32x128, and picks the
// slow one for most chunk sizes: the 10240 x 2560 qkv projection runs at 7.6 TFLOPS for T 7030-7040 and at 4.3 from
// T 7041 (49 -> 85 ms), and at 4.3-4.6 for two thirds of the T between 256 and 8192; the 12288-row query projection
// likewise.  A 7K-token prompt reads in 16.3 or 19.5 s by its token count.  cublasSgemm on FP32 copies
// (maxwell_sgemm_128x64) runs at 8.4-9.8 TFLOPS for every T from 512 (6.7+ from 256).  The copies are exact
// (FP16 -> FP32), and for the shapes and sizes taken here the two kernels add every output's products in the same
// order: the result is bitwise the cuBLAS FP16 call's (gemm_f32_parity: 5,201 chunk sizes on a P40 with cuBLAS 12.4, a
// measurement of this library, not a guarantee of cuBLAS's; below the sizes taken here - T under
// ~144 at 6144+ rows, under ~408 at 2560 rows - cuBLAS switches one of them to another kernel family and the bits
// differ, so those keep the FP16 call).  The weight goes through the BF16 path's conversion buffer (126 MiB for the
// largest, 21 MiB more than that path's own), the activations through its slices.
// Opt-in, and on Pascal (compute capability 6.x) only: the equality belongs to the cuBLAS build, so run
// gemm_f32_parity with yours before turning it on; newer cards have tensor cores for the FP16 call.
__global__ void f16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(__ushort_as_half(in[i]));
}
void f16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    f16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
int g_dense_f32 = -1;   // gemm_set_dense_f32 (the parity test: 0 / 1 on any card); -1 = STRATA_DENSE_F32
bool dense_f32_on() {
    static const bool env = [] {
        const char* v = std::getenv("STRATA_DENSE_F32");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (g_dense_f32 >= 0) return g_dense_f32 != 0;
    if (!env) return false;
    const int cc = current_cc();
    return cc >= 60 && cc < 70;
}
// The smallest T taken for a weight of N rows and K columns (0: never): the measured shapes only - the 2560-column
// qkv (10240 rows), query (12288) and gate (6144) projections, the 2560-row output projections (6144 and 4096
// columns) and the two q4_lite input projections below, each from a T where the FP32 route (its conversions
// included) is the faster one or within ~7% of the FP16 call (the gate projection below ~1300 tokens, the
// 4096-column output projection near 4096) and well above the T where the two stop agreeing bitwise.  Every other
// shape (a row slice of a weight too) keeps the FP16 call.
int64_t dense_f32_min_t(int64_t N, int64_t K) {
    if (K == 2560 && (N == 10240 || N == 12288)) return 256;
    if (K == 2560 && N == 6144) return 512;
    if (N == 2560 && (K == 6144 || K == 4096)) return 4096;
    // Qwen4-35B-A3B (q4_lite, n_embd 2048): the GDN / QSA input projections - attn_qkv and attn_q at 8192 rows,
    // attn_gate at 4096.  Measured with gemm_f32_parity --quick --bench on a Tesla P40 (sm_61, cuBLAS 12.4.5.8), the
    // conversions included, FP32 route / FP16 call, three runs: 8192x2048 is 1.00 at T 560 and 1.05-1.20 from 2048;
    // 4096x2048 is 0.95-0.99 at 2048, 1.11-1.18 at 4096 and 7040, and 0.97-0.98 at 7041.  Each starts at the first
    // benchmarked size where the route is the faster one, and elsewhere stays inside the ~7% tolerance above.  The
    // output projections (ssm_out / attn_output, 2048x4096) measured 0.86-1.00 over 560 to 7041, never faster, so
    // they keep the FP16 call.
    if (K == 2048 && N == 8192) return 2048;
    if (K == 2048 && N == 4096) return 4096;
    return 0;
}

// ---- Tesla P100 (sm_60 only), opt-in (STRATA_HGEMM_SM60=1|2|3): native 18.7 TFLOPS HFMA2 cublasHgemm ----------------
__device__ unsigned long long g_hgemm_nonfinite_sm60 = 0;

__global__ void widen_rows_f16_inplace_sm60(float* __restrict__ Y, int N, int ldy, int check_nf) {
    float* row = Y + (int64_t) blockIdx.x * ldy;
    const uint4* h4 = reinterpret_cast<const uint4*>(row);
    float4* f4 = reinterpret_cast<float4*>(row);
    const int n8 = N >> 3;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    uint4 v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * stride;
        if (idx < n8) v[k] = h4[idx];
    }
    __syncthreads();
    int bad = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * stride;
        if (idx < n8) {
            const __half2* h2 = reinterpret_cast<const __half2*>(&v[k]);
            const float2 a = __half22float2(h2[0]);
            const float2 b = __half22float2(h2[1]);
            const float2 c = __half22float2(h2[2]);
            const float2 d = __half22float2(h2[3]);
            if (check_nf) {
                bad += (!isfinite(a.x)) + (!isfinite(a.y)) + (!isfinite(b.x)) + (!isfinite(b.y)) +
                       (!isfinite(c.x)) + (!isfinite(c.y)) + (!isfinite(d.x)) + (!isfinite(d.y));
            }
            f4[2 * idx + 0] = make_float4(a.x, a.y, b.x, b.y);
            f4[2 * idx + 1] = make_float4(c.x, c.y, d.x, d.y);
        }
    }
    if (check_nf && bad) atomicAdd(&g_hgemm_nonfinite_sm60, (unsigned long long) bad);
}

template<int S>
__global__ void reduce_widen_sm60(const __half* __restrict__ partials, float* __restrict__ Y, int N, int ldy,
                                  int64_t stride_h, int check_nf) {
    const int row = blockIdx.x;
    float4* dst4 = reinterpret_cast<float4*>(Y + (int64_t) row * ldy);
    const int n8 = N >> 3;
    int bad = 0;
    for (int idx = threadIdx.x; idx < n8; idx += blockDim.x) {
        float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const uint4* src4 = reinterpret_cast<const uint4*>(partials + s * stride_h + (int64_t) row * N);
            const uint4 v = src4[idx];
            const __half2* h2 = reinterpret_cast<const __half2*>(&v);
            const float2 a = __half22float2(h2[0]);
            const float2 b = __half22float2(h2[1]);
            const float2 c = __half22float2(h2[2]);
            const float2 d = __half22float2(h2[3]);
            s0.x += a.x; s0.y += a.y; s0.z += b.x; s0.w += b.y;
            s1.x += c.x; s1.y += c.y; s1.z += d.x; s1.w += d.y;
        }
        if (check_nf) {
            bad += (!isfinite(s0.x)) + (!isfinite(s0.y)) + (!isfinite(s0.z)) + (!isfinite(s0.w)) +
                   (!isfinite(s1.x)) + (!isfinite(s1.y)) + (!isfinite(s1.z)) + (!isfinite(s1.w));
        }
        dst4[2 * idx + 0] = s0;
        dst4[2 * idx + 1] = s1;
    }
    if (check_nf && bad) atomicAdd(&g_hgemm_nonfinite_sm60, (unsigned long long) bad);
}

int hgemm_sm60_mode() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_HGEMM_SM60");
        return v ? std::atoi(v) : 0;
    }();
    if (env <= 0 || current_cc() != 60) return 0;
    return env;
}

int hgemm_sm60_check() {
    static const int chk = [] {
        const char* v = std::getenv("STRATA_HGEMM_CHECK");
        const int on = v && std::atoi(v) != 0 ? 1 : 0;
        if (on) {
            std::atexit([] {
                unsigned long long nf = 0;
                if (cudaMemcpyFromSymbol(&nf, g_hgemm_nonfinite_sm60, sizeof nf) == cudaSuccess)
                    std::fprintf(stderr, "prefill hgemm sm60: total non-finite FP16 outputs = %llu\n", nf);
            });
        }
        return on;
    }();
    return chk;
}

bool hgemm_sm60_takes_dense(int mode, int64_t T, int64_t N, int64_t K) {
    if (mode >= 1) {
        if (K == 2560 && (N == 10240 || N == 12288 || N == 6144)) return T >= 128;
        if (N == 2560 && (K == 6144 || K == 4096)) return T >= 256;
        if (K == 2048 && (N == 8192 || N == 4096)) return T >= 128;                  // q4_lite GDN/QSA/gate
        if (N == 2048 && K == 4096) return T >= 256;                                 // q4_lite Out proj
    }
    if (mode >= 3) {
        if ((N == 320 && K == 10240) || (N == 10240 && K == 320)) return T >= 256;
        if ((N == 256 && K == 8192) || (N == 8192 && K == 256)) return T >= 256;     // q4_lite HC down/up
    }
    return false;
}

int hgemm_sm60_moe_splitk(int mode, int64_t T, int64_t N, int64_t K) {
    if (mode < 2) return 0;
    if ((N == 1280 && K == 2560) || (N == 1024 && K == 2048)) {
        if (T < 48) return 0;
        if (T < 256) return 8;
        if (T < 768) return 4;
        return 2;
    }
    if ((N == 2560 && K == 640) || (N == 2048 && K == 512)) {
        if (T < 48) return 0;
        if (T < 224) return 4;
        if (T < 448) return 2;
        return 1;
    }
    return 0;
}
#endif
}  // namespace
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
void gemm_set_dense_f32(int mode) { g_dense_f32 = mode; }
#else
void gemm_set_dense_f32(int) {}
#endif

bool Gemm::bf16_hcd_exact(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K) {
    (void) X; (void) ldx; (void) W; (void) Y; (void) T; (void) N; (void) K;
    return false;
}


bool Gemm::bf16_converts_x() const {
#if defined(__HIPCC__) || defined(STRATA_EXPERIMENTAL_SM60)
    return false;
#else
    return bf16_path() == 1;
#endif
}
__global__ void f16_to_bf16_kernel(const __half* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (uint16_t) (__float_as_uint(__half2float(in[i])) >> 16);   // exact: the value was a BF16
}
void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, int64_t ldx, bool x_f16) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (ldx <= K) ldx = 0;
    const float alpha = 1.0f;
#if defined(STRATA_EXPERIMENTAL_SM60)
    constexpr bool kPascalPath = true;
#else
    constexpr bool kPascalPath = false;
#endif
    if (const int path = K > 0 ? bf16_path() : 0; (path == 1 && N > 1 && beta == 0.0f) || (path == 2 && kPascalPath)) {
        // FP16 (path 1) or FP32 (path 2, Pascal) copies of the weight and of X, converted in tiles.  Issue #1757: when
        // the buffers did not fit in the VRAM that was left (a stage of a layer split keeps ~100 MiB), this fell through
        // to the raw BF16 cuBLAS call, which a Pascal card answers with CUBLAS_STATUS_INTERNAL_ERROR (14).  Now the
        // weight is converted in tiles of N rows (the whole weight when it fits, as before) and X in slices; a card with
        // no room even for a tile says so.  A single output row stays cuBLAS's GEMV for path 1 (faster than the
        // conversions).  Every tile is a disjoint block of Y, so each gets the caller's beta.
        const int mult = path == 2 ? 2 : 1;   // 2-byte elements per converted value
        int64_t w_rows = N;
        int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        bool fit = false;
        for (;;) {
            if (grow(tc_w_, tc_w_elems_, mult * w_rows * K) && grow(tc_x_, tc_x_elems_, mult * x_rows * K)) { fit = true; break; }
            if (w_rows <= 64 && x_rows <= 64) break;
            w_rows = std::max<int64_t>(std::min<int64_t>(w_rows, 64), w_rows / 2);
            x_rows = std::max<int64_t>(std::min<int64_t>(x_rows, 64), x_rows / 2);
        }
        if (!fit && path == 2) {   // Pascal has no BF16 cuBLAS call to fall back to; Volta keeps its raw one below
            std::fprintf(stderr, "prefill gemm: no GPU memory left for the %s conversion buffers of a %lld x %lld BF16 weight "
                                 "(Pascal cards run the BF16 products through them); free VRAM on this card: raise "
                                 "--vram-reserve-mib, lower --max-context or --kv-resident, or give it fewer layers\n",
                         "FP32", (long long) N, (long long) K);
            std::exit(1);
        }
        if (fit) {
            for (int64_t n0 = 0; n0 < N; n0 += w_rows) {
                const int64_t nn = std::min<int64_t>(w_rows, N - n0);
                if (path == 2) {
#if defined(STRATA_EXPERIMENTAL_SM60)
                    float* const wf = reinterpret_cast<float*>(tc_w_);
                    float* const xf = reinterpret_cast<float*>(tc_x_);
                    bf16_to_f32(W + n0 * K, wf, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        bf16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                        ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) nn, (int) n, (int) K, &alpha,
                                       wf, (int) K, xf, (int) K, &beta, Y + t0 * ldy + n0, (int) ldy),
                           "cublasSgemm (bf16 on Pascal)");
                    }
#endif
                } else {
                    bf16_to_f16(W + n0 * K, tc_w_, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        if (x_f16) {   // already the converted values (the same slices: the same GEMMs)
                            f16(X + t0 * K, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        } else {
                            bf16_to_f16(X + t0 * K, tc_x_, n * K, (cudaStream_t) stream_);
                            f16(tc_x_, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        }
                    }
                }
            }
            return;
        }
    }
    if (x_f16) {   // not the tensor-core path after all (one output row, or no room): X back to BF16, a slice at a time
        const int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        if (!grow(tc_x_, tc_x_elems_, x_rows * K)) {
            std::fprintf(stderr, "prefill gemm: no GPU memory for converting an FP16 image back to BF16\n");
            std::exit(1);
        }
        for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
            const int64_t n = std::min<int64_t>(x_rows, T - t0);
            f16_to_bf16_kernel<<<(unsigned) ((n * K + 255) / 256), 256, 0, (cudaStream_t) stream_>>>(
                reinterpret_cast<const __half*>(X + t0 * K), tc_x_, n * K);
            bf16(tc_x_, W, Y + t0 * ldy, n, N, K, ldy, beta, 0, false);
        }
        return;
    }
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if ((ldx == 0 || ldx == K) && T >= 128 && N >= 128 && K >= 128 && (N & 15) == 0 && (K & 31) == 0 &&
        strata::prefill::mxfp8::enabled()) {
        auto* ms = static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
        if (ms == nullptr) {
            ms = new strata::prefill::mxfp8::State();
            mxfp8_state_ = ms;
        }
        const void* w_key = mxfp8_nocache_ ? nullptr : (const void*) W;
        if (ms->init(workspace_, ws_bytes_) &&
            ms->run_16(X, !x_f16, w_key, -2, W, true, Y, T, N, K, ldy, beta, (cudaStream_t) stream_, nullptr, nullptr,
                       nullptr)) {
            return;
        }
    }
#ifdef STRATA_RTX30_CUDA
    if ((ldx == 0 || ldx == K) && T >= 64 && N >= 64 && K >= 128) {
        int a86_dev = 0;
        if (cudaGetDevice(&a86_dev) == cudaSuccess && strata::prefill::ampere_i8::enabled_for_device(a86_dev)) {
            auto* as = static_cast<strata::prefill::ampere_i8::State*>(ampere_i8_state_);
            if (as == nullptr) {
                as = new strata::prefill::ampere_i8::State();
                ampere_i8_state_ = as;
            }
            if (as->init(workspace_, ws_bytes_)) {
                const auto dm = strata::prefill::ampere_i8::parse_dense_mode();
                bool ok = false;
                if (dm == strata::prefill::ampere_i8::DenseMode::Int8) {
                    ok = as->run_i8(X, !x_f16, x_epoch_, nullptr, W, true, Y, T, N, K, ldy, beta,
                                    (cudaStream_t) stream_);
                } else if (dm == strata::prefill::ampere_i8::DenseMode::F16Acc ||
                           dm == strata::prefill::ampere_i8::DenseMode::Hybrid) {
                    ok = as->run_f16acc((cublasHandle_t) handle_, X, !x_f16, W, true, Y, T, N, K, ldy, beta,
                                        (cudaStream_t) stream_);
                }
                if (ok) return;
            }
        }
    }
#endif  // STRATA_RTX30_CUDA
#endif
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    CUDA_R_16BF, (int) K, X, CUDA_R_16BF, (int) (ldx ? ldx : K), &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx");
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx");
}

bool Gemm::bf16_mxfp8_prequant(const uint8_t* X_fp8, const uint8_t* X_sf, const uint16_t* W, float* Y,
                               int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if (T < 256 || N < 128 || K < 256 || (N & 15) != 0 || (K & 31) != 0 || !strata::prefill::mxfp8::enabled())
        return false;
    auto* ms = static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
    if (ms == nullptr) {
        ms = new strata::prefill::mxfp8::State();
        mxfp8_state_ = ms;
    }
    const void* w_key = mxfp8_nocache_ ? nullptr : (const void*) W;
    return ms->init(workspace_, ws_bytes_) &&
           ms->run_prequant_bf16(X_fp8, X_sf, w_key, W, Y, T, N, K, ldy, beta, (cudaStream_t) stream_);
#else
    (void) X_fp8; (void) X_sf; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
    return false;
#endif
}

void* Gemm::make_f16_handle(void* stream) {
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (cublasSetStream(h, (cudaStream_t) stream) != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(h);
        return nullptr;
    }
    return (void*) h;
}
void Gemm::destroy_f16_handle(void* h) {
    if (h) cublasDestroy((cublasHandle_t) h);
}
void Gemm::f16_with_handle(void* h, const uint16_t* X, const uint16_t* W, float* Y,
                           int64_t T, int64_t N, int64_t K) {
    if (T <= 0 || N <= 0 || !h) return;
    const float alpha = 1.0f, beta = 0.0f;
    ck(cublasGemmEx((cublasHandle_t) h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W, CUDA_R_16F,
                    (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) N, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx(f16_with_handle)");
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx(f16_with_handle)");
}
void* Gemm::ensure_handle_nows() {
    if (handle_nows_) return handle_nows_;
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
    cublasHandle_t h0 = nullptr;
    if (cublasCreate(&h0) == CUBLAS_STATUS_SUCCESS) {
        note(cublasSetStream(h0, (cudaStream_t) stream_), "cublasSetStream (nows)");
        note(cublasSetWorkspace(h0, nullptr, 0), "cublasSetWorkspace (nows)");
        note(cublasSetMathMode(h0, CUBLAS_DEFAULT_MATH), "cublasSetMathMode (nows)");
        handle_nows_ = h0;
    }
#endif
    return handle_nows_;
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    f16_impl(X, W, Y, T, N, K, ldy, beta, false);
}

void Gemm::f16_impl(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                    float beta, bool from_native) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    const float alpha = 1.0f;
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
    // Tesla P100 (sm_60 only), opt-in STRATA_HGEMM_SM60=1|2|3: native 18.7 TFLOPS HFMA2 cublasHgemm
    if (const int hm = beta == 0.0f ? hgemm_sm60_mode() : 0;
        hm > 0 && N <= 16384 && (N & 7) == 0 && (ldy & 3) == 0 && ((uintptr_t) Y & 15u) == 0) {
        const __half ha1 = __float2half(1.0f), hb0 = __float2half(0.0f);
        if (!from_native) {
            if (int S = hgemm_sm60_moe_splitk(hm, T, N, K); S > 0) {
                if (cublasHandle_t h0 = (cublasHandle_t) ensure_handle_nows(); h0 != nullptr) {
                    static bool said_moe = false;
                    if (!said_moe) {
                        said_moe = true;
                        std::fprintf(stderr, "prefill gemm: Tesla P100 DMA-free Split-K HFMA2 MoE active (STRATA_HGEMM_SM60=%d)\n", hm);
                    }
                    const bool ws_ok = workspace_ != nullptr && (((uintptr_t) workspace_ & 15u) == 0);
                    while (S > 1 && (!ws_ok || (size_t) S * (size_t) N * (size_t) T * 2 > ws_bytes_)) S >>= 1;
                    if (S > 1) {
                        const int64_t ks = K / S;
                        const int64_t stride_h = N * T;
                        ck(cublasHgemmStridedBatched(h0, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) ks, &ha1,
                                                     reinterpret_cast<const __half*>(W), (int) K, (long long) ks,
                                                     reinterpret_cast<const __half*>(X), (int) K, (long long) ks, &hb0,
                                                     reinterpret_cast<__half*>(workspace_), (int) N, (long long) stride_h, S),
                           "cublasHgemmStridedBatched (STRATA_HGEMM_SM60)");
                        const unsigned threads = (unsigned) std::min<int64_t>(512, (((N >> 3) + 31) & ~31));
                        const int chk = hgemm_sm60_check();
                        if (S == 8)
                            reduce_widen_sm60<8><<<(unsigned) T, threads, 0, (cudaStream_t) stream_>>>(
                                reinterpret_cast<const __half*>(workspace_), Y, (int) N, (int) ldy, stride_h, chk);
                        else if (S == 4)
                            reduce_widen_sm60<4><<<(unsigned) T, threads, 0, (cudaStream_t) stream_>>>(
                                reinterpret_cast<const __half*>(workspace_), Y, (int) N, (int) ldy, stride_h, chk);
                        else
                            reduce_widen_sm60<2><<<(unsigned) T, threads, 0, (cudaStream_t) stream_>>>(
                                reinterpret_cast<const __half*>(workspace_), Y, (int) N, (int) ldy, stride_h, chk);
                        return;
                    }
                    cublasStatus_t st1 = cublasGemmEx(h0, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &ha1, W,
                                                      CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &hb0, Y, CUDA_R_16F,
                                                      (int) (2 * ldy), CUBLAS_COMPUTE_16F, CUBLAS_GEMM_ALGO1);
                    if (st1 != CUBLAS_STATUS_SUCCESS) {
                        st1 = cublasHgemm(h0, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &ha1,
                                          reinterpret_cast<const __half*>(W), (int) K, reinterpret_cast<const __half*>(X),
                                          (int) K, &hb0, reinterpret_cast<__half*>(Y), (int) (2 * ldy));
                    }
                    ck(st1, "cublasGemmEx/Hgemm f16 no-ws (STRATA_HGEMM_SM60)");
                    const unsigned blk = (N <= 2048) ? 256u : 512u;
                    widen_rows_f16_inplace_sm60<<<(unsigned) T, blk, 0, (cudaStream_t) stream_>>>(Y, (int) N, (int) ldy, hgemm_sm60_check());
                    return;
                }
            }
        } else if (hgemm_sm60_takes_dense(hm, T, N, K)) {
            static bool said_h = false;
            if (!said_h) {
                said_h = true;
                std::fprintf(stderr, "prefill gemm: Tesla P100 native HFMA2 dense cublasHgemm + in-place widen active (STRATA_HGEMM_SM60=%d)\n", hm);
            }
            ck(cublasHgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &ha1,
                           reinterpret_cast<const __half*>(W), (int) K, reinterpret_cast<const __half*>(X), (int) K, &hb0,
                           reinterpret_cast<__half*>(Y), (int) (2 * ldy)),
               "cublasHgemm (STRATA_HGEMM_SM60)");
            const unsigned blk = (N <= 2048) ? 256u : 512u;
            widen_rows_f16_inplace_sm60<<<(unsigned) T, blk, 0, (cudaStream_t) stream_>>>(Y, (int) N, (int) ldy, hgemm_sm60_check());
            return;
        }
    }
    // Pascal, STRATA_DENSE_F32=1: cublasSgemm on FP32 copies (dense_f32_on above: where it is bitwise the FP16 call)
    if (const int64_t min_t = beta == 0.0f ? dense_f32_min_t(N, K) : 0; min_t > 0 && T >= min_t && dense_f32_on()) {
        const int64_t n_sl = (T * K + kXSliceElems - 1) / kXSliceElems;   // even slices of at most 64 MiB as fp32
        const int64_t x_rows = (T + n_sl - 1) / n_sl;
        // grow() frees a buffer an earlier GEMM on this stream may still read
        if (tc_w_elems_ < 2 * N * K || tc_x_elems_ < 2 * x_rows * K) cudaStreamSynchronize((cudaStream_t) stream_);
        if (grow(tc_w_, tc_w_elems_, 2 * N * K) && grow(tc_x_, tc_x_elems_, 2 * x_rows * K)) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "prefill gemm: the dense projections' FP16 GEMMs run as cublasSgemm on FP32 copies "
                                     "(STRATA_DENSE_F32=1; gemm_f32_parity checks the bits against this cuBLAS)\n");
            }
            float* const wf = reinterpret_cast<float*>(tc_w_);
            float* const xf = reinterpret_cast<float*>(tc_x_);
            f16_to_f32(W, wf, N * K, (cudaStream_t) stream_);
            for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                const int64_t n = std::min<int64_t>(x_rows, T - t0);
                f16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) n, (int) K, &alpha, wf, (int) K,
                               xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
                   "cublasSgemm (FP16 operands, STRATA_DENSE_F32)");
            }
            return;
        }
        cudaGetLastError();   // no room for the copies: the FP16 call below
    }
#endif
    const auto f16_gemm = [&](cublasGemmAlgo_t algo) {
        return cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha,
                            W, CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                            CUBLAS_COMPUTE_32F, algo);
    };
    // Issue #1650: with a second CUDA device initialized in the process, cuBLAS 12 answers the default algorithm of a
    // few shapes - narrow ones, and the set moves with K - with CUBLAS_STATUS_INTERNAL_ERROR; a fixed algorithm keeps
    // a kernel that state does not break.  Only the shapes that fail are moved (the failing call itself is harmless);
    // the wide shapes, for which the fixed algorithms are markedly slower, stay on the default.
    const int64_t shape = ((int64_t) K << 32) | (uint32_t) N;
    cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;
    for (int i = 0; i < f16_algo_n_; ++i)
        if (f16_algo_shape_[i] == shape) { algo = CUBLAS_GEMM_ALGO2; break; }
    cublasStatus_t st = f16_gemm(algo);
    if (st == CUBLAS_STATUS_INTERNAL_ERROR && algo == CUBLAS_GEMM_DEFAULT) {
        if (f16_algo_n_ < kF16AlgoSlots) f16_algo_shape_[f16_algo_n_++] = shape;
        st = f16_gemm(CUBLAS_GEMM_ALGO2);
    }
    ck(st, "cublasGemmEx f16");
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx f16");
}

void Gemm::f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy;
}


void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta, int64_t ldx, const uint16_t* X_bf16) {
    if (ldx > 0 && ldx != K) {
        // Nothing took a padded X: the padded product is the gfx11 matrix cores' (STRATA_PF_PAD asks
        // strata_pf_padded_gemm_available() before padding now, so this is a stale producer or another card's
        // activation).  Copy the rows unpadded and run the ordinary paths - the same products, the same bits - rather
        // than ending the engine.
        const uint16_t* Xu = unpad_x(X, T, K, ldx);
        if (Xu != nullptr) {
            native(Xu, ggml_type, W_blocks, Y, T, N, K, ldy, beta, 0);
            return;
        }
        std::fprintf(stderr, "prefill gemm: a padded X (ldx %lld, K %lld) has no path on this card and could not be "
                             "copied unpadded (no device memory)\n", (long long) ldx, (long long) K);
        std::exit(1);
    }
    if (strata::prefill::dense_dp4a::try_run(X, ggml_type, W_blocks, Y, T, N, K, ldy, beta, ldx,
                                             scratch_, scratch_elems_, stream_)) {
        if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
        return;
    }
    if (ggml_type == 40 && (ldx == 0 || ldx == K) &&
        strata::prefill::dense_fp4_tc::gemm_f16_nvfp4(X, W_blocks, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if ((ldx == 0 || ldx == K) && T >= 128 && N >= 128 && K >= 128 && (N & 15) == 0 && (K & 31) == 0 &&
        N * K <= scratch_elems_ && strata::prefill::mxfp8::enabled()) {
        auto* ms = static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
        if (ms == nullptr) {
            ms = new strata::prefill::mxfp8::State();
            mxfp8_state_ = ms;
        }
        struct DeqCtx {
            int type;
            const void* w;
            int64_t n, k;
            void* st;
            void* side_ready;
            void* side_free;
            bool used_scratch = false;
        } dctx{ggml_type, W_blocks, N, K, stream_, side_scratch_ ? side_ready_[0] : nullptr,
               side_scratch_ ? side_free_[0] : nullptr, false};
        auto deq_fn = [](void* p, uint16_t* dst) -> bool {
            auto* c = static_cast<DeqCtx*>(p);
            if (c->side_ready) (void) cudaStreamWaitEvent((cudaStream_t) c->st, (cudaEvent_t) c->side_ready, 0);
            strata::kernels::dequant_f16(c->type, c->w, 0, c->n, c->k, dst, c->st);
            c->used_scratch = true;
            return true;
        };
        if (ms->init(workspace_, ws_bytes_) &&
            ms->run_16(X, false, W_blocks, ggml_type, nullptr, false, Y, T, N, K, ldy, beta, (cudaStream_t) stream_,
                       deq_fn, &dctx, scratch_)) {
            if (dctx.used_scratch && dctx.side_free)
                (void) cudaEventRecord((cudaEvent_t) dctx.side_free, (cudaStream_t) stream_);
            return;
        }
        if (dctx.used_scratch && dctx.side_free)
            (void) cudaEventRecord((cudaEvent_t) dctx.side_free, (cudaStream_t) stream_);
    }
#ifdef STRATA_RTX30_CUDA
    if ((ldx == 0 || ldx == K) && T >= 64 && N >= 64 && K >= 128) {
        int a86_dev = 0;
        if (cudaGetDevice(&a86_dev) == cudaSuccess && strata::core::rtx30_q4_fast(a86_dev)) {
            // Block-32 Q8_1 dense_i8_tc path with shared Q8_1 activation reuse within the same HC step
            // (STRATA_RTX30_Q4_PF_DENSE_MODE=block32):
            static const bool use_b32 = [] {
                const char* v = std::getenv("STRATA_RTX30_Q4_PF_DENSE_MODE");
                return v != nullptr && std::strcmp(v, "block32") == 0;
            }();
            if (use_b32 && strata::kernels::dense_i8_tc_type_ok(ggml_type)) {
                const size_t need_bytes = strata::kernels::dense_i8_tc_prefill_scratch_bytes(T, K);
                constexpr size_t kMaxQ81Cache = 80ull << 20;   // fits T=32K, K=2048 (72 MiB) & T=16K, K=4096 (72 MiB)!
                if (need_bytes > 0 && need_bytes <= kMaxQ81Cache) {
                    const bool hit = (q81_buf_ != nullptr && q81_x_ == X && q81_T_ == T && q81_K_ == K &&
                                      q81_epoch_ == x_epoch_ && q81_stream_ == stream_);
                    bool q81_ok = hit;
                    if (!hit) {
                        if (need_bytes > q81_cap_) {
                            if (q81_buf_) {
                                (void) cudaStreamSynchronize((cudaStream_t) stream_);
                                cudaFree(q81_buf_);
                                q81_buf_ = nullptr;
                                q81_cap_ = 0;
                            }
                            const size_t alloc = (need_bytes + 65535u) & ~(size_t) 65535u;
                            if (cudaMalloc(&q81_buf_, alloc) == cudaSuccess) {
                                q81_cap_ = alloc;
                            } else {
                                (void) cudaGetLastError();
                            }
                        }
                        if (q81_buf_ != nullptr && q81_cap_ >= need_bytes) {
                            const auto qst = strata::kernels::dense_i8_tc_prefill_quantize_x(
                                X, T, K, q81_buf_, q81_cap_, stream_);
                            if (qst == strata::kernels::DenseI8PrefillStatus::Submitted) {
                                q81_x_ = X;
                                q81_T_ = T;
                                q81_K_ = K;
                                q81_epoch_ = x_epoch_;
                                q81_stream_ = stream_;
                                q81_ok = true;
                            } else if (qst == strata::kernels::DenseI8PrefillStatus::CudaError) {
                                std::fprintf(stderr, "prefill gemm: dense_i8_tc_prefill_quantize_x CUDA launch error\n");
                                std::exit(1);
                            }
                        }
                    }
                    if (q81_ok) {
                        const auto st = strata::kernels::dense_i8_tc_prefill_from_q8(
                            q81_buf_, ggml_type, W_blocks, Y, T, N, K, ldy > 0 ? ldy : N, beta, stream_);
                        if (st == strata::kernels::DenseI8PrefillStatus::Submitted) return;
                        if (st == strata::kernels::DenseI8PrefillStatus::CudaError) {
                            std::fprintf(stderr, "prefill gemm: dense_i8_tc_prefill_from_q8 CUDA launch error\n");
                            std::exit(1);
                        }
                    }
                }
                const size_t scratch_bytes = scratch_elems_ > 0 ? (size_t) scratch_elems_ * sizeof(uint16_t) : 0u;
                if (need_bytes > 0 && scratch_bytes >= need_bytes) {
                    if (side_scratch_) (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[0], 0);
                    const auto st = strata::kernels::dense_i8_tc_prefill_ex(
                        X, ggml_type, W_blocks, Y, T, N, K, ldy > 0 ? ldy : N, beta,
                        scratch_, scratch_bytes, stream_);
                    if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                    if (st == strata::kernels::DenseI8PrefillStatus::Submitted) return;
                    if (st == strata::kernels::DenseI8PrefillStatus::CudaError) {
                        std::fprintf(stderr, "prefill gemm: dense_i8_tc_prefill_ex CUDA launch error\n");
                        std::exit(1);
                    }
                }
            }
            if (strata::prefill::ampere_i8::enabled_for_device(a86_dev)) {
                auto* as = static_cast<strata::prefill::ampere_i8::State*>(ampere_i8_state_);
                if (as == nullptr) {
                    as = new strata::prefill::ampere_i8::State();
                    ampere_i8_state_ = as;
                }
                if (as->init(workspace_, ws_bytes_)) {
                    const auto dm = strata::prefill::ampere_i8::parse_dense_mode();
                    bool ok = false;
                    if (dm == strata::prefill::ampere_i8::DenseMode::Int8 ||
                        dm == strata::prefill::ampere_i8::DenseMode::Hybrid) {
                        if (ggml_type == 8 && (K & 31) == 0 && ((uintptr_t) W_blocks & 1u) == 0) {
                            ok = as->run_i8(X, false, x_epoch_, W_blocks, nullptr, false, Y, T, N, K, ldy, beta,
                                            (cudaStream_t) stream_);
                        } else if (N * K <= scratch_elems_) {
                            if (side_scratch_)
                                (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[0], 0);
                            strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
                            ok = as->run_i8(X, false, x_epoch_, nullptr, scratch_, false, Y, T, N, K, ldy, beta,
                                            (cudaStream_t) stream_);
                            if (side_scratch_)
                                (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                        }
                    } else if (dm == strata::prefill::ampere_i8::DenseMode::F16Acc && N * K <= scratch_elems_) {
                        if (side_scratch_)
                            (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[0], 0);
                        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
                        ok = as->run_f16acc((cublasHandle_t) handle_, X, false, scratch_, false, Y, T, N, K, ldy, beta,
                                            (cudaStream_t) stream_);
                        if (side_scratch_)
                            (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                    }
                    if (ok) return;
                }
            }
        }
    }
#endif  // STRATA_RTX30_CUDA
#endif
    static const int w8a8_mode = [] {
        const char* v = std::getenv("STRATA_PF_GEMM_W8A8");
        return v ? std::atoi(v) : 0;
    }();
    if (w8a8_mode > 0 && beta == 0.0f && (ldx == 0 || ldx == K) && T >= 16 && N > 0 && K > 0 &&
        (N & 3) == 0 && (K & 3) == 0 && (ldy <= 0 || ((ldy & 3) == 0 && ldy <= INT_MAX)) &&
        T <= INT_MAX && N <= INT_MAX && K <= INT_MAX &&
        scratch_ != nullptr && handle_ != nullptr && w8a8_arch_ok() &&
        (((uintptr_t) X | (uintptr_t) Y | (uintptr_t) scratch_) & 15u) == 0) {
        const size_t scr_bytes = (size_t) scratch_elems_ * sizeof(uint16_t);
        const size_t f16_bytes = (size_t) N * (size_t) K * sizeof(uint16_t);
        const size_t wi8_bytes = (((size_t) N * (size_t) K + 255u) & ~size_t(255u));
        const size_t wsc_bytes = (((size_t) N * sizeof(float) + 255u) & ~size_t(255u));
        const size_t x_i8_bytes = (((size_t) T * (size_t) K + 255u) & ~size_t(255u));
        const size_t x_s_bytes = (((size_t) T * sizeof(float) + 255u) & ~size_t(255u));
        const size_t x_need = x_i8_bytes + x_s_bytes;

        // Persistent row-scaled W8A8 dense weight cache (default ON when VRAM headroom >= 3 GiB, opt-out STRATA_PF_W8A8_CACHE=0).
        if (w8a8_budget_ < 0) {
            const char* ce = std::getenv("STRATA_PF_W8A8_CACHE");
            if (ce != nullptr && ce[0] == '0') {
                w8a8_budget_ = 0;
            } else if (const char* mb = std::getenv("STRATA_PF_W8A8_CACHE_MIB"); mb != nullptr && mb[0] != '\0') {
                w8a8_budget_ = std::max<int64_t>(0, std::atoll(mb)) << 20;
            } else {
                w8a8_budget_ = 3ll << 30;   // 3 GiB cap (entire Qwen4-35B-A3B dense trunk is ~1.3 GiB in INT8)
            }
        }
        const int8_t* wi8_cached = nullptr;
        const float* wsc_cached = nullptr;
        if (w8a8_budget_ > 0 && W_blocks != nullptr) {
            for (const W8A8Entry& e : w8a8_) {
                if (e.p == W_blocks && e.type == ggml_type && e.n == N && e.k == K) {
                    wi8_cached = e.wi8;
                    wsc_cached = e.wsc;
                    break;
                }
            }
            if (wi8_cached == nullptr && f16_bytes <= scr_bytes) {
                const size_t entry_bytes = wi8_bytes + wsc_bytes;
                size_t free_vram = 0, total_vram = 0;
                const int64_t reserve = 3ll << 30;
                if (w8a8_used_ + (int64_t) entry_bytes <= w8a8_budget_ &&
                    cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess &&
                    free_vram > entry_bytes + (size_t) reserve) {
                    int8_t* buf = nullptr;
                    if (cudaMalloc((void**) &buf, entry_bytes) == cudaSuccess) {
                        float* sc = reinterpret_cast<float*>(buf + wi8_bytes);
                        if (side_scratch_) (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[0], 0);
                        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
                        quant_f16_to_i8_rows_kernel<<<(unsigned) N, 256, 0, (cudaStream_t) stream_>>>(
                            reinterpret_cast<const __half*>(scratch_), buf, sc, N, K);
                        if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                        if (cudaGetLastError() == cudaSuccess) {
                            w8a8_.push_back({W_blocks, ggml_type, N, K, buf, sc, entry_bytes});
                            w8a8_used_ += (int64_t) entry_bytes;
                            wi8_cached = buf;
                            wsc_cached = sc;
                            if (!w8a8_logged_) {
                                w8a8_logged_ = true;
                                std::fprintf(stderr, "prefill gemm: persistent row-scaled W8A8 dense weight cache active "
                                                     "(budget %lld MiB, reserve 3072 MiB)\n",
                                             (long long) (w8a8_budget_ >> 20));
                            }
                        } else {
                            (void) cudaFree(buf);
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
        }

        // Shared X_i8 activation cache across projections within the same HC step (invalidated by invalidate_x_cache()).
        int8_t* x_i8_ptr = nullptr;
        float* x_sc_ptr = nullptr;
        constexpr size_t kMaxW8A8XCache = 48ull << 20;
        if (x_need <= kMaxW8A8XCache) {
#ifdef STRATA_RTX30_CUDA
            const uint64_t cur_epoch = x_epoch_;
#else
            const uint64_t cur_epoch = 0;
#endif
            const bool x_hit = (cur_epoch != 0 && w8a8_x_buf_ != nullptr && w8a8_x_ptr_ == X &&
                                w8a8_x_T_ == T && w8a8_x_K_ == K && w8a8_x_epoch_ == cur_epoch &&
                                w8a8_x_stream_ == stream_);
            if (x_hit) {
                x_i8_ptr = static_cast<int8_t*>(w8a8_x_buf_);
                x_sc_ptr = reinterpret_cast<float*>(static_cast<uint8_t*>(w8a8_x_buf_) + x_i8_bytes);
            } else if (cur_epoch != 0) {
                if (x_need > w8a8_x_cap_) {
                    if (w8a8_x_buf_) {
                        (void) cudaStreamSynchronize((cudaStream_t) stream_);
                        (void) cudaFree(w8a8_x_buf_);
                        w8a8_x_buf_ = nullptr;
                        w8a8_x_cap_ = 0;
                    }
                    const size_t alloc = (x_need + 65535u) & ~size_t(65535u);
                    if (cudaMalloc(&w8a8_x_buf_, alloc) == cudaSuccess) {
                        w8a8_x_cap_ = alloc;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                if (w8a8_x_buf_ != nullptr && w8a8_x_cap_ >= x_need) {
                    x_i8_ptr = static_cast<int8_t*>(w8a8_x_buf_);
                    x_sc_ptr = reinterpret_cast<float*>(static_cast<uint8_t*>(w8a8_x_buf_) + x_i8_bytes);
                    quant_f16_to_i8_rows_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream_>>>(
                        reinterpret_cast<const __half*>(X), x_i8_ptr, x_sc_ptr, T, K);
                    if (cudaGetLastError() == cudaSuccess) {
                        w8a8_x_ptr_ = X;
                        w8a8_x_T_ = T;
                        w8a8_x_K_ = K;
                        w8a8_x_epoch_ = cur_epoch;
                        w8a8_x_stream_ = stream_;
                    } else {
                        x_i8_ptr = nullptr;
                        x_sc_ptr = nullptr;
                    }
                }
            }
        }

        if (wi8_cached != nullptr && wsc_cached != nullptr) {
            bool ok = false;
            if (x_i8_ptr != nullptr && x_sc_ptr != nullptr) {
                ok = run_w8a8_f16_prequant((cublasHandle_t) handle_, (cudaStream_t) stream_, x_i8_ptr, x_sc_ptr,
                                           wi8_cached, wsc_cached, Y, T, N, K, ldy);
            } else if (x_need <= scr_bytes) {
                if (side_scratch_) (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[0], 0);
                ok = run_w8a8_f16((cublasHandle_t) handle_, (cudaStream_t) stream_, X, wi8_cached, wsc_cached,
                                  Y, T, N, K, ldy, scratch_, scr_bytes);
                if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
            }
            if (ok) {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "prefill gemm: W8A8 INT8 Tensor Core path active (STRATA_PF_GEMM_W8A8=%d, "
                                         "per-row symmetric INT8, cached weights + shared X_i8)\n", w8a8_mode);
                }
                return;
            }
        }
        if (f16_bytes <= scr_bytes && wi8_bytes + wsc_bytes + x_need <= scr_bytes &&
            f16_bytes + wi8_bytes + wsc_bytes <= scr_bytes) {
            if (side_scratch_) (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[0], 0);
            uint8_t* base = reinterpret_cast<uint8_t*>(scratch_);
            uint16_t* wf16 = reinterpret_cast<uint16_t*>(base + wi8_bytes + wsc_bytes);
            int8_t* wi8 = reinterpret_cast<int8_t*>(base);
            float* wsc = reinterpret_cast<float*>(base + wi8_bytes);
            strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, wf16, stream_);
            quant_f16_to_i8_rows_kernel<<<(unsigned) N, 256, 0, (cudaStream_t) stream_>>>(
                reinterpret_cast<const __half*>(wf16), wi8, wsc, N, K);
            const bool ok = cudaGetLastError() == cudaSuccess &&
                            ((x_i8_ptr != nullptr && x_sc_ptr != nullptr)
                                 ? run_w8a8_f16_prequant((cublasHandle_t) handle_, (cudaStream_t) stream_, x_i8_ptr,
                                                         x_sc_ptr, wi8, wsc, Y, T, N, K, ldy)
                                 : run_w8a8_f16((cublasHandle_t) handle_, (cudaStream_t) stream_, X, wi8, wsc, Y, T, N,
                                                K, ldy, wf16, scr_bytes - wi8_bytes - wsc_bytes));
            if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
            if (ok) {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "prefill gemm: W8A8 INT8 Tensor Core path active (STRATA_PF_GEMM_W8A8=%d, "
                                         "per-row symmetric INT8, not bit-exact to FP16)\n", w8a8_mode);
                }
                return;
            }
        }
    }
    // R9700 (gfx1201, STRATA_R9700_Q4=1): unlock bit-exact FP16 dense weight cache (keeps >= 4 GiB free VRAM for 128K KV/verify!).
    // The FP16 weight kept on the device after its first dequant.  NOT bit-exact against the uncached sliced form on every
    // card (see the default below): off unless STRATA_PF_W16_CACHE_MIB is set.  When on it is sized by the card, never by the user.  It takes only VRAM nobody else holds: a weight is
    // cached while the card keeps kW16AutoReserve free afterwards (the MTP prompt capture, the batch windows and a long
    // prompt's buffers are allocated later, out of that room; a replica with 309 MiB free ran out of memory at 14K tokens),
    // so a card whose expert cache fills it caches nothing and a card with room (all experts resident) caches what the
    // prompt path uses (~6 GB for Qwen3.8).  STRATA_PF_W16_CACHE_MIB=N is an explicit budget (2 GiB kept free, as before),
    // =0 turns it off.
    if (w16_budget_ < 0) {
        const char* v = std::getenv("STRATA_PF_W16_CACHE_MIB");
        if (v != nullptr && std::strcmp(v, "auto") == 0) {
            // STRATA_PF_W16_CACHE_MIB=auto (tester switch, round0212 item 7): the automatic sizing - weights are cached while the card
            // keeps kW16AutoReserve free afterwards, so a card whose expert cache fills it caches nothing.  Not bit-exact (see below),
            // so it is not the default until the owner says yes.
            w16_budget_ = 16ll << 30;
            w16_reserve_ = kW16AutoReserve;
        } else if (v != nullptr) {
            w16_budget_ = (int64_t) std::atoll(v) * (1ll << 20);
            w16_reserve_ = 2ll << 30;
        } else {
            // INT3 turned the default off (11-01) because gemm_dequant_side_parity failed with it on sm_86 / sm_120 / sm_121.  That test builds its Gemm
            // with a 10.5 M-element scratch, smaller than four of its weights, so uncached those take the sliced path (several GEMMs) and cached they
            // take one full-N GEMM: not the engine.  The engine's scratch is GEMM_SCRATCH = 32 M elements and every dense projection of Qwen3.8
            // (largest attn_q, 31.5 M) fits it, so cached and uncached are the same GEMM on the same FP16 values (gemm_w16_parity: the engine's scratch,
            // shapes and types, bitwise).  Round0212 item 7: on when the engine says so (set_w16_auto_default: Linux CUDA with batch slots), else off
            // as in v0.2.9.  It takes only VRAM beyond kW16AutoReserve, so a card whose expert cache fills it caches nothing.  =0 turns it off.
#ifdef STRATA_RTX30_CUDA
            int rtx30_dev = 0;
            const bool rtx30_w16 = (cudaGetDevice(&rtx30_dev) == cudaSuccess) &&
                                   strata::core::rtx30_q4_active(rtx30_dev);
            if (w16_auto_default_().load()) {
                w16_budget_ = 16ll << 30;
                w16_reserve_ = kW16AutoReserve;
            } else if (rtx30_w16) {
                // Bit-exact FP16 dense weight cache on sm_86 when free VRAM stays >= 3 GiB (zero stolen expert slots).
                w16_budget_ = 6ll << 30;
                w16_reserve_ = 3ll << 30;
            } else {
                w16_budget_ = 0;
                w16_reserve_ = kW16AutoReserve;
            }
#else  // not STRATA_RTX30_CUDA: the base text
            w16_budget_ = w16_auto_default_().load() ? (16ll << 30) : 0;
#endif  // STRATA_RTX30_CUDA
#ifdef STRATA_RTX30_CUDA
#else  // not STRATA_RTX30_CUDA: the base text
            w16_reserve_ = kW16AutoReserve;
#endif  // STRATA_RTX30_CUDA
        }
    }
#ifdef STRATA_RTX30_CUDA
#if defined(__HIPCC__)
    const bool w16_fits = true;   // the scratch-size condition below is an RTX 30 (STRATA_RTX30_Q4) rule only: every other path keeps its old condition
#else
    const bool w16_fits = !strata::core::rtx30_q4_active() || N * K <= scratch_elems_;
#endif
    if (w16_budget_ > 0 && !side_scratch_ && w16_fits) {
#else  // not STRATA_RTX30_CUDA: the base text
    if (w16_budget_ > 0 && !side_scratch_) {
#endif  // STRATA_RTX30_CUDA
        const int64_t bytes = N * K * 2;
        const bool want_bf16 = false;
        uint16_t* cw = nullptr;
        for (const W16Entry& e : w16_)
            if (e.p == W_blocks && e.type == ggml_type && e.n == N && e.k == K && e.is_bf16 == want_bf16) { cw = e.d; break; }
        if (cw == nullptr && w16_used_ + bytes <= w16_budget_) {
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb > (size_t) bytes + (size_t) w16_reserve_ &&
                cudaMalloc((void**) &cw, (size_t) bytes) == cudaSuccess) {
                strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, cw, stream_);
                w16_.push_back({W_blocks, ggml_type, N, K, cw, want_bf16});
                w16_used_ += bytes;
            } else {
                (void) cudaGetLastError();
                cw = nullptr;
                if (w16_budget_ > 0 && !w16_logged_) {
                    w16_logged_ = true;
                    std::fprintf(stderr, "strata prefill: FP16 weight cache %lld MiB (the card keeps %lld MiB free; STRATA_PF_W16_CACHE_MIB=0 turns it off)\n",
                                 (long long) (w16_used_ >> 20), (long long) (w16_reserve_ >> 20));
                }
                w16_budget_ = w16_used_ > 0 ? w16_used_ : 0;   // out of room: stop trying
            }
        }
        if (cw != nullptr) {
            if (want_bf16) bf16(X_bf16, cw, Y, T, N, K, ldy, beta);
            else f16_impl(X, cw, Y, T, N, K, ldy, beta, true);
            return;
        }
    }
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16_impl(X, scratch_, Y + r0, T, n, K, ldy, beta, true);
        }
        // the side stream's next dequant into scratch_ waits for these slices' reads and writes of it
        if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
        return;
    }
    if (side_scratch_) {
        // STRATA_DEQUANT_SIDE: the dequant on the side stream, into the scratch the compute stream read last but one.
        // free[cur] -> dequant -> ready[cur] -> GEMM -> free[cur] orders the dequant after the GEMM that last read
        // this scratch and the GEMM after the dequant that filled it, so every read and write of a scratch is where
        // the serial form had it - the same kernels, the same bits - and the dequant runs while the kernels queued
        // ahead of this GEMM do.
        uint16_t* const s = side_cur_ == 0 ? scratch_ : side_scratch_;
        void* const ss = side_stream_override_ != nullptr ? side_stream_override_ : side_stream_;
        (void) cudaStreamWaitEvent((cudaStream_t) ss, (cudaEvent_t) side_free_[side_cur_], 0);
        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, s, ss);
        (void) cudaEventRecord((cudaEvent_t) side_ready_[side_cur_], (cudaStream_t) ss);
        (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[side_cur_], 0);
        f16_impl(X, s, Y, T, N, K, ldy, beta, true);
        (void) cudaEventRecord((cudaEvent_t) side_free_[side_cur_], (cudaStream_t) stream_);
        side_cur_ ^= 1;
        return;
    }
    strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16_impl(X, scratch_, Y, T, N, K, ldy, beta, true);
}

bool Gemm::bf16_cat2(const uint16_t* X, const uint16_t* W1, const uint16_t* W2, float* Y,
                     int64_t T, int64_t N1, int64_t N2, int64_t K) {
    (void) X; (void) W1; (void) W2; (void) Y; (void) T; (void) N1; (void) N2; (void) K;
    return false;
}

bool Gemm::native_bf16_cat2(const uint16_t* X_bf16, int t1, const void* W1, int t2, const void* W2, float* Y,
                            int64_t T, int64_t N1, int64_t N2, int64_t K) {
    (void) X_bf16; (void) t1; (void) W1; (void) t2; (void) W2; (void) Y; (void) T; (void) N1; (void) N2; (void) K;
    return false;
}

bool Gemm::native_bf16_cat_rsh(const uint16_t* X_bf16, const uint16_t* W_route, int t_g, const void* W_gate,
                               int t_u, const void* W_up, const uint16_t* W_sg, float* Y,
                               int64_t T, int64_t N_route, int64_t N_ff, int64_t N_sg_pad, int64_t K) {
    (void) X_bf16; (void) W_route; (void) t_g; (void) W_gate; (void) t_u; (void) W_up; (void) W_sg;
    (void) Y; (void) T; (void) N_route; (void) N_ff; (void) N_sg_pad; (void) K;
    return false;
}

bool Gemm::bf16_out(const uint16_t* X, const uint16_t* W, uint16_t* Y_bf16, int64_t T, int64_t N, int64_t K) {
    (void) X; (void) W; (void) Y_bf16; (void) T; (void) N; (void) K;
    return false;
}

bool Gemm::native_bf16_out(const uint16_t* X_bf16, int ggml_type, const void* W_blocks, uint16_t* Y_bf16,
                           int64_t T, int64_t N, int64_t K) {
    (void) X_bf16; (void) ggml_type; (void) W_blocks; (void) Y_bf16; (void) T; (void) N; (void) K;
    return false;
}

bool Gemm::w16_bf16_cached(const void* p1, const void* p2, const void* p3) const {
    (void) p1; (void) p2; (void) p3;
    return false;
}

}  // namespace strata::prefill
