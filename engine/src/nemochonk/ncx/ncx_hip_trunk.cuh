// ncx_hip_trunk.cuh - AMD (RDNA3 / RDNA3.5 / RDNA4) trunk GEMV and its microbench ("ncx gbench"). Included by ncx_kernels.cu after ncx_sm86_trunk.cuh.
//
// The trunk matrices are int8 [N][K] with one float scale per 64 weights and are stored FWHT-rotated, so the activation gets the
// 128-block Walsh-Hadamard transform first (optionally the clamped relu^2 before it). Single-token decode reads every byte once: the
// kernel is a streaming read and must reach the card's memory bandwidth. Design points:
//   * every weight load of the warp's rows is issued before the activation prologue (the loads hide its latency);
//   * RW rows per warp: more bytes in flight per wave and the activation prologue is paid once for 8 * RW rows;
//   * the activation is quantised in the prologue to 16-bit (two int8 planes) or int8 and the dot runs on v_dot4 (sudot4 on gfx11 / gfx12,
//     sdot4 on gfx103x through hip_compat __dp4a): 4 MACs per instruction instead of a convert + FMA per weight.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

namespace hipq {

template <int KT, int RW, bool X16, bool ACT, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_q8h(const int8_t* __restrict__ q, const float* __restrict__ sc, const __nv_bfloat16* __restrict__ x, int N,
                                                  int fwht, float clamp_scale, OutT* __restrict__ y) {
    constexpr int K = KT, NC = K / 512, NCH = K / 128;
    __shared__ __align__(16) int8_t xh[K];
    __shared__ __align__(16) int8_t xl[X16 ? K : 16];
    __shared__ float xsc[NCH];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * RW;
    uint4 qq[RW][NC];
    float e[RW][NC];
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = min(row0 + r, N - 1);
        const int8_t* qr = q + (size_t)row * K;
        const float* sr = sc + (size_t)row * (K >> 6);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int base = c * 512 + lane * 16;
            qq[r][c] = ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr + base));
            e[r][c] = sr[base >> 6];
        }
    }
    for (int ch = warp; ch < NCH; ch += 8) {
        float v[4];
        const __nv_bfloat16* xr = x + ch * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float f = __bfloat162float(xr[i]);
            v[i] = ACT ? act_relu2(f, clamp_scale) : f;
        }
        if (fwht) warp_fwht128(v, lane);
        float s;
        uint32_t wh, wl;
        sm86q::quant128<X16>(v, s, wh, wl);
        *reinterpret_cast<uint32_t*>(xh + ch * 128 + lane * 4) = wh;
        if constexpr (X16) *reinterpret_cast<uint32_t*>(xl + ch * 128 + lane * 4) = wl;
        if (lane == 0) xsc[ch] = s;
    }
    __syncthreads();
    float acc[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.f;
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int base = c * 512 + lane * 16;
        const uint4 h4 = *reinterpret_cast<const uint4*>(xh + base);
        uint4 l4 = make_uint4(0, 0, 0, 0);
        if constexpr (X16) l4 = *reinterpret_cast<const uint4*>(xl + base);
        const float s = xsc[base >> 7];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            int sh = __dp4a((int)qq[r][c].x, (int)h4.x, 0);
            sh = __dp4a((int)qq[r][c].y, (int)h4.y, sh);
            sh = __dp4a((int)qq[r][c].z, (int)h4.z, sh);
            sh = __dp4a((int)qq[r][c].w, (int)h4.w, sh);
            if constexpr (X16) {
                int sl = __dp4a((int)qq[r][c].x, (int)l4.x, 0);
                sl = __dp4a((int)qq[r][c].y, (int)l4.y, sl);
                sl = __dp4a((int)qq[r][c].z, (int)l4.z, sl);
                sl = __dp4a((int)qq[r][c].w, (int)l4.w, sl);
                acc[r] = fmaf(e[r][c] * s, (float)(sh * 256 + sl), acc[r]);
            } else {
                acc[r] = fmaf(e[r][c] * s, (float)sh, acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        float a = acc[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && row0 + r < N) y[row0 + r] = cvt_out<OutT>(a);
    }
}

template <int KT, int RW, bool X16, bool ACT, typename OutT>
static void launch_h_inst(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, bool fwht, float cs, OutT* y, cudaStream_t st) {
    k_gemv_q8h<KT, RW, X16, ACT, OutT><<<dim3((N + 8 * RW - 1) / (8 * RW)), 256, 0, st>>>(q, sc, x, N, fwht ? 1 : 0, cs, y);
}
template <int RW, bool X16, bool ACT, typename OutT>
static void launch_h_k(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    switch (K) {
        case 1536: launch_h_inst<1536, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 3072: launch_h_inst<3072, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 4096: launch_h_inst<4096, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 6144: launch_h_inst<6144, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        default: break;
    }
}
// rw: rows per warp (1, 2, 4); x16: 16-bit activation planes
template <bool ACT, typename OutT>
static void launch_h(int rw, bool x16, const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    if (x16) {
        if (rw >= 4) launch_h_k<4, true, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else if (rw >= 2) launch_h_k<2, true, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else launch_h_k<1, true, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
    } else {
        if (rw >= 4) launch_h_k<4, false, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else if (rw >= 2) launch_h_k<2, false, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else launch_h_k<1, false, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
    }
}

// ------------------------------------------------------------------------------------------------
// TB=8 LDS-staged multi-token decode trunk GEMV (S8_K and S4_K, M = 1..8, any K % 512 == 0).
// Supports both 2-plane (X16=true, bit-exact to k_gemv_q8dg) and 1-plane INT8 (X16=false, halves
// LDS & dp4a ops), and RW in {1, 2} rows per warp (RW=2 amortizes LDS activation reads 2x).
// ------------------------------------------------------------------------------------------------
template <int CODE, int MT, bool X16, int RW, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_lds_tb(
    const void* __restrict__ w_raw, const float* __restrict__ w_sc,
    const uint16_t* __restrict__ w_sd, const uint32_t* __restrict__ w_su,
    const int8_t* __restrict__ xh, const int8_t* __restrict__ xl, const float* __restrict__ xsc,
    int M, int N, int K, OutT* __restrict__ y) {
    alignas(16) __shared__ int8_t s_xh[MT][512];
    alignas(16) __shared__ int8_t s_xl[X16 ? MT : 1][X16 ? 512 : 16];
    __shared__ float s_xsc[MT][4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row0 = ((int)blockIdx.x * 8 + warp) * RW;
    const int NCH = K >> 7;

    float acc[RW][MT];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;

    #pragma unroll 1
    for (int c = 0; c < K; c += 512) {
        const int n_u4 = MT * 32;  // 32 uint4 (512 B) per token -> <= 256 uint4 total
        if (tid < n_u4) {
            const int tm = tid >> 5, c16 = tid & 31;
            if (tm < M) {
                const size_t goff = (size_t)tm * K + c + c16 * 16;
                *reinterpret_cast<uint4*>(&s_xh[tm][c16 * 16]) = *reinterpret_cast<const uint4*>(xh + goff);
                if constexpr (X16) *reinterpret_cast<uint4*>(&s_xl[tm][c16 * 16]) = *reinterpret_cast<const uint4*>(xl + goff);
            }
        }
        if (tid < MT * 4) {
            const int tm = tid >> 2, sub = tid & 3;
            s_xsc[tm][sub] = (tm < M) ? xsc[tm * NCH + (c >> 7) + sub] : 0.f;
        }
        __syncthreads();

        if (row0 < N) {
            const int base = c + lane * 16;
            const int lbase = lane * 16;
            const int lsub = lane >> 3;
            int w0[RW], w1[RW], w2[RW], w3[RW];
            float ec[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = min(row0 + r, N - 1);
                if constexpr (CODE == DC_S8) {
                    const auto* q = static_cast<const int8_t*>(w_raw);
                    const uint4 qv = ncx_ldcs_u4(reinterpret_cast<const uint4*>(q + (size_t)row * K + base));
                    ec[r] = w_sc[(size_t)row * (K >> 6) + (base >> 6)];
                    w0[r] = (int)qv.x; w1[r] = (int)qv.y; w2[r] = (int)qv.z; w3[r] = (int)qv.w;
                } else {  // DC_S4
                    const auto* q4 = static_cast<const uint8_t*>(w_raw);
                    const uint2 qv = qsub::ldcs_u2(reinterpret_cast<const uint2*>(q4 + (size_t)row * (K >> 1) + (base >> 1)));
                    const size_t sb = (size_t)row * (K >> 8) + (base >> 8);
                    ec[r] = qsub::sk_half_eff(w_sd[sb], w_su[sb], (base >> 6) & 3);
                    w0[r] = qsub::s4_unpack4_lo(qv.x);
                    w1[r] = qsub::s4_unpack4_hi(qv.x);
                    w2[r] = qsub::s4_unpack4_lo(qv.y);
                    w3[r] = qsub::s4_unpack4_hi(qv.y);
                }
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint4 h4 = *reinterpret_cast<const uint4*>(&s_xh[m][lbase]);
                    uint4 l4 = make_uint4(0, 0, 0, 0);
                    if constexpr (X16) l4 = *reinterpret_cast<const uint4*>(&s_xl[m][lbase]);
                    const float xs = s_xsc[m][lsub];
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        int sh = __dp4a(w0[r], (int)h4.x, 0);
                        sh = __dp4a(w1[r], (int)h4.y, sh);
                        sh = __dp4a(w2[r], (int)h4.z, sh);
                        sh = __dp4a(w3[r], (int)h4.w, sh);
                        if constexpr (X16) {
                            int sl = __dp4a(w0[r], (int)l4.x, 0);
                            sl = __dp4a(w1[r], (int)l4.y, sl);
                            sl = __dp4a(w2[r], (int)l4.z, sl);
                            sl = __dp4a(w3[r], (int)l4.w, sl);
                            acc[r][m] = fmaf(ec[r] * xs, (float)(sh * 256 + sl), acc[r][m]);
                        } else {
                            acc[r][m] = fmaf(ec[r] * xs, (float)sh, acc[r][m]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        if (row0 + r < N) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                float a = acc[r][m];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0 && m < M) y[(size_t)m * N + row0 + r] = cvt_out<OutT>(a);
            }
        }
    }
}

static int g_hip_lds_tb = 0;

static int lds_tb_mode() {
    if (const char* v = std::getenv("NCX_HIP_LDS_TB")) return std::atoi(v);
    return g_hip_lds_tb;  // 0 = off, 1 = M >= 2 (gfx12 default via arch_table), 2 = M >= 1
}

template <int CODE, bool X16, int RW, typename OutT>
static void dispatch_lds_tb(
    const void* w_raw, const float* w_sc, const uint16_t* w_sd, const uint32_t* w_su,
    const int8_t* xh, const int8_t* xl, const float* xsc, int M, int N, int K, OutT* y, cudaStream_t st) {
    const dim3 grid((N + 8 * RW - 1) / (8 * RW));
    if (M == 1) k_gemv_lds_tb<CODE, 1, X16, RW, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, xh, xl, xsc, M, N, K, y);
    else if (M == 2) k_gemv_lds_tb<CODE, 2, X16, RW, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, xh, xl, xsc, M, N, K, y);
    else if (M <= 4) k_gemv_lds_tb<CODE, 4, X16, RW, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, xh, xl, xsc, M, N, K, y);
    else k_gemv_lds_tb<CODE, 8, X16, RW, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, xh, xl, xsc, M, N, K, y);
}

template <bool ACT>
__global__ void __launch_bounds__(32) k_dm_prep_i8(
    const __nv_bfloat16* __restrict__ x, int K, int fwht, float clamp_scale,
    int8_t* __restrict__ xh, float* __restrict__ xsc) {
    const int ch = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
    float v[4];
    const __nv_bfloat16* xr = x + (size_t)m * K + ch * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f = __bfloat162float(xr[i]);
        v[i] = ACT ? act_relu2(f, clamp_scale) : f;
    }
    if (fwht) warp_fwht128(v, lane);
    float s;
    uint32_t wh, wl;
    sm86q::quant128<false>(v, s, wh, wl);
    *reinterpret_cast<uint32_t*>(xh + (size_t)m * K + ch * 128 + lane * 4) = wh;
    if (lane == 0) xsc[(size_t)m * (K >> 7) + ch] = s;
}

template <int CODE, bool ACT, typename OutT>
static bool try_launch_lds_tb(
    const void* w_raw, const float* w_sc, const uint16_t* w_sd, const uint32_t* w_su,
    const __nv_bfloat16* x, int M, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    const int mode = lds_tb_mode();
    if (mode <= 0 || M < 1 || M > 8 || (K % 512) != 0) return false;
    static const int x16_env = std::getenv("NCX_HIP_LDS_X16") ? std::atoi(std::getenv("NCX_HIP_LDS_X16")) : 1;
    static const int rw_env = std::getenv("NCX_HIP_LDS_RW") ? std::atoi(std::getenv("NCX_HIP_LDS_RW")) : 1;
    const bool use_x16 = (x16_env != 0);
    // When X16=false (1-plane INT8), run for M >= 1 too so T=1 plain and T=2..8 verify stay 100% bit-identical!
    if (use_x16 && mode == 1 && M < 2) return false;
    const bool use_rw2 = (rw_env >= 2) && (N >= 16);
    if (!sm86q::dm_slots_ready()) dm_init_slots(nullptr);
    sm86q::DmSlot& s = sm86q::dm_slot_for(st);
    if (use_x16) {
        if (ACT) sm86q::k_dm_prep<true><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xl, s.xsc);
        else sm86q::k_dm_prep<false><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xl, s.xsc);
        if (use_rw2) dispatch_lds_tb<CODE, true, 2, OutT>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y, st);
        else dispatch_lds_tb<CODE, true, 1, OutT>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y, st);
    } else {
        if (ACT) k_dm_prep_i8<true><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xsc);
        else k_dm_prep_i8<false><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xsc);
        if (use_rw2) dispatch_lds_tb<CODE, false, 2, OutT>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y, st);
        else dispatch_lds_tb<CODE, false, 1, OutT>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y, st);
    }
    return true;
}


}  // namespace hipq

void set_hip_lds_tb(int mode) { hipq::g_hip_lds_tb = mode; }

void launch_gdp_fused(const __nv_bfloat16* fused_in, int T,
                      __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                      __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                      __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                      const float* A_log, const float* dt_bias, float* ssm_state,
                      const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                      int n_heads, float decay_lower_bound, float eps,
                      __nv_bfloat16* q_hist, __nv_bfloat16* k_hist,
                      __nv_bfloat16* v_hist, float* ssm_hist, cudaStream_t st) {
    (void)fused_in; (void)T; (void)q_st; (void)q_w; (void)k_st; (void)k_w;
    (void)v_st; (void)v_w; (void)A_log; (void)dt_bias; (void)ssm_state;
    (void)o_norm_w; (void)out; (void)n_heads; (void)decay_lower_bound; (void)eps;
    (void)q_hist; (void)k_hist; (void)v_hist; (void)ssm_hist; (void)st;
}
