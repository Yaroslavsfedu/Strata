// src/kernels/cpu/nvfp4_repack.cpp - see include/strata/kernels/cpu/nvfp4_repack.hpp.
//
// Baseline-ISA scalar code on purpose: it runs once per (layer, expert), the first time the pool asks
// for that blob, and never in a kernel's hot path.  Nothing here is compiled for a wide ISA, so the
// file joins no -mavx* property list and runs on every CPU the engine supports.
#include "strata/kernels/cpu/nvfp4_repack.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"   // cpu_avx2_ok / cpu_avx512_ok

#include <cstdlib>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

/// The E2M1 values doubled, in nibble order - the same sixteen bytes ggml-common.h's kvalues_fp4 holds
/// (the format's own constants, restated so this file stays a baseline TU with no ggml header).
constexpr int8_t kE2m1x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

constexpr size_t kBlkIn = 36;    // sizeof(block_nvfp4): d[4] then qs[32]
constexpr size_t kBlkOut = 68;   // 64 decoded values then d[4]

/// STRATA_NVFP4_REPACK: on unless set to exactly "0".  Read once per process.
bool repack_env_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NVFP4_REPACK");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

/// The rep kernels exist and this CPU will run one of them: the same choice native_expert.cpp's dispatch
/// makes (AVX-512 when available and not refused, else AVX2), read once per process.
bool rep_kernel_on() {
    static const bool on = [] {
        if (!repack_env_on()) return false;
        if (cpu_avx512_ok() && std::getenv("STRATA_NO_NVFP4_512") == nullptr) return true;
        return cpu_avx2_ok() && std::getenv("STRATA_NO_NVFP4_256") == nullptr;
    }();
    return on;
}

/// One row of n values: every 36-byte block becomes 68 bytes - the two values32() halves of the row's
/// 32 qs bytes in element order (low nibbles then high ones of each 8-byte group, as the AVX2 kernel's
/// pshufb interleaves them and the AVX-512 kernel's codes64 agrees on), then the block's d[4].
void rep_row(const uint8_t* src, uint8_t* dst, int64_t n) {
    const int nb = (int) (n / 64);
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* b = src + (size_t) ib * kBlkIn;
        uint8_t* o = dst + (size_t) ib * kBlkOut;
        const uint8_t* q = b + 4;   // qs[32] follows d[4] in block_nvfp4
        for (int half = 0; half < 2; ++half) {
            uint8_t* v = o + (size_t) half * 32;
            const uint8_t* qs = q + (size_t) half * 16;
            uint8_t lo[16], hi[16];
            for (int i = 0; i < 16; ++i) {
                lo[i] = (uint8_t) kE2m1x2[qs[i] & 0xF];
                hi[i] = (uint8_t) kE2m1x2[qs[i] >> 4];
            }
            for (int i = 0; i < 8; ++i) {
                v[i] = lo[i];
                v[8 + i] = hi[i];
                v[16 + i] = lo[8 + i];
                v[24 + i] = hi[8 + i];
            }
        }
        std::memcpy(o + 64, b, 4);
    }
}

}  // namespace

bool nvfp4_rep_available(const NativeFmt& f) noexcept {
    if (!rep_kernel_on()) return false;
    const bool gu_nv = f.gu_type == kNvfp4Type, d_nv = f.d_type == kNvfp4Type;
    if (!gu_nv && !d_nv) return false;
    if (gu_nv && (f.n_embd % 64 != 0 || f.n_embd / 64 > 64)) return false;
    if (d_nv && (f.n_ff % 64 != 0 || f.n_ff / 64 > 64)) return false;
    return true;
}

NativeFmt nvfp4_rep_fmt(const NativeFmt& f) noexcept {
    NativeFmt g = f;
    const bool gu_nv = f.gu_type == kNvfp4Type, d_nv = f.d_type == kNvfp4Type;
    const size_t gu_row = gu_nv ? (size_t) (f.n_embd / 64) * kBlkOut : f.gu_row;
    const size_t d_row = d_nv ? (size_t) (f.n_ff / 64) * kBlkOut : f.d_row;
    g.gu_row = gu_row;
    g.d_row = d_row;
    g.up_off = gu_row * (size_t) f.n_ff;
    g.down_off = 2 * g.up_off;
    g.bytes = g.down_off + d_row * (size_t) f.n_embd + (f.tail_off != 0 ? kNvfp4Tail : 0);
    g.tail_off = f.tail_off != 0 ? g.bytes - kNvfp4Tail : 0;
    g.nvfp4_rep = true;
    return g;
}

bool nvfp4_repack_blob(const uint8_t* src, const NativeFmt& f, uint8_t* dst) noexcept {
    if (src == nullptr || dst == nullptr) return false;
    const bool gu_nv = f.gu_type == kNvfp4Type, d_nv = f.d_type == kNvfp4Type;
    if (!gu_nv && !d_nv) return false;
    if (gu_nv && (f.n_embd % 64 != 0 || f.n_embd / 64 > 64 || f.n_embd <= 0)) return false;
    if (d_nv && (f.n_ff % 64 != 0 || f.n_ff / 64 > 64 || f.n_ff <= 0)) return false;
    if (f.gu_row == 0 || f.d_row == 0) return false;

    const NativeFmt out = nvfp4_rep_fmt(f);
    for (int64_t r = 0; r < f.n_ff; ++r) {   // gate
        if (gu_nv) rep_row(src + (size_t) r * f.gu_row, dst + (size_t) r * out.gu_row, f.n_embd);
        else std::memcpy(dst + (size_t) r * out.gu_row, src + (size_t) r * f.gu_row, f.gu_row);
    }
    for (int64_t r = 0; r < f.n_ff; ++r) {   // up, at up_off
        if (gu_nv)
            rep_row(src + f.up_off + (size_t) r * f.gu_row, dst + out.up_off + (size_t) r * out.gu_row, f.n_embd);
        else
            std::memcpy(dst + out.up_off + (size_t) r * out.gu_row, src + f.up_off + (size_t) r * f.gu_row, f.gu_row);
    }
    for (int64_t r = 0; r < f.n_embd; ++r) {   // down, at down_off
        if (d_nv)
            rep_row(src + f.down_off + (size_t) r * f.d_row, dst + out.down_off + (size_t) r * out.d_row, f.n_ff);
        else
            std::memcpy(dst + out.down_off + (size_t) r * out.d_row, src + f.down_off + (size_t) r * f.d_row, f.d_row);
    }
    if (f.tail_off != 0) std::memcpy(dst + out.tail_off, src + f.tail_off, kNvfp4Tail);
    return true;
}

}  // namespace strata::kernels::cpu