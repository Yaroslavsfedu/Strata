// src/kernels/cpu/nvfp4_repack_test.cpp - the load-time NVFP4 repack must change no answer.
//
// Three claims, checked here: the repacked layout is the arithmetic the kernels claim (the rep kernels'
// outputs are bit-identical to the original kernels' on the same activations, at every window width),
// the geometry rewrite is the one the kernels read (nvfp4_rep_fmt's offsets), and a format the repack
// does not own - or a geometry it will not touch - leaves the original bytes and the original path in
// place.  Synthetic packed blocks only, as native_arithmetic_parity does: no GPU, no model, no fixture.
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/nvfp4_avx2.hpp"
#include "strata/kernels/cpu/nvfp4_avx512.hpp"
#include "strata/kernels/cpu/nvfp4_repack.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"   // cpu_avx2_ok / cpu_avx512_ok

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

/// Bitwise equal outputs (the parity test's rule: NaN-safe, order-sensitive, no tolerance).
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

constexpr int kHidden = 512;   // 8 blocks of 64: the kernels' fit range
constexpr int kFF = 128;       // 2 blocks of 64

/// A synthetic NVFP4 expert blob with finite sub-block scales and a real tail, as the packers write it.
std::vector<uint8_t> synthetic_blob(const cpu::NativeFmt& f, std::mt19937& rng) {
    std::vector<uint8_t> blob(f.bytes);
    for (auto& b : blob) b = static_cast<uint8_t>(rng());
    for (size_t at = 0; at < f.down_off; at += 36) std::memset(blob.data() + at, 0x28, 4);
    if (f.d_type == cpu::kNvfp4Type)
        for (size_t at = f.down_off; at < (f.tail_off ? f.tail_off : blob.size()); at += 36)
            std::memset(blob.data() + at, 0x28, 4);
    if (f.tail_off) {
        const float tail[4] = {0.5f, 0.75f, 1.25f, 0.f};
        std::memcpy(blob.data() + f.tail_off, tail, sizeof tail);
    }
    return blob;
}

/// One (gu, down) geometry: repack it, run both kernel pairs over the same activations, demand the bits.
void check_geometry(int gu, int down) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu, down, kHidden, kFF, f, err)) {
        std::fprintf(stderr, "note: native_fmt(%d, %d) declined: %s\n", gu, down, err.c_str());
        return;
    }
    const bool nv = gu == cpu::kNvfp4Type || down == cpu::kNvfp4Type;
    if (!nv) {
        check(!cpu::nvfp4_rep_available(f), "a format without NVFP4 is never repacked");
        return;
    }
    if (!cpu::nvfp4_rep_available(f)) {
        std::printf("note: no rep kernel on this CPU (or STRATA_NVFP4_* off); skipping the geometry checks\n");
        return;
    }
    std::mt19937 rng(20261224 + gu * 10 + down);
    const std::vector<uint8_t> blob = synthetic_blob(f, rng);

    // The geometry rewrite: NVFP4 roles grow to 68-byte blocks, everything else is the original's.
    const cpu::NativeFmt r = cpu::nvfp4_rep_fmt(f);
    check(r.nvfp4_rep, "the repacked format says so");
    check(r.gu_type == f.gu_type && r.d_type == f.d_type && r.n_embd == f.n_embd && r.n_ff == f.n_ff,
          "the repacked format keeps the types and the shape");
    const size_t exp_gu_row = (gu == cpu::kNvfp4Type ? (size_t) (kHidden / 64) * 68 : f.gu_row);
    const size_t exp_d_row = (down == cpu::kNvfp4Type ? (size_t) (kFF / 64) * 68 : f.d_row);
    check(r.gu_row == exp_gu_row && r.d_row == exp_d_row, "the row sizes are the repacked ones");
    check(r.up_off == r.gu_row * (size_t) kFF && r.down_off == 2 * r.up_off, "the offsets follow the rows");
    check(r.tail_off == (f.tail_off ? r.bytes - 16 : 0), "the tail stays at the end");
    check(r.act_bytes == f.act_bytes && r.h_bytes == f.h_bytes, "the activations are untouched");

    std::vector<uint8_t> rep(r.bytes, 0xA5);
    check(cpu::nvfp4_repack_blob(blob.data(), f, rep.data()), "the repack rewrites the blob");

    // A non-NVFP4 role must have come across byte for byte, at its new offset.
    if (gu != cpu::kNvfp4Type)
        for (int64_t row = 0; row < f.n_ff; ++row)
            check(std::memcmp(rep.data() + (size_t) row * r.gu_row, blob.data() + (size_t) row * f.gu_row,
                              f.gu_row) == 0,
                  "the gate rows of the other format are copied untouched");
    if (down != cpu::kNvfp4Type)
        for (int64_t row = 0; row < f.n_embd; ++row)
            check(std::memcmp(rep.data() + r.down_off + (size_t) row * r.d_row,
                              blob.data() + f.down_off + (size_t) row * f.d_row, f.d_row) == 0,
                  "the down rows of the other format are copied untouched");
    if (f.tail_off)
        check(std::memcmp(rep.data() + r.tail_off, blob.data() + f.tail_off, 16) == 0, "the tail is copied");

    // Activations: the layer's own quantizer, over a few amplitudes, as the parity test does.
    std::vector<std::vector<uint8_t>> act(8, std::vector<uint8_t>(f.act_bytes));
    std::vector<std::vector<uint8_t>> hq(8, std::vector<uint8_t>(f.h_bytes));
    const void* ap[8];
    const void* hp[8];
    for (int t = 0; t < 8; ++t) {
        ap[t] = act[t].data();
        hp[t] = hq[t].data();
        std::vector<float> x(kHidden), h(kFF);
        for (auto& v : x) v = (float) (int) (rng() % 2049 - 1024) * 0.3f / 1024.f;
        for (auto& v : h) v = (float) (int) (rng() % 2049 - 1024) * 3.f / 1024.f;
        cpu::native_quant_act(f, x.data(), act[t].data());
        cpu::native_quant_h(f, h.data(), hq[t].data());
    }

    for (int nt : {1, 2, 3, 5, 8}) {
        std::vector<float> g0((size_t) nt * kFF, -1.f), g1 = g0, d0((size_t) nt * kHidden, -1.f), d1 = d0;
        std::vector<float*> ga(nt), gb(nt), da(nt), db(nt);
        for (int t = 0; t < nt; ++t) {
            ga[t] = g0.data() + (size_t) t * kFF;
            gb[t] = g1.data() + (size_t) t * kFF;
            da[t] = d0.data() + (size_t) t * kHidden;
            db[t] = d1.data() + (size_t) t * kHidden;
        }
        const float sg = gu == cpu::kNvfp4Type ? 0.5f : 1.f, su = gu == cpu::kNvfp4Type ? 0.75f : 1.f;
        const float sd = down == cpu::kNvfp4Type ? 1.25f : 1.f;
        if (gu == cpu::kNvfp4Type) {
            if (cpu::cpu_avx512_ok()) {
                cpu::nvfp4_512_gu_rows(blob.data(), f.gu_row, f.up_off, kHidden, ap, nt, ga.data(), 0, kFF, sg, su);
                cpu::nvfp4_512_gu_rows_rep(rep.data(), r.gu_row, r.up_off, kHidden, ap, nt, gb.data(), 0, kFF, sg, su);
                check(same_bits(g0, g1), "the AVX-512 gate/up rows are the repacked rows, bit for bit");
            }
            if (cpu::cpu_avx2_ok()) {
                g0.assign(g0.size(), -1.f);
                cpu::nvfp4_256_gu_rows(blob.data(), f.gu_row, f.up_off, kHidden, ap, nt, ga.data(), 0, kFF, sg, su);
                cpu::nvfp4_256_gu_rows_rep(rep.data(), r.gu_row, r.up_off, kHidden, ap, nt, gb.data(), 0, kFF, sg, su);
                check(same_bits(g0, g1), "the AVX2 gate/up rows are the repacked rows, bit for bit");
            }
        }
        if (down == cpu::kNvfp4Type) {
            if (cpu::cpu_avx512_ok()) {
                cpu::nvfp4_512_rows(blob.data() + f.down_off, f.d_row, kFF, hp, nt, da.data(), 0, kHidden, sd);
                cpu::nvfp4_512_rows_rep(rep.data() + r.down_off, r.d_row, kFF, hp, nt, db.data(), 0, kHidden, sd);
                check(same_bits(d0, d1), "the AVX-512 down rows are the repacked rows, bit for bit");
            }
            if (cpu::cpu_avx2_ok()) {
                d0.assign(d0.size(), -1.f);
                cpu::nvfp4_256_rows(blob.data() + f.down_off, f.d_row, kFF, hp, nt, da.data(), 0, kHidden, sd);
                cpu::nvfp4_256_rows_rep(rep.data() + r.down_off, r.d_row, kFF, hp, nt, db.data(), 0, kHidden, sd);
                check(same_bits(d0, d1), "the AVX2 down rows are the repacked rows, bit for bit");
            }
        }
    }
}

}  // namespace

int main() {
    check_geometry(cpu::kNvfp4Type, cpu::kNvfp4Type);   // the all-NVFP4 expert
    check_geometry(cpu::kNvfp4Type, 20);                // NVFP4 gate/up, IQ4_NL down: a mixed expert
    check_geometry(22, cpu::kNvfp4Type);                // and the other way round
    check_geometry(22, 20);                             // no NVFP4 at all: never repacked

    // A geometry the kernels will not touch is refused, not rewritten.
    {
        cpu::NativeFmt f;
        std::string err;
        if (cpu::native_fmt(cpu::kNvfp4Type, cpu::kNvfp4Type, 100, 128, f, err)) {
            // 100 values are not whole 64-value blocks: the repack must say no
            check(!cpu::nvfp4_rep_available(f), "a row that is not whole blocks is not repacked");
            std::vector<uint8_t> out(1 << 16, 0);
            check(!cpu::nvfp4_repack_blob(out.data(), f, out.data()), "the repack refuses the ragged row");
        }
    }

    if (g_failures == 0) {
        std::printf("nvfp4_repack_test: all checks passed\n");
        return 0;
    }
    std::printf("nvfp4_repack_test: %d failure(s)\n", g_failures);
    return 1;
}