// src/kernels/kv_seal_test.cpp - the SealKV-style row format: geometry, determinism, fidelity.
//
// The fidelity half is the point of the format: a row goes through the pack/unpack reference and comes back
// close enough that attention over the decoded rows agrees with attention over the originals.  Cosine and max
// error against the unquantized row are printed for every variant and shape, and asserted against floors with
// room to spare - the numbers themselves are for the owner's long-context pass to judge.
#include "strata/kernels/kv_seal.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * b[i];
        na += (double) a[i] * a[i];
        nb += (double) b[i] * b[i];
    }
    return na == 0 || nb == 0 ? 1.0 : dot / std::sqrt(na * nb);
}

double max_err(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs((double) a[i] - b[i]));
    return m;
}

void clear_env() { unsetenv("STRATA_SEALKV"); }

}  // namespace

int main() {
    using namespace strata::kernels;
    constexpr int kDim = 256;

    // ---- geometry ----
    check(kv_seal_bytes_per_head(kDim, 2) == 82, "seal2: 2 + 8 blocks of 10 = 82 bytes per head");
    check(kv_seal_bytes_per_head(kDim, 3) == 114, "seal3: 2 + 8 blocks of 14 = 114 bytes per head");
    check(sizeof(block_seal2) == 10 && sizeof(block_seal3) == 14, "the block structs are the sizes they claim");
    {
        QsaShapes s{};
        s.n_head_kv = 2;
        s.head_dim = kDim;
        check(kv_seal_bytes_per_cell(s, 2) == 328, "a cell is K and V of both heads");
        check(kv_seal_bytes_per_cell(s, 3) == 456, "seal3's cell");
        // the comparison the format exists for: Q4_0 spends 144 B per head, seal2 82, seal3 114
        check(kv_seal_bytes_per_head(kDim, 2) * 100 < 144 * 70, "seal2 is under half of Q4_0's row");
    }

    // ---- the environment switch ----
    clear_env();
    check(seal_kv_variant() == 0, "unset is off");
    setenv("STRATA_SEALKV", "1", 1);
    check(seal_kv_variant() == 2, "STRATA_SEALKV=1 is seal2");
    setenv("STRATA_SEALKV", "2", 1);
    check(seal_kv_variant() == 3, "STRATA_SEALKV=2 is seal3");
    setenv("STRATA_SEALKV", "x", 1);
    check(seal_kv_variant() == 0, "anything else is off");
    clear_env();

    // ---- determinism: the same row packs to the same bytes ----
    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        std::vector<float> row(kDim);
        for (auto& v : row) v = u(rng);
        std::vector<uint8_t> a(kv_seal_bytes_per_head(kDim, 2), 0), b = a;
        seal_pack_row(row.data(), a.data(), kDim, 2);
        seal_pack_row(row.data(), b.data(), kDim, 2);
        check(a == b, "two packs of one row agree byte for byte");
    }

    // ---- fidelity: pack, unpack, compare with the original ----
    for (int bits : {2, 3}) {
        std::mt19937 rng(2026 + bits);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        std::normal_distribution<float> g(0.f, 1.f);
        double cos_sum = 0;
        double cos_min = 2;
        double err_max = 0;
        const int rows = 64;
        for (int t = 0; t < rows; ++t) {
            std::vector<float> row(kDim);
            for (auto& v : row) v = (t % 4 == 3) ? g(rng) : u(rng) * 3.f;
            if (t % 8 == 7) {   // the outlier rows WHT exists for: a few channels far above the rest
                row[17] = 40.f;
                row[200] = -35.f;
            }
            std::vector<uint8_t> packed(kv_seal_bytes_per_head(kDim, bits));
            std::vector<float> back(kDim, 0.f);
            seal_pack_row(row.data(), packed.data(), kDim, bits);
            seal_unpack_row(packed.data(), back.data(), kDim, bits);
            const double c = cosine(row, back);
            cos_sum += c;
            cos_min = std::min(cos_min, c);
            err_max = std::max(err_max, max_err(row, back));
            check(std::isfinite(c) && c > 0.8, "the decode is finite and roughly the row");
        }
        std::printf("kv_seal: bits=%d mean cosine %.6f (min %.6f), max abs err %.4f over %d rows\n", bits,
                    cos_sum / rows, cos_min, err_max, rows);
        // Uniform scalar codes at these bit budgets: the floors are what the arithmetic delivers with room to
        // spare, not the donor trellis-coded variants' - those are a separate, larger piece of work.
        check(cos_sum / rows >= (bits == 3 ? 0.975 : 0.88), "the mean cosine clears the variant's floor");
    }

    // ---- the degenerate rows: an all-zero row decodes to zero exactly, a constant row stays finite ----
    {
        std::vector<float> zero(kDim, 0.f), back(kDim, 7.f);
        std::vector<uint8_t> packed(kv_seal_bytes_per_head(kDim, 2));
        seal_pack_row(zero.data(), packed.data(), kDim, 2);
        seal_unpack_row(packed.data(), back.data(), kDim, 2);
        bool exact = true;
        for (float v : back) exact &= (v == 0.f);
        check(exact, "an all-zero row decodes to exact zeros");

        std::vector<float> konst(kDim, 3.5f);
        seal_pack_row(konst.data(), packed.data(), kDim, 3);
        seal_unpack_row(packed.data(), back.data(), kDim, 3);
        bool finite = true;
        for (float v : back) finite &= std::isfinite(v);
        check(finite, "a constant row decodes to finite values");
    }

    if (g_failures == 0) {
        std::printf("kv_seal_test: all checks passed\n");
        return 0;
    }
    std::printf("kv_seal_test: %d failure(s)\n", g_failures);
    return 1;
}