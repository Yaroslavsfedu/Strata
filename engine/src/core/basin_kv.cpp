// src/core/basin_kv.cpp - see include/strata/core/basin_kv.hpp.
//
// Pure host policy: no CUDA, no I/O, no threads.  The environment is read per call (the plan resolver asks a few
// times per session, and a test wants to move the knobs between checks); nothing here is on a hot path.
#include "strata/core/basin_kv.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace strata::core {
namespace basin_kv {
namespace {

long long env_num(const char* name, long long dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return dflt;
    return std::atoll(v);
}

}  // namespace

bool enabled() {
    const char* v = std::getenv("STRATA_BASINKV");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

uint64_t budget_bytes() {
    const long long mib = env_num("STRATA_BASINKV_BUDGET_MIB", 128);
    if (mib <= 0) return 0;
    return (uint64_t) mib * (uint64_t) (1 << 20);
}

int64_t sink_cells() {
    const long long n = env_num("STRATA_BASINKV_SINK", 64);
    return n > 0 ? n : 0;
}

int64_t window_cells() {
    const long long n = env_num("STRATA_BASINKV_WINDOW", 2048);
    return n > 0 ? n : 0;
}

int64_t block_cells() {
    const long long n = env_num("STRATA_BASINKV_BLOCK", 16);
    return n > 0 ? n : 16;
}

Plan plan(int64_t n_cells, uint64_t bytes_per_cell, uint64_t budget, const float* scores, int64_t n_blocks) {
    Plan p;
    p.n_cells = n_cells;
    if (n_cells <= 0) return p;
    p.keep.assign((size_t) n_cells, 0);

    const int64_t blk = block_cells();
    if (n_blocks <= 0) n_blocks = (n_cells + blk - 1) / blk;

    // The two regions that are never evicted: the sink prefix, then the recent window.
    int64_t used = 0;
    const int64_t sink = std::min<int64_t>((int64_t) n_cells, std::max<int64_t>(0, sink_cells()));
    for (int64_t i = 0; i < sink; ++i) p.keep[(size_t) i] = 1;
    used += sink;
    const int64_t win = std::min<int64_t>(n_cells - sink, std::max<int64_t>(0, window_cells()));
    for (int64_t i = n_cells - win; i < n_cells; ++i) p.keep[(size_t) i] = 1;
    used += win;

    if (bytes_per_cell != 0) {
        const uint64_t core = (uint64_t) used * bytes_per_cell;
        if (core > budget) p.clamped = true;   // the budget cannot hold the core; the core wins, and says so
    }

    // What the budget can still buy, in cells.
    int64_t left;
    if (bytes_per_cell == 0) {
        left = n_cells - used;                       // cells are free: keep everything else, ranked
    } else if (p.clamped) {
        left = 0;
    } else {
        const uint64_t room = budget - (uint64_t) used * bytes_per_cell;
        left = (int64_t) std::min<uint64_t>(room / bytes_per_cell, (uint64_t) (n_cells - used));
    }

    // Blocks in value order: scores descending, ties (and no scores at all) toward the frontier - the block with
    // the highest start cell first.  A block is taken whole, only while it fits, and never over cells already kept.
    if (left > 0 && n_blocks > 0) {
        std::vector<int64_t> order((size_t) n_blocks);
        for (int64_t b = 0; b < n_blocks; ++b) order[(size_t) b] = b;
        if (scores != nullptr) {
            std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t c) {
                if (scores[(size_t) a] != scores[(size_t) c]) return scores[(size_t) a] > scores[(size_t) c];
                return a > c;   // tie: the frontier's block first
            });
        } else {
            std::sort(order.begin(), order.end(), [](int64_t a, int64_t c) { return a > c; });
        }
        for (const int64_t b : order) {
            const int64_t b0 = b * blk;
            if (b0 >= n_cells) continue;
            const int64_t b1 = std::min<int64_t>(n_cells, b0 + blk);
            const int64_t sz = b1 - b0;
            if (sz > left) continue;
            bool over = false;
            for (int64_t i = b0; i < b1; ++i)
                if (p.keep[(size_t) i] != 0) { over = true; break; }
            if (over) continue;
            for (int64_t i = b0; i < b1; ++i) p.keep[(size_t) i] = 1;
            left -= sz;
            if (left <= 0) break;
        }
    }

    int64_t resident = 0;
    for (uint8_t k : p.keep) resident += k;
    p.resident_cells = resident;
    p.resident_bytes = bytes_per_cell == 0 ? 0 : (uint64_t) resident * bytes_per_cell;
    return p;
}

int64_t resident_cells(int64_t n_cells, uint64_t bytes_per_cell) {
    if (n_cells <= 0) return 0;
    const uint64_t budget = budget_bytes();
    if (bytes_per_cell == 0) return n_cells;
    const int64_t cap = (int64_t) std::min<uint64_t>(budget / bytes_per_cell, (uint64_t) n_cells);
    const int64_t floor = std::min<int64_t>(n_cells, std::max<int64_t>(0, sink_cells()) + std::max<int64_t>(0, window_cells()));
    return std::max(cap, floor);
}

}  // namespace basin_kv
}  // namespace strata::core