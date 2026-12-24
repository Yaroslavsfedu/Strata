// src/core/basin_kv_test.cpp - the BasinKV retention policy: budget, sink, window, score order, determinism.
//
// The policy is the part of BasinKV that decides anything, so it is the part that gets tested here: every check
// below is a claim a wrong implementation would break - the budget is respected to the byte, the two inviolable
// regions are exactly the ones the docs name, a high-scored block beats an older one, and the same inputs always
// produce the same keep[].
#include "strata/core/basin_kv.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

void set_env(const char* name, const char* value) {
    if (value == nullptr) {
        unsetenv(name);
        return;
    }
    setenv(name, value, 1);
}

void clear_env() {
    set_env("STRATA_BASINKV", nullptr);
    set_env("STRATA_BASINKV_BUDGET_MIB", nullptr);
    set_env("STRATA_BASINKV_SINK", nullptr);
    set_env("STRATA_BASINKV_WINDOW", nullptr);
    set_env("STRATA_BASINKV_BLOCK", nullptr);
}

}  // namespace

int main() {
    using namespace strata::core;

    // ---- the environment's defaults, and the off switch ----
    clear_env();
    check(!basin_kv::enabled(), "unset STRATA_BASINKV is off");
    check(basin_kv::budget_bytes() == 128ull << 20, "the default budget is 128 MiB");
    check(basin_kv::sink_cells() == 64, "the default sink is 64 cells");
    check(basin_kv::window_cells() == 2048, "the default window is 2048 cells");
    check(basin_kv::block_cells() == 16, "the default block is 16 cells");
    set_env("STRATA_BASINKV", "0");
    check(!basin_kv::enabled(), "STRATA_BASINKV=0 is off");
    set_env("STRATA_BASINKV", "1");
    check(basin_kv::enabled(), "STRATA_BASINKV=1 is on");

    // ---- the budget is respected to the byte, and the two regions are the ones named ----
    // 1000 cells at 100 B: a 50000 B budget buys 500 cells; sink 64 + window 128 are marked first, the remaining
    // 308 cells go to whole 16-cell blocks nearest the frontier - 19 of them (304 cells), the 4-cell remainder
    // buys nothing, so the resident set is 496 cells / 49600 B, never over budget.
    set_env("STRATA_BASINKV_SINK", "64");
    set_env("STRATA_BASINKV_WINDOW", "128");
    set_env("STRATA_BASINKV_BLOCK", "16");
    {
        const basin_kv::Plan p = basin_kv::plan(1000, 100, 50000, nullptr, -1);
        check(p.n_cells == 1000 && (int) p.keep.size() == 1000, "the plan covers every cell");
        check(!p.clamped, "a budget above the core is not clamped");
        check(p.resident_cells == 496, "the resident set is the budget rounded down to whole blocks");
        check(p.resident_bytes == 49600 && p.resident_bytes <= 50000, "the budget is never exceeded");
        bool sink_ok = true, window_ok = true, middle_ok = true;
        for (int i = 0; i < 64; ++i) sink_ok &= p.keep[i] == 1;
        for (int i = 872; i < 1000; ++i) window_ok &= p.keep[i] == 1;
        for (int i = 560; i < 864; ++i) middle_ok &= p.keep[i] == 1;   // blocks 35..53, the 19 the room pays for
        check(sink_ok, "the sink prefix is resident");
        check(window_ok, "the recent window is resident");
        check(middle_ok, "the blocks nearest the window fill the rest");
        check(p.keep[544] == 0 && p.keep[559] == 0, "what the remainder cannot pay for stays cold");
    }

    // ---- a budget below the core is exceeded, not silently truncated ----
    {
        const basin_kv::Plan p = basin_kv::plan(1000, 100, 10000, nullptr, -1);
        check(p.clamped, "a budget under sink+window reports clamped");
        check(p.resident_cells == 192, "the core alone stays resident when the budget cannot hold it");
        check(p.keep[0] == 1 && p.keep[999] == 1, "the core's ends are the sink's first and the window's last");
    }

    // ---- scores outrank recency; ties and no-scores fall back to the frontier ----
    set_env("STRATA_BASINKV_WINDOW", "0");
    {
        // 640 cells, sink 64, no window, 10 B per cell, a 2000 B budget: 640 - 640/10... the room is (2000-640)/10
        // = 136 cells, so 8 whole blocks of 16 go in - and the first two are the SCORED ones, wherever they sit.
        std::vector<float> scores(40, 0.f);
        scores[10] = 9.f;   // cells 160-175
        scores[20] = 5.f;   // cells 320-335
        const basin_kv::Plan p = basin_kv::plan(640, 10, 2000, scores.data(), 40);
        check(p.keep[160] == 1 && p.keep[175] == 1, "the top-scored block is resident");
        check(p.keep[320] == 1 && p.keep[335] == 1, "the second-scored block is resident");
        check(p.keep[624] == 1 && p.keep[639] == 1, "the frontier's block is resident");
        check(p.resident_cells == 64 + 8 * 16, "eight whole blocks fit the room");
        check(p.resident_bytes == (uint64_t) p.resident_cells * 10, "the bytes are the cells' cost");
    }

    // ---- determinism, and a tie broken toward the frontier ----
    {
        std::vector<float> scores(63, 0.f);
        scores[7] = 1.f;
        scores[40] = 1.f;   // an exact tie: the frontier's block (40) must be bought first
        const basin_kv::Plan a = basin_kv::plan(1000, 100, 8000, scores.data(), 63);
        const basin_kv::Plan b = basin_kv::plan(1000, 100, 8000, scores.data(), 63);
        check(a.keep == b.keep, "two runs of the same plan agree");
        check(a.resident_cells == 80, "the budget buys the sink plus one whole block");
        check(a.keep[640] == 1 && a.keep[655] == 1, "the tied score's frontier block wins the last slot");
        check(a.keep[112] == 0, "the older tied block waits for a budget that is not there");
    }

    // ---- the resolver's number: the budget in cells, floored by the core ----
    set_env("STRATA_BASINKV_BUDGET_MIB", "0");   // 0 MiB: the budget is empty, the core still stands
    set_env("STRATA_BASINKV_SINK", "64");
    set_env("STRATA_BASINKV_WINDOW", "128");
    check(basin_kv::budget_bytes() == 0, "a 0 MiB budget is 0 bytes");
    check(basin_kv::resident_cells(1000, 100) == 192, "an empty budget falls back to the core");
    set_env("STRATA_BASINKV_BUDGET_MIB", nullptr);
    check(basin_kv::resident_cells(1000, 0) == 1000, "free cells are all resident");
    check(basin_kv::resident_cells(0, 100) == 0, "no cells, no residents");
    check(basin_kv::resident_cells(50, 100) == 50, "a budget over the context keeps the context");

    clear_env();
    if (g_failures == 0) {
        std::printf("basin_kv_test: all checks passed\n");
        return 0;
    }
    std::printf("basin_kv_test: %d failure(s)\n", g_failures);
    return 1;
}