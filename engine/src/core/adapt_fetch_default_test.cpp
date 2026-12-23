// src/core/adapt_fetch_default_test.cpp - the STRATA_ADAPT_FETCH=2 default rule of an sm_86 (Ampere) card
// with at most kAdaptFetchLowVramBytes (13 GiB) of memory, and that the removed sm_120 / Blackwell ranks no
// longer carry a table at all.  No GPU needed.  Its own program (not nv_defaults_test) because apply_nv_defaults
// reads strata::qwen_defaults_026(), which caches STRATA_DEFAULTS at its first call; this test never sets it.
#include "strata/core/nv_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void unset(const char* k) { unsetenv(k); }
static void put(const char* k, const char* v) { setenv(k, v, 1); }
static const char* val(const char* k) { return std::getenv(k); }

using Table = std::vector<std::pair<std::string, std::string>>;
static bool has(const Table& t, const char* k, const char* v) {
    for (const auto& kv : t)
        if (kv.first == k) return kv.second == v;
    return false;
}
static bool lacks(const Table& t, const char* k) {
    for (const auto& kv : t)
        if (kv.first == k) return false;
    return true;
}
static bool in(const std::vector<std::string>& v, const char* k) {
    for (const auto& s : v)
        if (s == k) return true;
    return false;
}

// every switch the Ampere table can set, cleared between cases so a prior case cannot leak into the next
static void clear_table_env() {
    for (const char* k : {
             "STRATA_ADAPT_LAG", "STRATA_CPU_IQ_ALL_EXACT1", "STRATA_SIDE_MIXER", "STRATA_ATTN_DAILY",
             "STRATA_GR_UP75", "STRATA_GU_SWIGLU", "STRATA_QSA_ROWS", "STRATA_B6_MMVQ_ROWS", "STRATA_DEQUANT_SIDE",
             "STRATA_LFUSE", "STRATA_PLE_COMPACT", "STRATA_PLE_COPY_STREAM", "STRATA_PF_FUSED_KQ", "STRATA_HC_UPMIX",
             "STRATA_Q80_ROWS1", "STRATA_EXP_MODE", "STRATA_PREFILL_CPU_SHARE_NT", "STRATA_QFUSE", "STRATA_SMALL_UNR",
             "STRATA_RTX30_Q4", "STRATA_KQP_CUDA", "STRATA_KQP_CUDA_FAST", "STRATA_HC_BF16TC", "STRATA_K256_CPASYNC",
             "STRATA_PF_GEMM_W8A8", "STRATA_PA_I8_TR", "STRATA_DQ_FAST", "STRATA_Q8_V70", "STRATA_MMVQ_IL_86Q",
             "STRATA_ATTN_PF", "STRATA_UC_SWZ", "STRATA_VHEAD_BITPLANE", "STRATA_ADAPT_FETCH", "STRATA_VERIFY_DEVICE_HITS",
             "STRATA_DF_PLE", "STRATA_GRAPH_PRIO", "STRATA_LFUSE_PAIR", "STRATA_BATCH_SIDE_MIXER",
             "STRATA_BATCH_QSA_STREAM_OPT", "STRATA_BATCH_SLOT_RUNS"})
        unset(k);
    unset("STRATA_SM86_PERF");
    unset("STRATA_SM120_PERF");
}

int main() {
    using namespace strata::core;
    const uint64_t GiB = 1ull << 30;
    clear_table_env();

    // the card rule: an sm_86 card of at most 13 GiB; every other rank, and an unknown memory size, is no
    CHECK(kAdaptFetchMaxVramBytes == 16 * GiB);
    CHECK(kAdaptFetchLowVramBytes == 13 * GiB);
    CHECK(adapt_fetch_default_card(8, 6, 8 * GiB));                      // RTX 3070 8 GB
    CHECK(adapt_fetch_default_card(8, 6, 12 * GiB));                     // RTX 3060 12 GB
    CHECK(adapt_fetch_default_card(8, 6, 13 * GiB));                     // exactly the line
    CHECK(!adapt_fetch_default_card(8, 6, 13 * GiB + 1));                // one byte over
    CHECK(!adapt_fetch_default_card(8, 6, 16 * GiB));                    // RTX A4000 16 GB
    CHECK(!adapt_fetch_default_card(8, 6, 24 * GiB));                    // RTX 3090 / A5000 24 GB
    CHECK(!adapt_fetch_default_card(8, 6, 0));                           // memory unknown: no
    CHECK(!adapt_fetch_default_card(12, 0, 12 * GiB));                   // the sm_120 rule went with the Blackwell removal
    CHECK(!adapt_fetch_default_card(12, 0, 8 * GiB));
    CHECK(!adapt_fetch_default_card(9, 0, 8 * GiB));                     // Hopper
    CHECK(!adapt_fetch_default_card(8, 9, 8 * GiB));                     // Ada
    CHECK(!adapt_fetch_default_card(8, 0, 8 * GiB));                     // Ampere DC (A100)
    CHECK(!adapt_fetch_default_card(7, 0, 8 * GiB));                     // Volta
    CHECK(!adapt_fetch_default_card(6, 0, 8 * GiB));                     // Pascal

    // the Ampere table carries ADAPT_FETCH=2 at <= 13 GiB and not above it; the removed ranks carry no table
    CHECK(has(nv_default_env(8, 6, false, 12 * GiB), "STRATA_ADAPT_FETCH", "2"));
    CHECK(lacks(nv_default_env(8, 6, false, 16 * GiB), "STRATA_ADAPT_FETCH"));
    CHECK(nv_default_env(12, 0, false).empty());                         // sm_120: gone
    CHECK(nv_default_env(12, 1, false).empty());                         // GB10: gone
    CHECK(nv_default_env(12, 0, false, 12 * GiB).empty());
    CHECK(lacks(nv_default_env(7, 0, false, 16 * GiB), "STRATA_ADAPT_FETCH"));
    CHECK(lacks(nv_default_env(9, 0, false, 16 * GiB), "STRATA_ADAPT_FETCH"));

    // apply_nv_defaults: sets the environment where the user has not, and reports the ADAPT_FETCH default
    {
        clear_table_env();
        const auto set = apply_nv_defaults(8, 6, 12 * GiB);
        CHECK(in(set, "STRATA_ADAPT_FETCH"));
        const char* v = val("STRATA_ADAPT_FETCH");
        CHECK(v != nullptr && std::string(v) == "2");
        CHECK(adapt_fetch_is_default());
    }
    {   // over 13 GiB: no ADAPT_FETCH, the flag is false
        clear_table_env();
        const auto set = apply_nv_defaults(8, 6, 24 * GiB);
        CHECK(!in(set, "STRATA_ADAPT_FETCH"));
        CHECK(val("STRATA_ADAPT_FETCH") == nullptr);
        CHECK(!adapt_fetch_is_default());
    }
    {   // the user's own value wins, 0 included (the way back), and then the flag is false
        for (const char* mine : {"0", "1", "2"}) {
            clear_table_env();
            put("STRATA_ADAPT_FETCH", mine);
            const auto set = apply_nv_defaults(8, 6, 12 * GiB);
            CHECK(!in(set, "STRATA_ADAPT_FETCH"));
            const char* v = val("STRATA_ADAPT_FETCH");
            CHECK(v != nullptr && std::string(v) == mine);
            CHECK(!adapt_fetch_is_default());
        }
    }
    {   // STRATA_SM86_PERF=0: nothing of the Ampere table is set, so no switch either
        clear_table_env();
        put("STRATA_SM86_PERF", "0");
        const auto set = apply_nv_defaults(8, 6, 12 * GiB);
        CHECK(set.empty() && val("STRATA_ADAPT_FETCH") == nullptr && !adapt_fetch_is_default());
    }
    {   // a removed rank sets nothing at all
        clear_table_env();
        const auto set = apply_nv_defaults(12, 0, 12 * GiB);
        CHECK(set.empty() && !adapt_fetch_is_default());
    }
    clear_table_env();
    if (fails == 0) std::printf("adapt_fetch_default_test: ok\n");
    return fails == 0 ? 0 : 1;
}
