// src/core/nv_defaults_test.cpp - the NVIDIA per-architecture default tables (no GPU needed): the sm_86 and sm_120 tables,
// their off switches, and that every other rank's table is gone.
#include "strata/core/emulate.hpp"
#include "strata/core/lookup_default.hpp"
#include "strata/core/nv_arch_class.hpp"
#include "strata/core/nv_chunk.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/prefill/nvfp4_prefill_mode.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void unset(const char* k) {
    unsetenv(k);
}
static void put(const char* k, const char* v) {
    setenv(k, v, 1);
}

static const std::string* find(const std::vector<std::pair<std::string, std::string>>& t, const char* k) {
    for (const auto& kv : t)
        if (kv.first == k) return &kv.second;
    return nullptr;
}

int main() {
    using namespace strata::core;
    unset("STRATA_SM120_PERF");
    unset("STRATA_SM86_PERF");
    unset("STRATA_EMULATE_CC");
    unset("STRATA_Q4_OPT");
    // The classifier keeps the two built ranks and nothing else
    CHECK(classify_nv_arch(12, 0, 188) == NvArchClass::BwBig);
    CHECK(classify_nv_arch(12, 0, 170) == NvArchClass::BwBig);
    CHECK(classify_nv_arch(12, 0, 84)  == NvArchClass::BwSmall);
    CHECK(classify_nv_arch(12, 0, 110) == NvArchClass::BwSmall);
    CHECK(classify_nv_arch(8, 6, 82)   == NvArchClass::Ampere);
    CHECK(classify_nv_arch(12, 1, 48)  == NvArchClass::Unknown);   // GB10
    CHECK(classify_nv_arch(10, 0, 148) == NvArchClass::Unknown);   // BW_DC
    CHECK(classify_nv_arch(9, 0, 132)  == NvArchClass::Unknown);   // Hopper
    CHECK(classify_nv_arch(8, 9, 128)  == NvArchClass::Unknown);   // Ada
    CHECK(classify_nv_arch(8, 0, 108)  == NvArchClass::Unknown);   // Ampere DC
    CHECK(classify_nv_arch(7, 5, 68)   == NvArchClass::Unknown);   // Turing
    CHECK(classify_nv_arch(7, 0, 80)   == NvArchClass::Unknown);   // Volta
    CHECK(classify_nv_arch(6, 0, 56)   == NvArchClass::Unknown);   // Pascal GP100
    CHECK(classify_nv_arch(6, 1, 30)   == NvArchClass::Unknown);   // Pascal GP102

    const bool q4 = strata::core::q4_opt_enabled();
#ifdef STRATA_Q4_OPT
    const size_t kSm120Base = 20 + (q4 ? 7 : 0);
#else
    const size_t kSm120Base = 20;
#endif
    // STRATA_PREFILL_NVFP4 resolution in builds without MMQ: w4a4 routes to fp4_tc where available and degrades to w4a8 (never FP16 cuBLAS) elsewhere
    {
        using strata::prefill::Nvfp4PrefillPath;
        using strata::prefill::nvfp4_fused_covers;
        using strata::prefill::resolve_nvfp4_prefill_path;
        bool deg = true;
        CHECK(resolve_nvfp4_prefill_path(nullptr, false, false, &deg) == Nvfp4PrefillPath::FusedW4A8 && !deg);
        CHECK(resolve_nvfp4_prefill_path("", true, false, &deg) == Nvfp4PrefillPath::FusedW4A8 && !deg);
        CHECK(resolve_nvfp4_prefill_path("w4a8", true, false, &deg) == Nvfp4PrefillPath::FusedW4A8 && !deg);
        CHECK(resolve_nvfp4_prefill_path("w4a4", true, false, &deg) == Nvfp4PrefillPath::FusedW4A4 && !deg);
        CHECK(resolve_nvfp4_prefill_path("w4a4", false, false, &deg) == Nvfp4PrefillPath::FusedW4A8 && deg);
        CHECK(resolve_nvfp4_prefill_path("w4a4", false, true, &deg) == Nvfp4PrefillPath::LegacyMmqOrF16 && !deg);
        CHECK(resolve_nvfp4_prefill_path("fp16", true, false, &deg) == Nvfp4PrefillPath::LegacyMmqOrF16 && !deg);
        CHECK(nvfp4_fused_covers("w4a4", true, false));
        CHECK(nvfp4_fused_covers("w4a4", false, false));
        CHECK(!nvfp4_fused_covers("fp16", true, false));
    }
    // sm_120 (RTX 50 / PRO Blackwell): BW-13/BW-G (minus opt-in L2_PF per #6431) + 0.2.19 exact overlap/PLE/quant fusions, fused K-quant prefill, wide CPU share, native mxf4nvf4; STRATA_DEFAULTS=026 and STRATA_SM120_PERF=0 leave it out
    {
        unset("STRATA_SM120_PERF");
        const auto t = nv_default_env(12, 0, false);
        CHECK(t.size() == kSm120Base && find(t, "STRATA_HC_UPMIX") && *find(t, "STRATA_HC_UPMIX") == "1");
        CHECK(!find(t, "STRATA_L2_PF"));                                                   // #6431: opt-in on sm_120
        CHECK(find(t, "STRATA_Q80_ROWS1") && *find(t, "STRATA_Q80_ROWS1") == "1");
        CHECK(find(t, "STRATA_EXP_MODE") && *find(t, "STRATA_EXP_MODE") == "8");
        CHECK(find(t, "STRATA_SIDE_MIXER") && *find(t, "STRATA_SIDE_MIXER") == "2");
        CHECK(find(t, "STRATA_DEQUANT_SIDE") && *find(t, "STRATA_DEQUANT_SIDE") == "1");
        CHECK(find(t, "STRATA_QFUSE") && *find(t, "STRATA_QFUSE") == "1");
        CHECK(find(t, "STRATA_LFUSE") && *find(t, "STRATA_LFUSE") == "1");
        CHECK(find(t, "STRATA_PLE_COMPACT") && *find(t, "STRATA_PLE_COMPACT") == "1");
        CHECK(find(t, "STRATA_PLE_COPY_STREAM") && *find(t, "STRATA_PLE_COPY_STREAM") == "1");
        CHECK(find(t, "STRATA_PF_FUSED_KQ") && *find(t, "STRATA_PF_FUSED_KQ") == "1");
        CHECK(!find(t, "STRATA_HC_Q8"));
        CHECK(find(t, "STRATA_PREFILL_CPU_SHARE_NT") && *find(t, "STRATA_PREFILL_CPU_SHARE_NT") == "32");
        CHECK(find(t, "STRATA_PREFILL_NVFP4") && *find(t, "STRATA_PREFILL_NVFP4") == "w4a4");
        CHECK(!find(t, "STRATA_VERIFY_DEVICE_HITS") && !find(t, "STRATA_ADAPT_FETCH"));
        // <= 16 GiB gets ADAPT_FETCH=2; > 16 GiB (RTX 5090 32 GB / RTX PRO 5000) gets VERIFY_DEVICE_HITS=1 + big extras
        const auto t16 = nv_default_env(12, 0, false, 16ull << 30);
        CHECK(find(t16, "STRATA_ADAPT_FETCH") && *find(t16, "STRATA_ADAPT_FETCH") == "2");
        CHECK(!find(t16, "STRATA_VERIFY_DEVICE_HITS"));
        const auto t32 = nv_default_env(12, 0, false, 32ull << 30);
        CHECK(find(t32, "STRATA_VERIFY_DEVICE_HITS") && *find(t32, "STRATA_VERIFY_DEVICE_HITS") == "1");
        CHECK(!find(t32, "STRATA_ADAPT_FETCH"));
#ifdef STRATA_Q4_OPT
        CHECK(find(t32, "STRATA_GRAPH_PRIO") && *find(t32, "STRATA_GRAPH_PRIO") == "1");
        CHECK(find(t32, "STRATA_LFUSE_PAIR") && *find(t32, "STRATA_LFUSE_PAIR") == "0");
        CHECK(find(t32, "STRATA_BATCH_SIDE_MIXER") && *find(t32, "STRATA_BATCH_SIDE_MIXER") == "1");
        CHECK(find(t32, "STRATA_BATCH_QSA_STREAM_OPT") && *find(t32, "STRATA_BATCH_QSA_STREAM_OPT") == "1");
        CHECK(find(t32, "STRATA_BATCH_SLOT_RUNS") && *find(t32, "STRATA_BATCH_SLOT_RUNS") == "1");
#else
        CHECK(!find(t32, "STRATA_GRAPH_PRIO") && !find(t32, "STRATA_LFUSE_PAIR"));
        CHECK(!find(t32, "STRATA_BATCH_SIDE_MIXER") && !find(t32, "STRATA_BATCH_QSA_STREAM_OPT") && !find(t32, "STRATA_BATCH_SLOT_RUNS"));
#endif
        CHECK(nv_default_env(12, 0, true).empty());
        put("STRATA_SM120_PERF", "0");
        CHECK(nv_default_env(12, 0, false).empty());
        put("STRATA_SM120_PERF", "1");
        CHECK(nv_default_env(12, 0, false).size() == kSm120Base);
        // BW_BIG vs BW_SMALL separation: RTX 5080 (84 SMs) keeps BW_SMALL table without BW_BIG-only MXFP8/PDL entries.
        const auto t_small = nv_default_env(12, 0, false, 16ull << 30, 13000, 84);
        CHECK(!find(t_small, "STRATA_PF_MXFP8") && !find(t_small, "STRATA_DF_PDL"));
        const auto t_big = nv_default_env(12, 0, false, 32ull << 30, 13000, 170);
        CHECK(find(t_big, "STRATA_PF_MXFP8") && *find(t_big, "STRATA_PF_MXFP8") == "1");
        CHECK(find(t_big, "STRATA_PF_FUSE_COMBINE_WRITE") && *find(t_big, "STRATA_PF_FUSE_COMBINE_WRITE") == "1");
        CHECK(find(t_big, "STRATA_DF_PDL") && *find(t_big, "STRATA_DF_PDL") == "1");
        unset("STRATA_SM120_PERF");
    }
    // #6747's window rule survives the tables: no table of this tree sets STRATA_GDN_SPLIT any more (it was the
    // Volta table's), so the split can never pair with a wider window from a default; the user's own setting still
    // gets the clamp below.
    {
        for (const auto& cc : std::vector<std::pair<int, int>>{{8, 6}, {12, 0}})
            for (const uint64_t vram : {0ull, 8ull << 30, 32ull << 30}) {
                const auto t = nv_default_env(cc.first, cc.second, false, vram);
                CHECK(find(t, "STRATA_GDN_SPLIT") == nullptr);
            }
        // the user's own STRATA_GDN_SPLIT=1 is kept and the window is clamped instead
        const auto u = gdn_split_window_fix(true, false, 12, 8);
        CHECK(!u.drop_default_split && u.lookup_max_t == 8);
        // a window that fits, or no split: nothing changes
        const auto f1 = gdn_split_window_fix(true, true, 8, 8), f2 = gdn_split_window_fix(false, false, 12, 8), f3 = gdn_split_window_fix(true, true, 0, 8);
        CHECK(!f1.drop_default_split && f1.lookup_max_t == 8 && !f2.drop_default_split && f2.lookup_max_t == 12 && !f3.drop_default_split && f3.lookup_max_t == 0);
        // the 16-row build has no default lookup window and keeps the split
        {
            LookupDefaultIn ld;
            ld.narrow_window = false, ld.serve = true, ld.suffix_draft = true, ld.spec_at_least_2 = true;
            CHECK(default_lookup_max_t(ld) == 0);
            CHECK(!gdn_split_window_fix(true, true, 0, 16).drop_default_split);
        }
    }
    CHECK(strata::cc_of(8, 6) == 86);
    CHECK(strata::cc_of(12, 0) == 120);
    // every rank outside the two this tree builds answers with an empty table
    {
        CHECK(nv_default_env(12, 1, false).empty());   // GB10
        CHECK(nv_default_env(10, 0, false).empty());   // BW_DC
        CHECK(nv_default_env(9, 0, false).empty());    // Hopper
        CHECK(nv_default_env(8, 9, false).empty());    // Ada
        CHECK(nv_default_env(8, 0, false).empty());    // Ampere DC
        CHECK(nv_default_env(7, 5, false).empty());    // Turing
        CHECK(nv_default_env(7, 0, false).empty());    // Volta
        CHECK(nv_default_env(6, 0, false).empty());    // Pascal GP100
        CHECK(nv_default_env(6, 1, false).empty());    // Pascal GP102
    }
    {
        const auto a = nv_default_env(8, 6, false), b = nv_default_env(8, 6, true);
        CHECK(!a.empty() && !b.empty() && a.size() > b.size());
        CHECK(!find(a, "STRATA_PF_FUSED"));
        CHECK(find(a, "STRATA_RTX30_Q4") && !find(b, "STRATA_RTX30_Q4"));
        CHECK(!find(a, "STRATA_ADAPT_NOWAIT"));
        CHECK(find(a, "STRATA_ADAPT_LAG") && *find(a, "STRATA_ADAPT_LAG") == "2");
        CHECK(find(a, "STRATA_GR_UP75") && *find(a, "STRATA_GR_UP75") == "1");
#ifdef STRATA_Q4_OPT
        CHECK(find(a, "STRATA_QFUSE") && *find(a, "STRATA_QFUSE") == "1");
#else
        CHECK(!find(a, "STRATA_QFUSE"));
#endif
        const auto a12 = nv_default_env(8, 6, false, 12ull << 30);
        const auto a16 = nv_default_env(8, 6, false, 16ull << 30);
        const auto a24 = nv_default_env(8, 6, false, 24ull << 30);
        CHECK(find(a12, "STRATA_ADAPT_FETCH") && *find(a12, "STRATA_ADAPT_FETCH") == "2");
        CHECK(!find(nv_default_env(8, 6, true, 12ull << 30), "STRATA_ADAPT_FETCH"));
        CHECK(!find(a16, "STRATA_VERIFY_DEVICE_HITS") && !find(a16, "STRATA_ADAPT_FETCH"));
        CHECK(find(a24, "STRATA_VERIFY_DEVICE_HITS") && *find(a24, "STRATA_VERIFY_DEVICE_HITS") == "1");
        CHECK(find(a24, "STRATA_VHEAD_BITPLANE") && *find(a24, "STRATA_VHEAD_BITPLANE") == "1");
    }
    // round 0212: STRATA_MMQ_KQ=1 is a default for compute capability 8.0+ (owner yes 11-03), with its own off switches
    unset("STRATA_NV_KQ_DEFAULT");
    CHECK(kNvKqDefaultOn);
    for (int major : {8, 9, 10, 12}) CHECK(nv_kq_default_env(major, 0, false).size() == 1);   // on without any switch
    put("STRATA_NV_KQ_DEFAULT", "1");
    for (int major : {8, 9, 10, 12}) {
        const auto k = nv_kq_default_env(major, 0, false);
        CHECK(k.size() == 1 && find(k, "STRATA_MMQ_KQ") && *find(k, "STRATA_MMQ_KQ") == "1");
    }
    CHECK(nv_kq_default_env(7, 5, false).empty());     // Turing / Volta / Pascal keep the FP16 prompt path
    CHECK(nv_kq_default_env(6, 0, false).empty());
    CHECK(nv_kq_default_env(12, 0, true).empty());     // STRATA_DEFAULTS=026
    put("STRATA_NV_KQ_DEFAULT", "0");
    CHECK(nv_kq_default_env(12, 0, false).empty());    // its own off switch
    unset("STRATA_NV_KQ_DEFAULT");
    // the start-up line of that default: the earlier line byte for byte where Strata's own kernels do not read the K-quant experts, one that says what happens where they do
    CHECK(nv_kq_default_line(false) ==
          "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on llama.cpp's MMQ kernels (STRATA_MMQ_KQ=0 or STRATA_NV_KQ_DEFAULT=0 turns it off)");
    CHECK(nv_kq_default_line(true) ==
          "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own kernels where they cover the layer (Q4_K and Q5_K gate/up with a Q5_1 or Q8_0 down) "
          "and on llama.cpp's MMQ kernels for the rest (STRATA_PF_FUSED_KQ=0 gives all of them back to MMQ)");
    CHECK(nv_kq_default_line(true, true) == nv_kq_default_line(true) && nv_kq_default_line(false, true) == nv_kq_default_line(false));
    // a build without MMQ names no MMQ kernel it does not have
    CHECK(nv_kq_default_line(true, false) ==
          "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own kernels (Q4_K and Q5_K gate/up with a Q5_1 or Q8_0 down); "
          "the 'prompt kernels' line below gives the counts");
    CHECK(nv_kq_default_line(false, false) ==
          "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own int8 kernels (this engine has no MMQ kernels)");
    {   // the line is printed only for a loaded set that has K-quant experts (ggml types: IQ2_XS 17, IQ3_S 21, IQ4_NL 20, IQ2_S 22, Q8_0 8, Q5_1 7, Q4_K 12, Q5_K 13, Q6_K 14)
        CHECK(nv_kq_expert_type(12) && nv_kq_expert_type(13) && nv_kq_expert_type(14) && nv_kq_expert_type(7));
        CHECK(!nv_kq_expert_type(8) && !nv_kq_expert_type(17) && !nv_kq_expert_type(21) && !nv_kq_expert_type(20) && !nv_kq_expert_type(22) && !nv_kq_expert_type(-1) && !nv_kq_expert_type(0));
        CHECK(!nv_kq_line_wanted({}));                                                                   // nothing loaded
        CHECK(!nv_kq_line_wanted({{21, 20}, {21, 20}, {22, 20}, {17, 20}}));                              // IQ3_S / IQ2_S / IQ2_XS with IQ4_NL down: no line
        CHECK(!nv_kq_line_wanted({{21, 8}, {17, 8}}));                                                   // Q8_0 down only: the switch decides nothing there
        CHECK(nv_kq_line_wanted({{12, 7}}));                                                             // UD-Q4_K_XL: Q4_K gate/up, Q5_1 down
        CHECK(nv_kq_line_wanted({{21, 20}, {13, 8}, {21, 20}}));                                         // one Q5_K layer among i-quant ones is enough
        CHECK(nv_kq_line_wanted({{12, 14}}));                                                            // Q6_K down
        CHECK(nv_kq_line_wanted({{21, 7}}));                                                             // only a Q5_1 down (i-quant gate/up): the switch decides that product, so the line stands
        CHECK(nv_kq_line_wanted({{21, 20}, {21, 7}}));
        // apply_nv_kq_default is not called here: its two-argument path reads strata::qwen_defaults_026(), which caches STRATA_DEFAULTS at its first call,
        // and the one-argument check at the end of main needs that first call to see STRATA_DEFAULTS=026.
    }
    {   // which cards: fused_tile::kq_takes with the engine's switches (raw compute capability, SM count)
        unset("STRATA_PF_FUSED"); unset("STRATA_PF_FUSED_KQ"); unset("STRATA_PF_FUSED_SM40"); unset("STRATA_PF_FUSED_SM86"); 
        CHECK(nv_kq_fused_here(8, 6, 84) && nv_kq_fused_here(8, 6, 80) && nv_kq_fused_here(12, 0, 110) && nv_kq_fused_here(12, 0, 80));   // RTX A6000, RTX PRO 5000 class
        CHECK(nv_kq_fused_here(8, 0, 108) && nv_kq_fused_here(8, 9, 128));                                                                  // the sm_86 class
        CHECK(nv_kq_fused_here(8, 6, 48) && nv_kq_fused_here(12, 0, 48));                                                                   // 40-79 SMs: the staged launches
        CHECK(!nv_kq_fused_here(8, 6, 39) && !nv_kq_fused_here(12, 1, 48) && !nv_kq_fused_here(7, 5, 68) && !nv_kq_fused_here(8, 7, 16) && !nv_kq_fused_here(9, 0, 132));   // under 40 SMs, GB10, Turing, Orin, Hopper
        put("STRATA_PF_FUSED_SM40", "0");
        CHECK(!nv_kq_fused_here(8, 6, 48) && nv_kq_fused_here(8, 6, 84));
        unset("STRATA_PF_FUSED_SM40");
        put("STRATA_PF_FUSED_KQ", "0");
        CHECK(!nv_kq_fused_here(8, 6, 84) && !nv_kq_fused_here(12, 0, 110));                                                                // the way back
        put("STRATA_PF_FUSED_KQ", "1");
        CHECK(nv_kq_fused_here(8, 6, 84) && nv_kq_fused_here(12, 1, 48) && nv_kq_fused_here(7, 5, 68));                                      // the opt-in: every card
        put("STRATA_PF_FUSED", "0");
        CHECK(!nv_kq_fused_here(8, 6, 84) && !nv_kq_fused_here(12, 1, 48));                                                                 // STRATA_PF_FUSED=0: every fused kernel off
        unset("STRATA_PF_FUSED"); unset("STRATA_PF_FUSED_KQ");
        put("STRATA_PF_FUSED_SM86", "0");
        CHECK(!nv_kq_fused_here(8, 6, 84) && nv_kq_fused_here(12, 0, 110));                                                                 // the sm_86 class diagnostic switch
        unset("STRATA_PF_FUSED_SM86");
    }
    // the other tables are unchanged by it
    CHECK(nv_default_env(12, 0, false).size() == kSm120Base);   // sm_120 default stack (#6431: L2_PF opt-in)
    // round 0212: the NVIDIA prompt-chunk ceiling of a bare `--prefill auto` (nv_chunk.hpp)
    CHECK(nv_chunk_ceiling(nullptr, false) == 32768);
    CHECK(nv_chunk_ceiling("1", false) == 32768);
    CHECK(nv_chunk_ceiling("16", false) == 16384);
    CHECK(nv_chunk_ceiling("0", false) == 0);          // STRATA_NV_CHUNK=0 keeps 8192
    CHECK(nv_chunk_ceiling(nullptr, true) == 0);       // STRATA_DEFAULTS=026 keeps 8192
    CHECK(nv_chunk_ceiling("16", true) == 0);
    CHECK(nv_chunk_card_ok(7, 0));                                                    // Volta (V100): measured, takes the raise
    CHECK(!nv_chunk_card_ok(7, 5));                                                   // Turing: not measured, keeps 8192
    CHECK(!nv_chunk_card_ok(6, 0) && !nv_chunk_card_ok(6, 1) && !nv_chunk_card_ok(6, 2));   // Pascal: not measured, keeps 8192
    CHECK(!nv_chunk_card_ok(5, 2) && !nv_chunk_card_ok(0, 0));
    CHECK(nv_chunk_card_ok(8, 0) && nv_chunk_card_ok(8, 6) && nv_chunk_card_ok(9, 0) && nv_chunk_card_ok(12, 0));
    CHECK(nv_chunk_step_down(32768) == 16384 && nv_chunk_step_down(16384) == 8192 && nv_chunk_step_down(8192) == 8192);
    // #5199: <= 16.5 GiB cards keep bare --prefill auto at 8192 unless STRATA_NV_CHUNK is set explicitly; > 16.5 GiB keeps 32768
    CHECK(nv_chunk_ceiling_for_vram(nullptr, false, 8ull << 30) == 0);
    CHECK(nv_chunk_ceiling_for_vram(nullptr, false, 12ull << 30) == 0);
    CHECK(nv_chunk_ceiling_for_vram(nullptr, false, 16ull << 30) == 0);
    CHECK(nv_chunk_ceiling_for_vram("16", false, 16ull << 30) == 16384);
    CHECK(nv_chunk_ceiling_for_vram("1", false, 16ull << 30) == 32768);
    CHECK(nv_chunk_ceiling_for_vram(nullptr, false, 24ull << 30) == 32768);
    CHECK(nv_chunk_ceiling_for_vram(nullptr, false, 0) == 32768);
    CHECK(nv_chunk_ceiling_for_vram(nullptr, true, 24ull << 30) == 0);
    // the VRAM the rule reads: the smallest card, or the main card alone with --peer-device (no split, no helper cache).
    // Card pairs on both sides of the 16.5 GiB line, in both orders, and the line itself.
    {
        const uint64_t g = 1ull << 30, m = 1ull << 20;
        const uint64_t line = 16 * g + 512 * m;   // <= this keeps 8192 (#5199)
        struct Pair { uint64_t main, peer; int64_t peer_top, split_top; };
        const Pair pairs[] = {
            {24 * g, 16 * g, 32768, 0},       // large main, small peer: the main card decides
            {32 * g, 12 * g, 32768, 0},
            {48 * g, 8 * g, 32768, 0},
            {80 * g, 24 * g, 32768, 32768},   // both large: unchanged
            {16 * g, 24 * g, 0, 0},           // small main, large peer: still 8192
            {12 * g, 32 * g, 0, 0},
            {12 * g, 8 * g, 0, 0},            // both small: unchanged
            {line, 24 * g, 0, 0},             // main exactly on the line: 8192
            {line + m, 8 * g, 32768, 0},      // just above it: the raise
        };
        for (const Pair& p : pairs) {
            const uint64_t v[2] = {p.main, p.peer};
            const uint64_t lo = p.main < p.peer ? p.main : p.peer;
            CHECK(nv_chunk_vram_basis(v, 2, 0, true) == p.main);    // --peer-device: the main card
            CHECK(nv_chunk_vram_basis(v, 2, 0, false) == lo);       // layer split / helper caches: the smallest, as before
            CHECK(nv_chunk_vram_basis(v, 2, 1, true) == p.peer);    // STRATA_PRIMARY_DEVICE=1: device 1 is the main card
            CHECK(nv_chunk_ceiling_for_vram(nullptr, false, nv_chunk_vram_basis(v, 2, 0, true)) == p.peer_top);
            CHECK(nv_chunk_ceiling_for_vram(nullptr, false, nv_chunk_vram_basis(v, 2, 0, false)) == p.split_top);
            CHECK(nv_chunk_ceiling_for_vram("16", false, nv_chunk_vram_basis(v, 2, 0, false)) == 16384);   // an explicit STRATA_NV_CHUNK wins
        }
        const uint64_t three[3] = {24 * g, 12 * g, 16 * g};          // three cards (helper caches): the smallest
        CHECK(nv_chunk_vram_basis(three, 3, 0, false) == 12 * g);
        CHECK(nv_chunk_vram_basis(three, 3, 0, true) == 24 * g);
        const uint64_t one[1] = {16 * g};
        CHECK(nv_chunk_vram_basis(one, 1, 0, false) == 16 * g && nv_chunk_vram_basis(one, 1, 0, true) == 16 * g);
        const uint64_t unk[2] = {0, 16 * g};
        CHECK(nv_chunk_vram_basis(unk, 2, 0, true) == 16 * g);     // main card unknown: the old rule
        CHECK(nv_chunk_vram_basis(unk, 2, 5, true) == 16 * g);     // primary index out of range: the old rule
        CHECK(nv_chunk_vram_basis(unk, 0, 0, true) == 0);
    }
    // the one-argument form reads STRATA_DEFAULTS
    put("STRATA_DEFAULTS", "026");
    CHECK(nv_default_env(12, 0).empty());
    unset("STRATA_DEFAULTS");
    // sm_120: STRATA_DF_PLE=1 is gated cleanly on CUDA 13.0+ (cudart_version >= 13000)
    {
        const size_t kSm120PleBase = kSm120Base + 9;  // +9 BW_BIG MXFP8/PDL entries on > 16 GiB (32 GiB)
        unset("STRATA_DF_PLE");
        const auto t0 = nv_default_env(12, 0, false, 32ull << 30, 0);
        CHECK(t0.size() == kSm120PleBase + 2 && !find(t0, "STRATA_DF_PLE") && find(t0, "STRATA_VHEAD_BITPLANE"));
        const auto t128 = nv_default_env(12, 0, false, 32ull << 30, 12080);
        CHECK(t128.size() == kSm120PleBase + 2 && !find(t128, "STRATA_DF_PLE") && find(t128, "STRATA_VHEAD_BITPLANE"));
        const auto t130 = nv_default_env(12, 0, false, 32ull << 30, 13000);
        CHECK(t130.size() == kSm120PleBase + 3 && find(t130, "STRATA_DF_PLE") && *find(t130, "STRATA_DF_PLE") == "1");
        put("STRATA_SM120_PERF", "0");
        CHECK(nv_default_env(12, 0, false, 32ull << 30, 13000).empty());
        unset("STRATA_SM120_PERF");
        CHECK(nv_default_env(12, 0, true, 32ull << 30, 13000).empty());
    }
    if (fails == 0) std::printf("nv_defaults_test: ok\n");
    return fails == 0 ? 0 : 1;
}
