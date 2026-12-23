// strata/core/sm86_series.hpp - STRATA_SM86_PERF and the card rules this engine still reads.
//
// The fork builds for one card family: the RTX 3000 (Ampere, compute capability 8.6).  What used to live in
// sm120_series.hpp - the 12.0-card switch set, the GB10 (sm_121) constants, the ple_batch CUDA-12.8 exclusion -
// went with the Blackwell removal; what is left here is the one switch of the Ampere table and the pure rules
// that never depended on a 12.0 card.  A rule that was measured only on a 12.0 card and is off everywhere else
// (STRATA_GR_V3, STRATA_GR_UP_WIDE) is gone with its callers, not stubbed here.
#pragma once

#include "strata/core/emulate.hpp"

#include <cstdlib>

namespace strata {

/// STRATA_SM86_PERF (read once): unset or anything but "0" = on.  The Ampere sm_86 table of nv_defaults.cpp reads the same variable.
inline bool sm86_series() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_SM86_PERF");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

/// STRATA_PLE_BATCH (the prompt path's batched PLE post-ops) when the user set nothing: on.  It was ever off on one
/// card only - a CUDA 12.8-built engine on a 12.0 card faults in the prompt path (issues #220, #224) - and this
/// engine is not built for that card any more.
inline bool ple_batch_default(int /*cudart_version*/, bool /*hip*/, int /*major*/, int /*minor*/) { return true; }

/// The decision: STRATA_PLE_BATCH wins in both directions (text that reads as 0 is off, anything else on, as before); unset is ple_batch_default.
inline bool ple_batch_resolve(const char* env, int cudart_version, bool hip, int major, int minor) {
    if (env != nullptr) return std::atoi(env) != 0;
    return ple_batch_default(cudart_version, hip, major, minor);
}

/// The residency-bias bonus the user can ask for on a discrete CUDA card (STRATA_ROUTE_PRIOR=1.5; the app's
/// Expert-settings row "Faster answers on 12 GB NVIDIA cards" writes it).  It was the default on 12 GB cards in
/// 0.2.7 only; owner decision of 2026-10-29: OFF by default (#4402).  It stays an opt-in, so the rule answers 0
/// on every card and the arguments are kept so a caller and the table test still ask the same question.
constexpr float kRoutePriorSmallCard = 1.5f;

/// STRATA_ROUTE_PRIOR when the user set nothing: 0 on every card (residency-biased routing changes which experts run, so it is only on when asked for).
inline float route_prior_default(bool /*hip*/, bool /*integrated*/, double /*total_bytes*/, bool /*v026*/ = false) { return 0.0f; }

/// The lambda the engine uses given the text of STRATA_ROUTE_PRIOR (nullptr = unset): any set value is the user's own and wins on every card
/// (atof; "0" and text that reads as 0 are off; "1.5" is what the Expert-settings row writes), unset is route_prior_default (0).
inline float route_prior_resolve(const char* env, bool hip, bool integrated, double total_bytes, bool v026 = false) {
    return env != nullptr ? (float) std::atof(env) : route_prior_default(hip, integrated, total_bytes, v026);
}

/// The window warm-up before READY (generate.cpp, lane DRAFT-COSTS): one dummy window per width on token id 1, whose misses page that token's experts into the GPU expert
/// cache.  "Speed only" while routing ignores residency; with STRATA_ROUTE_PRIOR on, the first request is routed towards what is resident, so the dummy token's experts bend its
/// answer (#6171).  warm_env is STRATA_WINDOW_WARM (nullptr unset): "0" off, "1" on whatever the prior says; unset: on, except while the prior is on (prior > 0).
inline bool window_warm_on(const char* warm_env, float prior) {
    if (warm_env != nullptr && warm_env[0] == '0') return false;
    if (warm_env != nullptr && warm_env[0] == '1') return true;
    return !(prior > 0.0f);
}

/// STRATA_PROMPT_ATTN_IMMA (the prompt attention on int8 tensor cores, another summation order) when the user set nothing: ON for every CUDA card of
/// compute capability 8.0 or newer (the int8 m16n8k32 MMA), not Turing / Volta / Pascal, not HIP.  `cc` = 10 * major + minor as the engine
/// resolves it (an emulated or forced Turing counts as 75).  Measured on sm_86 (2x RTX A4000): +1.1 .. +1.8% prompt.
inline bool prompt_attn_imma_default(bool hip, int cc, bool v026 = false) { return !v026 && !hip && cc >= 80; }

/// STRATA_MMVQ_IL_89 (#3453: the decode kernel row tables of an Ada card, the cells where an RTX 4070 and an RTX 4080 agreed; bitwise the same
/// output, only the rows-a-warp split differs) when the user set nothing: ON for compute capability 8.9 only (owner decision, 26 October: not yet
/// measured on an Ada card by us), off under STRATA_DEFAULTS=026 and in HIP builds.  `cc` = 10 * major + minor as the engine resolves it.
inline bool mmvq_il_89_default(bool hip, int cc, bool v026 = false) { return !v026 && !hip && cc == 89; }

/// The two sm_80-only defaults of 0.2.7 (#3779: the wide dense dequant and the MMVQ-IL sm_80 tables, both bitwise the old output, measured on a
/// CMP 170HX only) given the text of their variable (nullptr = unset): "1" on and "0" off win, unset is on unless STRATA_DEFAULTS=026.
inline bool sm80_default_on(const char* env, bool v026 = false) {
    if (env != nullptr && env[0] == '1') return true;
    if (env != nullptr && env[0] == '0') return false;
    return !v026;
}

/// The answer for STRATA_MMVQ_IL_89 given the variable's text (nullptr = unset): "1" on and "0" off win over everything, anything else (unset,
/// empty, other text) is the rule above.
inline bool mmvq_il_89_resolve(const char* env, bool hip, int cc, bool v026 = false) {
    if (env != nullptr && env[0] == '1') return true;
    if (env != nullptr && env[0] == '0') return false;
    return mmvq_il_89_default(hip, cc, v026);
}

/// STRATA_PREFILL_LAYER_MAJOR (#3976: the layer-major prompt walk, which reads each layer's streamed experts once per super-chunk instead of once
/// per chunk; another summation order of the routed experts, so KL-checked, not bitwise) when the user set nothing: OFF everywhere (owner's yes 2026-11-02).
/// The parameters stay so that the callers and the resolve rule below keep their shape.
inline bool prefill_layer_major_default(bool /*hip*/, int /*stages*/, bool /*v026*/ = false) { return false; }

/// The answer for STRATA_PREFILL_LAYER_MAJOR given the variable's text (nullptr = unset): any text that starts a number other than 0 is on, "0" (or any
/// text that reads as 0) is off, both win over everything; unset or empty is the rule above.  An explicit "1" is honoured on one GPU too (the
/// opt-in of the first ports); a HIP build still declines at run time.
inline bool prefill_layer_major_resolve(const char* env, bool hip, int stages, bool v026 = false) {
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return prefill_layer_major_default(hip, stages, v026);
}

/// The small-card prompt path (owner's yes 2026-11-02; DF2-MEM, phaseA-tests/blackwell/RESULTS-DF2MEM.md sections 5-10).  On one CUDA card whose expert
/// cache is small, the default prompt path has to read prompts in chunks below 8,192 tokens and streams every expert again for every chunk; reading them
/// with the unfused experts (STRATA_PF_FUSED=0) and, from two chunks on, the layer-major walk (each layer's experts once per super-chunk) is faster.
/// `default_chunk` is the chunk the DEFAULT path got from the cache sizing (0: none, e.g. no borrowing or an explicit --prefill).  One GPU, CUDA, a
/// native (IQ) pack only (what was measured), not under STRATA_DEFAULTS=026.  The user's own variables win both ways: `fused_env_set`
/// (STRATA_PF_FUSED named, either value) leaves the expert path alone and with it the walk (a fused layout declines it anyway); `lm_env_set`
/// (STRATA_PREFILL_LAYER_MAJOR named) leaves the walk alone.
struct SmallCardPromptPath {
    bool fused_off = false;     ///< read the prompt with the unfused experts (STRATA_PF_FUSED=0 as far as the engine is concerned)
    bool layer_major = false;   ///< and take the layer-major walk for a prompt of two chunks or more (STRATA_PREFILL_LAYER_MAJOR=1)
    bool any() const { return fused_off || layer_major; }
};
inline constexpr long long kSmallCardChunkBelow = 8192;
inline SmallCardPromptPath small_card_prompt_path(long long default_chunk, bool hip, int stages, bool native_pack, bool v026, bool fused_env_set,
                                                  bool lm_env_set) {
    SmallCardPromptPath r;
    if (hip || v026 || !native_pack || stages > 1 || default_chunk <= 0 || default_chunk >= kSmallCardChunkBelow) return r;
    if (fused_env_set) return r;
    r.fused_off = true;
    r.layer_major = !lm_env_set;
    return r;
}

}  // namespace strata