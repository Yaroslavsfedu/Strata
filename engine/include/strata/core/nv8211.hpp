// strata/core/nv8211.hpp - which NVIDIA cards take the speed parts of the community NVIDIA work (PR #8211, merged for 0.1.76)
// (REVIEW-NV 2026-12-07, findings B2 and M4, and the RTX PRO 6000 gate of the same day).
//
// Rule: with every switch unset, EVERY card gets the released 0.1.75.1 behaviour: the #8211 parts behind this header are opt-in.  The gate
// on an RTX PRO 6000 (UD-Q4, --kv int8) measured them at +13 % decode, but the owner branch's greedy ids left the released ones at token
// 302 of 400, so until a gate shows them bit-exact against 0.1.75.1 (or the owner takes them non-exact) they are not a default.
// The parts that round differently in any case (the Ozaki 3xFP16 QSA scorer STRATA_SELECT_F16=3, the q4 HC-Q8 down / cluster up read
// STRATA_HC_Q8_Q4, prompt attention v3 STRATA_QSA_PA_V3) have their own switches and do not ask this header.
//
// Turning them on (each "1"; a "0" keeps that architecture on the released path even with STRATA_NV8211=1):
//   STRATA_NV8211=1       every NVIDIA card, whatever its architecture or SKU ("0": none, whatever else is set)
//   STRATA_SM89_PERF=1    8.9 (RTX 40 / Ada)
//   STRATA_SM86_PERF=1    8.6 (RTX 30 / RTX A-series)
// Other architectures (7.5, 8.0, 9.0 ...) only with STRATA_NV8211=1.  The SM*_PERF switches also govern the released per-architecture bundles
// of nv_defaults (unset or "1": on, as in 0.1.75.1; "0": off), so "1" changes nothing there.  STRATA_NV8211=0 or nothing set is the released path.
// A HIP, SYCL or Metal build never takes them.
#pragma once

#include "strata/core/emulate.hpp"
#include "strata/core/per_device_flag.hpp"

#include <cstdlib>
#include <cstring>

namespace strata {

inline bool nv8211_icontains(const char* hay, const char* needle) {
    if (hay == nullptr || needle == nullptr || needle[0] == '\0') return false;
    const size_t n = std::strlen(needle);
    for (const char* p = hay; *p; ++p) {
        size_t i = 0;
        for (; i < n && p[i]; ++i) {
            char a = p[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a = (char) (a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (char) (b - 'A' + 'a');
            if (a != b) break;
        }
        if (i == n) return true;
    }
    return false;
}

inline int nv8211_env_tri(const char* v) {   // -1 unset / empty, 0 off, 1 on
    if (v == nullptr || v[0] == '\0') return -1;
    return v[0] == '0' ? 0 : 1;
}

/// The pure rule (tests call it): does a card of compute capability `cc` (10 * major + minor as cc_of resolves it) take the #8211
/// defaults?  The env texts are the variables of the header comment (nullptr = unset).  `hip`: a HIP build.
inline bool nv8211_rule(bool hip, int cc, const char* all_env, const char* arch_env) {
    (void) cc;
    if (hip) return false;
    const int all = nv8211_env_tri(all_env);
    const int arch = nv8211_env_tri(arch_env);
    if (all == 0 || arch == 0) return false;
    if (all == 1) return true;
    return arch == 1;   // unset: the released path (opt-in, see the header comment)
}

/// The architecture's switch, read (nullptr: unset, or the architecture has none of its own; STRATA_NV8211 still applies).
/// Each name is a literal getenv so tools/settings_register.py sees it.
inline const char* nv8211_arch_env(int cc) {
    switch (cc) {
        case 89: return std::getenv("STRATA_SM89_PERF");
        case 86: return std::getenv("STRATA_SM86_PERF");
        default: return nullptr;
    }
}

/// The same rule given the card's properties; reads the environment.
inline bool nv8211_card(bool hip, int major, int minor, const char* name, int sms, double total_bytes, bool integrated) {
    (void) name; (void) sms; (void) total_bytes; (void) integrated;
    const int cc = cc_of(major, minor);
    return nv8211_rule(hip, cc, std::getenv("STRATA_NV8211"), nv8211_arch_env(cc));
}

#if defined(STRATA_NV8211_DEVICE_QUERY) || defined(__CUDACC__) || defined(__HIPCC__) || defined(CUDART_VERSION)
/// Device `dev` takes the #8211 defaults (asked once per device; a HIP build never).  Needs the CUDA runtime header before this one.
inline bool nv8211_device(int dev) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL) || defined(STRATA_GPU_METAL)
    (void) dev;
    return false;
#else
    static core::PerDeviceFlag<> flag;
    return flag.get(dev, [](int d) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, d) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        return nv8211_card(false, p.major, p.minor, p.name, p.multiProcessorCount, (double) p.totalGlobalMem, p.integrated != 0);
    });
#endif
}
/// The current device takes the #8211 defaults.
inline bool nv8211_current() {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_USE_SYCL) || defined(STRATA_GPU_METAL)
    return false;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return nv8211_device(dev);
#endif
}
#endif

}  // namespace strata
