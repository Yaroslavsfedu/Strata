// strata/core/emulate.hpp - STRATA_EMULATE_CC: another GPU generation's code paths, run on this card (tests only).
//
// A build whose device code is PTX for an older architecture (CMAKE_CUDA_ARCHITECTURES=86-virtual) runs on a newer
// card through the driver's JIT, and every kernel then sees __CUDA_ARCH__ = 860.  What the host decides from the
// device must agree with that, or it picks paths and shared-memory sizes the device code was not built for:
// STRATA_EMULATE_CC=86|120 makes each such query (compute capability, shared memory per block) answer as that
// card would.  Speed under it says nothing about the real card; results do - the kernels are the real card's.
#pragma once

#include <cstdlib>

namespace strata {

/// the emulated compute capability as 10 * major + minor, or 0 (off)
inline int parse_emulated_cc(const char* value) {
    const int v = value ? std::atoi(value) : 0;
    return v == 86 || v == 120 ? v : 0;
}
inline int emulated_cc() {
    static const int cc = parse_emulated_cc(std::getenv("STRATA_EMULATE_CC"));
    return cc;
}
/// Effective compute capability (10 * major + minor).  STRATA_EMULATE_CC wins.
inline int cc_of(int real_major, int real_minor) {
    if (const int e = emulated_cc()) return e;
    return 10 * real_major + real_minor;
}
inline int cc_major_of(int real_major) { return emulated_cc() ? emulated_cc() / 10 : real_major; }
inline int cc_minor_of(int real_minor) {
    if (const int e = emulated_cc()) return e % 10;
    return real_minor;
}
/// cudaDevAttrMaxSharedMemoryPerBlockOptin as the emulated card reports it: the emulated 86 and 120 both
/// answer with the device's own number, capped the way the attribute caps it.
inline int smem_optin_of(int real) {
    if (emulated_cc() == 0) return real;
    return real < 101376 ? real : 101376;
}

}  // namespace strata