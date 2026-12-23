// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// include/strata/core/nv_arch_class.hpp - NVIDIA architecture classifier for the two ranks this tree builds.
//
// Strict per-architecture separation for NVIDIA CUDA auto-tuning tables:
//   BW_BIG (RTX PRO 6000 / 5090, sm_120 >= 160 SMs) != BW_SMALL (RTX 5080 / 5070 Ti / 5070 / 5060 Ti / PRO 5000, sm_120 < 160 SMs)
//   != AMPERE (RTX 30 / A4000-A6000, sm_86).  Every other rank answers Unknown and takes no table.
#pragma once

#include "strata/core/emulate.hpp"
#include <cstdint>

namespace strata::core {

enum class NvArchClass : uint8_t {
    Unknown = 0,
    BwBig,
    BwSmall,
    Ampere,
};

constexpr int kBwBigMinSmCount = 160;  // RTX 5090 (170 SMs), RTX PRO 6000 (188 SMs) vs PRO 5000 (110), 5080 (84), 5070 Ti (70)

inline NvArchClass classify_nv_arch(int major, int minor, int sm_count = 0) {
    const int cc = strata::cc_of(major, minor);
    const int mj = cc / 10;
    const int mn = cc % 10;
    if (mj == 12 && mn == 0) {
        if (sm_count > 0 && sm_count < kBwBigMinSmCount) return NvArchClass::BwSmall;
        return NvArchClass::BwBig;
    }
    if (mj == 8 && mn == 6) return NvArchClass::Ampere;
    return NvArchClass::Unknown;
}

inline const char* nv_arch_class_name(NvArchClass c) {
    switch (c) {
        case NvArchClass::BwBig:   return "sm_120 BW_BIG (Blackwell)";
        case NvArchClass::BwSmall: return "sm_120 BW_SMALL (Blackwell)";
        case NvArchClass::Ampere:  return "sm_86 AMPERE";
        default:                   return "unknown";
    }
}

}  // namespace strata::core