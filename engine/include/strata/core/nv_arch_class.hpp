// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// include/strata/core/nv_arch_class.hpp - NVIDIA architecture classifier for the rank this tree builds.
//
// Strict per-architecture separation for NVIDIA CUDA auto-tuning tables:
//   AMPERE (RTX 30 / A4000-A6000, sm_86).  Every other rank answers Unknown and takes no table.
#pragma once

#include "strata/core/emulate.hpp"
#include <cstdint>

namespace strata::core {

enum class NvArchClass : uint8_t {
    Unknown = 0,
    Ampere,
};

inline NvArchClass classify_nv_arch(int major, int minor, int sm_count = 0) {
    (void) sm_count;
    const int cc = strata::cc_of(major, minor);
    const int mj = cc / 10;
    const int mn = cc % 10;
    if (mj == 8 && mn == 6) return NvArchClass::Ampere;
    return NvArchClass::Unknown;
}

inline const char* nv_arch_class_name(NvArchClass c) {
    switch (c) {
        case NvArchClass::Ampere:  return "sm_86 AMPERE";
        default:                   return "unknown";
    }
}

}  // namespace strata::core