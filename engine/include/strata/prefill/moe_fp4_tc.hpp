// include/strata/prefill/moe_fp4_tc.hpp - the sm_120a mxf4nvf4 prompt-expert questions, answered on an sm_86-only engine.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// The Blackwell (sm_120a / sm_121a) NVFP4 Tensor Core kernels behind these names went with the Blackwell removal:
// this tree builds for compute capability 8.6 only, where every answer here was already "no" - built() false (no
// 120a kernels in the binary), available() needs a 12.x card, wanted() needs available().  The prompt path keeps
// asking through the same names (prefill.cpp, moe_fused_iq.cu, generate.cpp); the kernels are gone, the questions
// are answered here.  The W4A8 int8 route - the default, byte-identical with STRATA_PREFILL_NVFP4 unset - is
// untouched, and it is the route every sm_86 card took before.
#pragma once

#include <cstdint>
#include <cstdlib>

#include "strata/prefill/moe_fused_iq.hpp"

namespace strata::prefill::fp4_tc {

/// False: this binary compiles no sm_120a / sm_121a mxf4nvf4 kernels.
inline bool built() { return false; }

/// False: no card this engine builds for runs mxf4nvf4.
inline bool available() { return false; }

/// False: wanted() needed available().  STRATA_PREFILL_NVFP4=w4a4 degrades to the W4A8 route (nvfp4_prefill_mode.hpp),
/// as it did on every sm_86 card before the removal.
inline bool wanted() { return false; }

/// Kept for the callers' shape (generate.cpp records whether the model carries the companion input scales);
/// there is no W4A4 route left to record for.
inline void set_model_has_input_scale(bool) {}

/// False, as wanted().
inline bool model_has_input_scale() { return false; }

/// Unreachable: every caller sits behind wanted() / available(), both false here.
[[noreturn]] inline void quantize_act(const float*, int64_t, int64_t, void*, void*) { std::abort(); }

/// Unreachable: every caller sits behind wanted() / available(), both false here.
[[noreturn]] inline void experts(const strata::prefill::fused::Batch&, const strata::prefill::fused::NativeGeom&, int, int64_t,
                                 const void*, const void*, const int32_t*, void*, float*, void*) { std::abort(); }

}  // namespace strata::prefill::fp4_tc