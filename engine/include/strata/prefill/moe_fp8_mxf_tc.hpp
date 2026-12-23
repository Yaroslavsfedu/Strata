// include/strata/prefill/moe_fp8_mxf_tc.hpp - the sm_120a mxf8f6f4 prompt-expert questions, answered on an sm_86-only engine.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// The Blackwell (sm_120a / sm_121a) MXFP8 Tensor Core kernels behind these names went with the Blackwell removal:
// this tree builds for compute capability 8.6 only, where every answer here was already "no" - built() false (no
// 120a kernels in the binary), available() needs a 12.x card, wanted() needs available() and a covered format pair.
// The prompt path keeps asking through the same names (prefill.cpp); the kernels are gone, the questions are
// answered here.  The int8 fused route the sm_86 cards take is untouched.
#pragma once

#include <cstdint>
#include <cstdlib>

#include "strata/prefill/moe_fused_iq.hpp"

namespace strata::prefill::fp8_mxf_tc {

/// False: this binary compiles no sm_120a / sm_121a mxf8f6f4 kernels.
inline bool built() { return false; }

/// False: no card this engine builds for runs mxf8f6f4.
inline bool wanted(int, int) { return false; }

/// Unreachable: every caller sits behind wanted(), false here.
[[noreturn]] inline void quantize_act(const float*, int64_t, int64_t, void*, void*) { std::abort(); }

/// Kept for the callers' shape (STRATA_PF_DM16 requested the FP16 down output of experts()); there is no
/// experts() call left to serve a request for.
inline void want_dm_f16(bool) {}

/// False: no experts() call ever wrote FP16 rows.
inline bool dm_f16_used() { return false; }

/// Unreachable: every caller sits behind wanted(), false here.
[[noreturn]] inline void experts(const strata::prefill::fused::Batch&, const strata::prefill::fused::NativeGeom&, int, int64_t,
                                 const void*, const void*, const int32_t*, void*, float*, void*) { std::abort(); }

}  // namespace strata::prefill::fp8_mxf_tc