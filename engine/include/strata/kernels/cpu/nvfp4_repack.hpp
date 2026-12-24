// include/strata/kernels/cpu/nvfp4_repack.hpp - the load-time repacked copy of an NVFP4 expert blob.
//
// The NVFP4 kernels decode each 64-value block's E2M1 nibbles with a pshufb chain on every row visit
// (nvfp4_avx2.cpp's values32, nvfp4_avx512.cpp's codes64 + magnitude shuffle): shuffle-port work that a
// single-token decode pays once per block per token.  This module is the other half of the fix, in the
// spirit of the engines that re-lay quantized weights at load time: once per (layer, expert), when the
// CPU pool first asks for the blob, rewrite every 36-byte block (d[4] + qs[32]) as a 68-byte block -
// the sixty-four decoded signed values in element order, then the block's four scale bytes - so the
// kernel's inner loop is two 32-byte loads and the arithmetic it already ran, unchanged.
//
// The decoded bytes are exactly what the pshufb chains produce, so the repacked kernels are bit-identical
// to the originals (nvfp4_repack_test proves it against both).  Nothing here is required: with no repacked
// copy - the default on a CPU without the kernels below, or STRATA_NVFP4_REPACK=0 - every caller keeps the
// original blob and the original kernels.
#pragma once

#include "strata/kernels/cpu/native_expert.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// Whether a repacked copy of `f`'s blobs could be consumed on this CPU: an NVFP4 projection exists, its
/// rows fit the 64-value-block kernels, and the environment has not turned the repack off
/// (STRATA_NVFP4_REPACK=0) or the NVFP4 kernels themselves off (STRATA_NO_NVFP4_512 / STRATA_NO_NVFP4_256).
bool nvfp4_rep_available(const NativeFmt& f) noexcept;

/// The layout of the repacked copy of a blob in `f`: an NVFP4 role's rows become 68 bytes per 64 values
/// (64 decoded values + the 4 scale bytes), the offsets that follow are recomputed, `nvfp4_rep` is set.
/// Every other field - activations, Hadamard signs, the tail - is `f`'s.
NativeFmt nvfp4_rep_fmt(const NativeFmt& f) noexcept;

/// Rewrites one blob: `src` (f.bytes bytes, in `f`'s layout) into `dst` (nvfp4_rep_fmt(f).bytes bytes).
/// A role that is not NVFP4 is copied row for row.  Returns false only when the geometry does not match
/// the format (an NVFP4 role whose row does not fit the kernels, or a null pointer); the caller then
/// keeps the original blob and the original kernels.
bool nvfp4_repack_blob(const uint8_t* src, const NativeFmt& f, uint8_t* dst) noexcept;

}  // namespace strata::kernels::cpu