// STRATA_DP4A(a, b, c): the signed four-lane byte dot product with an int32 accumulator, for device code, plus strata_spin_pause().
//
//   STRATA_DP4A(a, b, c) == c + sum over k = 0..3 of (signed byte k of a) * (signed byte k of b), modulo 2^32.
//
// Both compute capabilities this tree builds for (sm_86, sm_120) have the instruction, so it is __dp4a.  The
// operands are plain values, so a and b may be the same register and c may share a register with either of them.
//
#pragma once

#include <cstdint>

#define STRATA_DP4A(a, b, c) __dp4a((a), (b), (c))

/// The signed byte sum of two ints, STRATA_DP4A(0x01010101, a, STRATA_DP4A(0x01010101, b, 0)): the K-quant dots'
/// activation sums for their minimum terms.  Navi 10 (gfx1010) has no dot instructions, so there each dp4a is a
/// six-instruction SDWA sequence; v_sad_u8 adds four unsigned bytes in one, and a signed byte XOR 0x80 is that byte
/// plus 128.  Integer arithmetic, so the same int as the dp4a form on every input; other cards keep that form.
__device__ __forceinline__ int strata_bytesum2(int a, int b) {
    return STRATA_DP4A(0x01010101, a, STRATA_DP4A(0x01010101, b, 0));
}

// Yield the thread while a flag is polled.
__device__ __forceinline__ void strata_spin_pause() {
    __nanosleep(100);
}
