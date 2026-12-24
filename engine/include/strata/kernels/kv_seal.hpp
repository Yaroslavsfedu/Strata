// include/strata/kernels/kv_seal.hpp - SealKV-style low-bit KV storage for the QSA layers (`--kv` family).
//
// The donor engines' SealKV compresses a full-attention KV cache to ~2.4-4 bits per value: subtract each block's
// mean, quantize the residuals to a few bits with one scale per block, and decode in registers inside the
// attention kernel.  This is that idea restated for our cache's shape - one cell per token, one row per KV head,
// rows of `head_dim` values already WHT-rotated the way the Q4_0 path (kv_q4.hpp) rotates them - with our own
// geometry and our own arithmetic:
//
//   per row:  fp16 mean (2 B), then one block per SEAL_SUB=32 values:
//             fp16 scale (2 B) + the 32 residuals' codes - 2 bits each (8 B) or 3 bits each (12 B).
//   seal2:    4 levels {-1.5,-0.5,+0.5,+1.5} x scale, code = clamp(round(r/scale) + 1.5)   -> 2.5625 bits/value
//   seal3:    8 levels {-3.5 .. +3.5} x scale, code = clamp(round(r/scale) + 3.5)           -> 3.5625 bits/value
//
// The mean comes off before the codes (a row's DC component is not worth 32 of its 96 bits), the scale is the
// block's max |residual| over the level count, and every stored number is fp16 so the decode reproduces the
// encode's rounding exactly.  The rotation is the caller's (fwht256_cuda, the Q4_0 path's): rotating spreads a
// head's outlier channels over all dimensions, which is what makes 2-3 bits usable - the same reason Q4_0 works.
//
// STRATA_SEALKV selects the variant: 1 = seal2 (2-bit codes), 2 = seal3 (3-bit codes), unset or anything else =
// off, and with it off the engine's KV formats are exactly what they were.  Nothing here changes an arithmetic
// result: what a row decodes to is this file's business, and the attention path that consumes it is a separate,
// opt-in step (seal_load8 below is the register-level decode that step calls).
#pragma once

#include "strata/kernels/f16_bits.hpp"   // STRATA_HD, f16_from_f32 / f32_from_f16
#include "strata/kernels/qsa.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

inline constexpr int SEAL_SUB = 32;   ///< values per scale block

/// Bytes of one block's codes: 32 values at 2 or 3 bits.  Host and device: the pack kernel counts with it.
STRATA_HD inline size_t seal_code_bytes(int bits) { return bits == 2 ? 8 : 12; }

#pragma pack(push, 1)
struct block_seal2 {
    uint16_t d;              ///< scale (fp16 bits)
    uint8_t qs[8];           ///< 32 2-bit codes: value 4j+k in bits 2k..2k+1 of qs[j]
};
struct block_seal3 {
    uint16_t d;              ///< scale (fp16 bits)
    uint8_t qs[12];          ///< 32 3-bit codes, little-endian bit order: value i at bits 3i..3i+2
};
#pragma pack(pop)
static_assert(sizeof(block_seal2) == 10, "block_seal2 must be 10 bytes");
static_assert(sizeof(block_seal3) == 14, "block_seal3 must be 14 bytes");

/// Bytes of one head's row: the fp16 mean, then one block per 32 values.
inline uint64_t kv_seal_bytes_per_head(int head_dim, int bits) {
    return 2 + (uint64_t) (head_dim / SEAL_SUB) * (2 + seal_code_bytes(bits));
}

/// Bytes of one cell (one token, one layer): K and V of every KV head.
inline uint64_t kv_seal_bytes_per_cell(const QsaShapes& s, int bits) {
    return (uint64_t) s.n_head_kv * kv_seal_bytes_per_head((int) s.head_dim, bits) * 2;
}

/// The level count the codes are centered on (seal2: 1.5, seal3: 3.5).
STRATA_HD inline float seal_levels(int bits) { return bits == 2 ? 1.5f : 3.5f; }

/// The code of residual `r` under scale `d` (a d of 0 - an all-equal block - codes 0 and decodes to 0).
STRATA_HD inline int seal_code_of(float r, float d, int bits) {
    if (d == 0.0f) return 0;
    const float c = seal_levels(bits);
    const float x = r / d + c;
    if (x <= 0.0f) return 0;
    const int top = (1 << bits) - 1;
    const int q = (int) (x + 0.5f);   // x >= 0: truncate-after-half is round-half-up, deterministic
    return q > top ? top : q;
}

/// The residual a code decodes to under scale `d`.
STRATA_HD inline float seal_value_of(int code, float d, int bits) { return ((float) code - seal_levels(bits)) * d; }

/// STRATA_SEALKV: 1 = seal2, 2 = seal3, 0 = off.  Read per call (cold path; a test moves it between checks).
int seal_kv_variant();

/// Host reference pipeline for one row of `head_dim` floats (a multiple of 32): orthonormal WHT (the same
/// 1/sqrt(n)-scaled butterfly the device's fwht256_cuda applies, in the same order), then the layout above.
/// Deterministic: same input, same bytes.
void seal_pack_row(const float* src, uint8_t* dst, int head_dim, int bits);

/// The reference decode: one seal row back to `head_dim` floats in their ORIGINAL space - the decode's output is
/// run through the same orthonormal WHT once more, which is its own inverse, so what comes out is comparable
/// with what went in.
void seal_unpack_row(const uint8_t* src, float* dst, int head_dim, int bits);

/// Device-side pack: `n_rows` rows of already-rotated `head_dim` floats (src_stride floats apart) into the seal
/// layout (dst_stride bytes apart), `bits` as above.  One thread per row; the quantization stage is the host
/// reference's, arithmetic for arithmetic, so a packed row is the same bytes from either side (the rotation that
/// precedes it is the Q4_0 path's fwht256_cuda, which this module does not repeat).
void kv_seal_pack_rows(const float* src, int src_stride, uint8_t* dst, size_t dst_stride, int n_rows, int head_dim,
                       int bits, void* stream);

#ifdef __CUDACC__
/// The register-level decode an attention kernel's row loop calls: the 8 values at d0 (a multiple of 8) of one
/// seal row, into out[8].  No shared memory, no per-row state - the caller keeps the row pointer.
__device__ void seal_load8(const uint8_t* row, int d0, int bits, float* out);
#endif

}  // namespace strata::kernels