// src/q4lite/q4_gdn_wmma.cu - the chunked GDN prompt scan on the HIP matrix cores (gfx11 WMMA and gfx12 WMMA), for the Qwen4 pairing.  The kernels are src/prefill/kernels.cu's gfx11 chunked-GDN kernels
// (q4_gdn_wmma_g11.inc) and src/prefill/gdn_wmma12.inc (q4_gdn_wmma_g12.inc), copied with the key-head pairing vh / VPK; FP16 operands, FP32 accumulation and state, the output norm and the z gate fused,
// the result written as FP16 (y16) and widened to the FP32 y that the output projection reads.  HIP only: the CUDA build gets the stub.
#include "q4_gdn_tc.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

namespace strata::q4lite {
bool gdn_wmma_scan(float*, const float*, const float*, const float*, const float*, const float*, float, void*, int64_t, float*, cudaStream_t) { return false; }
bool gdn_wmma_scan_y16_r9700(float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float, void*, void*, int64_t, bool, const uint16_t*&, cudaStream_t) { return false; }
}  // namespace strata::q4lite
