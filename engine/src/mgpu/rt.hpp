// src/mgpu/rt.hpp - the one place the mgpu GPU sources get the runtime from: CUDA's headers, or on HIP builds the force-included shim
// (include/strata/hip_compat) plus the few names the shim does not carry yet, defined here and not in the shared shim (P0 touches no engine header).
#pragma once

#include <cuda_runtime.h>


namespace strata::mgpu::rt {

inline const char* err(cudaError_t e) { return cudaGetErrorString(e); }

}  // namespace strata::mgpu::rt
