// ncx_elastic_hip.hpp - elastic KV buffers on the HIP virtual memory management API (hipMemAddressReserve / hipMemCreate / hipMemMap).
// The address range of each KV buffer is reserved for the full context up front (pointers stay valid, kernels see one flat array);
// physical memory is mapped in 2 MiB chunks only as the context grows and unmapped when the context is reset. Nothing is paged out:
// the chunks are device allocations, so Windows (WDDM) / Linux (KFD) never has to evict anything for the KV cache.
// HIP only (STRATA_USE_HIP); the CUDA build keeps its plain cudaMalloc buffers.
#pragma once
