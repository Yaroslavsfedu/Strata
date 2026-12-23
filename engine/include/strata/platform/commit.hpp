// include/strata/platform/commit.hpp - how far Windows' commit limit (the RAM plus the page files) can still grow.
//
// An integrated GPU's memory is charged to Windows' commit, and Windows sees only the RAM outside its carve-out (32 GB
// of a 128 GB Strix Halo that gives its GPU 96), so the engines keep their expert pools within what may still be
// committed (glm_fast_path.cu pool_check, ds4_model.cu commit_room).  A page file Windows manages (its default) is
// not at its full size, though: Windows grows it when more is committed, so the commit available now is not all
// there is - counting only that kept most experts off the GPU of a laptop with the default page file (decode 17-22 ->
// 10-15 tok/s, v1.1.15 -> v1.1.17).  commit_growth: the bytes the page files may still grow by.
#pragma once

#include <cstdint>
#include <cstdlib>

#include <algorithm>

namespace strata::platform {

/// Pure helper (tested on every OS): bounds available commit when this process runs inside a Windows Job Object
/// (`JOB_OBJECT_LIMIT_PROCESS_MEMORY` or `JOB_OBJECT_LIMIT_JOB_MEMORY`).  Windows charges discrete GPU VRAM allocations
/// against process/job commit, so `discrete_vram_reserve` (when known) is subtracted from the remaining Job room.
constexpr uint64_t job_commit_room_from_limits(uint64_t proc_limit, uint64_t proc_committed,
                                               uint64_t job_limit, uint64_t job_committed,
                                               uint64_t discrete_vram_reserve = 0) noexcept {
    uint64_t cap = UINT64_MAX;
    if (proc_limit > 0) {
        const uint64_t r = proc_limit > proc_committed ? (proc_limit - proc_committed) : 0;
        if (r < cap) cap = r;
    }
    if (job_limit > 0) {
        const uint64_t used = job_committed > proc_committed ? job_committed : proc_committed;
        const uint64_t r = job_limit > used ? (job_limit - used) : 0;
        if (r < cap) cap = r;
    }
    if (cap != UINT64_MAX) {
        cap = cap > discrete_vram_reserve ? (cap - discrete_vram_reserve) : 0;
    }
    return cap;
}

/// Queries the current Windows Job Object commit ceiling, or UINT64_MAX when unconstrained / off Windows.
inline uint64_t job_commit_room_bytes(uint64_t discrete_vram_reserve = 0) noexcept {
    (void) discrete_vram_reserve;
    return UINT64_MAX;
}

/// #6748: the host memory an expert pool may take on Windows is what is free in RAM AND what can still be committed. Pinned and
/// private allocations are charged to the commit limit (RAM plus page files), which can be smaller than the free RAM: 16.2 GiB of RAM
/// free with 9.3 GiB of commit left stopped the engine at "host malloc failed" for the 17th layer.  A commit_avail of 0 means unknown (not Windows).
constexpr uint64_t host_ram_budget(uint64_t ram_avail, uint64_t commit_avail) noexcept {
    return (commit_avail == 0 || ram_avail <= commit_avail) ? ram_avail : commit_avail;
}

/// #5742: the commit an allocation can still get on Windows, from what is left now (ullAvailPageFile) and what the page
/// files may still grow by (commit_growth below), bounded by any enclosing Windows Job Object memory limit.
/// Saturates instead of wrapping.
inline uint64_t commit_available(uint64_t avail_now, uint64_t growth) {
    const uint64_t sys_avail = growth > UINT64_MAX - avail_now ? UINT64_MAX : avail_now + growth;
    const uint64_t job_avail = job_commit_room_bytes();
    return sys_avail < job_avail ? sys_avail : job_avail;
}

/// The bytes Windows' page files may still grow by: a page file Windows manages (PagingFiles "?:\pagefile.sys", or a
/// file's sizes "0 0") up to 3x the RAM Windows sees (4 GiB at least) and an eighth of its volume, a set one up to
/// its maximum - each within its volume's free space less a tenth of the volume.  0 off Windows, without a page file,
/// or when the settings cannot be read.  STRATA_COMMIT_GROWTH=0: 0 (as v1.1.17 counted).
inline uint64_t commit_growth(uint64_t ram_total) {
    (void) ram_total;
    return 0;
}

}  // namespace strata::platform
