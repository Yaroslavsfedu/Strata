// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_os.hpp - the few OS services maya-ds4 needs, on Linux and on Windows: files read at an offset and
// mapped read-only (the experts read in place), page-cache hints, anonymous host memory on a NUMA node, thread pinning,
// each NUMA node's physical cores, the RAM this process can still get.  (On Windows as src/core/expert_source.cpp
// does it for GLM: no FILE_FLAG_RANDOM_ACCESS - the page cache must keep what it read.)
#pragma once


#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace strata::ds4::os {

/// Windows sleeps in 15.6 ms ticks unless a process asks for finer ones: the CPU lane's service thread naps (sleep_for 20 us)
/// between tokens, and the device's first wait of the next token then waits out the tick.  1 ms for the process's life
/// (Project Maya #358).  Off by default (owner PC, shipped profile, 3 pairs: not faster in every pair); DS4_TIMER_MS=1 turns it on.
/// Elsewhere nothing.
inline void fine_timer() {
}

using fd_t = intptr_t;
constexpr fd_t kBadFd = -1;


/// A file opened for reading (kBadFd: it could not be).
inline fd_t open_ro(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    return fd < 0 ? kBadFd : (fd_t) fd;
}
/// The same file opened for unbuffered reads (Linux: O_DIRECT - no page cache, the disk straight into the buffer;
/// kBadFd where the filesystem refuses it, or on Windows, whose unbuffered reads of a mapped file take a slow path)
inline fd_t open_direct(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) return kBadFd;
    return (fd_t) fd;
}
/// [off, off + n) through an unbuffered descriptor into dst, a kDirectAlign-aligned buffer of at least
/// direct_span(off, n) bytes: the file read from off rounded down, so the bytes land at dst + (off % kDirectAlign).
/// False if a read fails (the caller reads buffered instead).
constexpr uint64_t kDirectAlign = 4096;
inline uint64_t direct_span(uint64_t off, uint64_t n) {
    const uint64_t a0 = off & ~(kDirectAlign - 1), a1 = (off + n + kDirectAlign - 1) & ~(kDirectAlign - 1);
    return a1 - a0;
}
inline bool pread_direct(fd_t f, void* dst, uint64_t n, uint64_t off) {
    const uint64_t a0 = off & ~(kDirectAlign - 1), need = direct_span(off, n), want = (off - a0) + n;
    uint8_t* p = (uint8_t*) dst;
    uint64_t got = 0;
    while (got < need) {
        const ssize_t r = ::pread((int) f, p + got, (size_t) std::min<uint64_t>(need - got, 1ull << 30), (off_t) (a0 + got));
        if (r < 0) return false;
        if (r == 0) break;   // (the file's end: the last aligned read is short)
        got += (uint64_t) r;
        if ((uint64_t) r % kDirectAlign != 0) break;
    }
    return got >= want;
}
/// Windows: the file opened for overlapped unbuffered random reads (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED |
/// FILE_FLAG_RANDOM_ACCESS), for a file no view of this process maps - unbuffered reads of a mapped file take a slow
/// path there (open_direct); kBadFd elsewhere.
inline fd_t open_unbuffered(const std::string& path) {
    (void) path;
    return kBadFd;
}
/// File opened for overlapped random buffered reads (Windows: FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS so
/// arbitrary Engram batches fly to the drive in parallel without sequential read-ahead thrashing; POSIX: O_RDONLY).
inline fd_t open_overlapped_random(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    return fd < 0 ? kBadFd : (fd_t) fd;
}
/// [off, off + n) through open_unbuffered's handle into buf, kDirectAlign-aligned and at least direct_span(off, n)
/// bytes: the bytes land at buf + off % kDirectAlign.  Safe on overlapped handles (including handles bound to an IOCP).
inline bool pread_unbuffered(fd_t f, void* buf, uint64_t n, uint64_t off) {
    (void) f, (void) buf, (void) n, (void) off;
    return false;
}
/// The same file opened for reads from many threads at once (Windows runs the reads of a synchronous handle one at a
/// time, so an overlapped one; Linux: a plain descriptor, pread is concurrent anyway)
inline fd_t open_par(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    return fd < 0 ? kBadFd : (fd_t) fd;
}
/// n bytes at off through open_par's handle (any thread, concurrently)
inline bool pread_par(fd_t f, void* dst, uint64_t n, uint64_t off) {
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const ssize_t r = ::pread((int) f, p, (size_t) std::min<uint64_t>(n, 1ull << 30), (off_t) off);
        if (r <= 0) return false;
        p += r, off += (uint64_t) r, n -= (uint64_t) r;
    }
    return true;
}
/// `from` renamed to `to`, replacing `to` if it exists (rename(2) does; Windows' rename fails on an existing file, so
/// MoveFileExW with MOVEFILE_REPLACE_EXISTING)
inline bool replace_file(const std::string& from, const std::string& to) {
    return std::rename(from.c_str(), to.c_str()) == 0;
}
inline void close_fd(fd_t f) {
    if (f == kBadFd) return;
    ::close((int) f);
}
inline uint64_t file_size(fd_t f) {
    struct stat sb;
    return ::fstat((int) f, &sb) == 0 && sb.st_size > 0 ? (uint64_t) sb.st_size : 0;
}
/// n bytes at offset off into dst (any thread, concurrently); false if the file ends first or a read fails.
/// On Windows, safe on both synchronous and FILE_FLAG_OVERLAPPED handles (including handles bound to an IOCP).
inline bool pread_full(fd_t f, void* dst, uint64_t n, uint64_t off) {
    if (f == kBadFd) return false;
    if (n == 0) return true;
    uint8_t* p = (uint8_t*) dst;
    while (n > 0) {
        const uint64_t want = std::min<uint64_t>(n, 1ull << 30);
        const ssize_t rr = ::pread((int) f, p, (size_t) want, (off_t) off);
        if (rr <= 0) return false;
        const uint64_t r = (uint64_t) rr;
        p += r, off += r, n -= r;
    }
    return true;
}

/// One read request inside a parallel overlapped batch (`OverlappedBatchIO::execute` / `pread_batch_overlapped`).
struct BatchReadReq {
    fd_t fd = kBadFd;         // handle opened with open_overlapped_random / open_unbuffered (Windows) or open_ro
    uint64_t off = 0;         // byte offset in file
    uint32_t len = 0;         // exact bytes to read into dst
    void* dst = nullptr;      // destination buffer
    bool unbuffered = false;  // true if fd has FILE_FLAG_NO_BUFFERING (reads via 4 KiB-aligned slab)
    uint32_t tag = 0;         // caller-owned metadata, untouched by the engine
    uint8_t ok = 0;           // output: 1 if all `len` bytes were read, 0 on failure
};

/// Zero-allocation reusable parallel overlapped batch reader backed by a Windows I/O Completion Port (IOCP).
/// Supports arbitrary batch sizes (including > MAXIMUM_WAIT_OBJECTS = 64) via sliding-window pipelining and
/// batched `GetQueuedCompletionStatusEx` reaping, handling both buffered and 4 KiB-aligned unbuffered reads.
/// Not thread-safe per instance: keep one instance per worker thread alongside that thread's file handles.
class OverlappedBatchIO {
public:
    static constexpr uint32_t kDefaultMaxInFlight = 128;
    static constexpr uint32_t kSlabBytes = 4 * (uint32_t) kDirectAlign;   // 16 KiB per in-flight slot

    explicit OverlappedBatchIO(uint32_t max_in_flight = kDefaultMaxInFlight) {
        (void) max_in_flight;
    }
    ~OverlappedBatchIO() {
    }
    OverlappedBatchIO(const OverlappedBatchIO&) = delete;
    OverlappedBatchIO& operator=(const OverlappedBatchIO&) = delete;

    /// Call before closing an `fd` that was passed to `execute()` so OS handle-value reuse cannot confuse tracking.
    void unbind(fd_t fd) {
        (void) fd;
    }
    /// Clear all tracked handles (call before closing a worker's handles).
    void reset_handles() {
    }

    /// Execute `count` read requests in parallel. Sets `reqs[i].ok` to 1 on full read, 0 on failure.
    /// Returns the number of requests that succeeded.
    size_t execute(BatchReadReq* reqs, size_t count) {
        if (count == 0) return 0;
        for (size_t i = 0; i < count; ++i) reqs[i].ok = 0;
        return execute_fallback(reqs, count);
    }

private:
    static size_t execute_fallback(BatchReadReq* reqs, size_t count) {
        size_t ok_count = 0;
        for (size_t i = 0; i < count; ++i) {
            BatchReadReq& r = reqs[i];
            if (r.len == 0) {
                r.ok = 1;
                ++ok_count;
                continue;
            }
            if (r.fd == kBadFd || r.dst == nullptr) continue;
            const bool ok = pread_full(r.fd, r.dst, r.len, r.off);
            if (ok) {
                r.ok = 1;
                ++ok_count;
            }
        }
        return ok_count;
    }

};

/// Execute a batch of overlapped reads through a reusable `OverlappedBatchIO` engine.
inline size_t pread_batch_overlapped(OverlappedBatchIO& io, BatchReadReq* reqs, size_t count) {
    return io.execute(reqs, count);
}
/// The whole file mapped read-only (nullptr: it could not be).
inline void* map_ro(fd_t f, uint64_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = ::mmap(nullptr, (size_t) bytes, PROT_READ, MAP_SHARED, (int) f, 0);
    return p == MAP_FAILED ? nullptr : p;
}
inline void unmap(void* p, uint64_t bytes) {
    if (p == nullptr) return;
    ::munmap(p, (size_t) bytes);
}
/// A hint that [off, off + n) of the file is needed soon (need) or not again soon (!need); nothing where the OS has
/// no such hint for a file (Windows' page cache reads ahead on its own).
inline void advise(fd_t f, uint64_t off, uint64_t n, bool need) {
    posix_fadvise((int) f, (off_t) off, (off_t) n, need ? POSIX_FADV_WILLNEED : POSIX_FADV_DONTNEED);
}

/// Ranges of a file's mapping about to be read: the OS reads them in now, with large requests side by side, instead of
/// a page fault at a time later (Windows: PrefetchVirtualMemory - cold expert-sized pieces came in 5x faster on an NVMe;
/// Linux: madvise WILLNEED, the kernel's read-ahead of the whole range).  Best effort: a failure changes nothing.
inline void prefetch(const std::vector<std::pair<const void*, size_t>>& ranges) {
    if (ranges.empty()) return;
    const uintptr_t pg = 4096;
    for (const auto& x : ranges) {
        const uintptr_t a = (uintptr_t) x.first, b = a & ~(pg - 1);
        madvise((void*) b, x.second + (a - b), MADV_WILLNEED);
    }
}

/// Whether every page of [p, p + n) of a file's mapping is in the page cache (Linux mincore; elsewhere false: the
/// caller reads buffered anyway, which the cache serves)
inline bool resident(const void* p, size_t n) {
    const uintptr_t pg = 4096, a = (uintptr_t) p, b = a & ~(pg - 1);
    const size_t len = n + (a - b), np = (len + pg - 1) / pg;
    thread_local std::vector<unsigned char> v;
    if (v.size() < np) v.resize(np);
    if (mincore((void*) b, len, v.data()) != 0) return false;
    for (size_t i = 0; i < np; ++i)
        if ((v[i] & 1) == 0) return false;
    return true;
}

/// Whether a range of a file's mapping looks resident, so that prefetch() would only cost CPU time (it walks every page:
/// ~50 ns a 4 KiB page on Windows - 0.34 ms for a 6.3 MB expert matrix on a Strix Halo): `samples` pages spread over
/// it all resident (Linux: mincore, the page cache; Windows: QueryWorkingSetEx, the process's working set - a page on
/// the standby list counts as not resident, and prefetch() is what brings those back cheaply).  An expert's pages are
/// read together, so they come and go together: a wrong "yes" costs page faults, a wrong "no" a prefetch.
inline bool resident_sampled(const void* p, size_t bytes, int samples = 8) {
    if (bytes == 0) return true;
    const uintptr_t pg = 4096, a = (uintptr_t) p, span = bytes - 1;
    samples = std::max(1, std::min(samples, 16));
    for (int i = 0; i < samples; ++i) {
        unsigned char v = 0;
        const uintptr_t at = (a + (samples > 1 ? span / (samples - 1) * i : 0)) & ~(pg - 1);
        if (mincore((void*) at, pg, &v) != 0 || !(v & 1)) return false;
    }
    return true;
}
/// prefetch() of the ranges that do not look resident (resident_sampled) - on Windows, where PrefetchVirtualMemory walks
/// every page of a resident range (0.34 ms a 6.3 MB expert matrix on a Strix Halo); Linux's madvise(WILLNEED) on cached
/// pages costs ~1 us a matrix (a Core i5-12600T), less than the residency check (2.5 us): every range there
inline void prefetch_cold(const std::vector<std::pair<const void*, size_t>>& ranges) {
    prefetch(ranges);
}

/// Whether [p, p + n) of a file's mapping is in RAM now: every page (Linux, one mincore), sampled pages of the working
/// set (Windows; a page on the standby list counts as not in RAM)
inline bool in_ram(const void* p, size_t n) {
    return resident(p, n);
}

/// (a test of DISK_SKIP_AUTO's switch back) this process's file mappings out of RAM: Linux - its pages unmapped
/// (madvise DONTNEED) and the files' cached pages dropped (posix_fadvise DONTNEED; clean pages, no root needed);
/// Windows - the mapped views out of the working set (VirtualUnlock of unlocked pages), then the rest of it
inline void drop_cached(const std::vector<std::pair<uint8_t*, size_t>>& maps, const std::vector<fd_t>& fds) {
    for (const auto& m : maps)
        if (m.first != nullptr && m.second > 0) madvise((void*) m.first, m.second, MADV_DONTNEED);
    for (fd_t f : fds)
        if (f != kBadFd) posix_fadvise((int) f, 0, 0, POSIX_FADV_DONTNEED);
}

/// Bytes free in the kernel's explicit huge-page pool (HugePages_Free x Hugepagesize); 0 elsewhere or when unreadable.
/// (MemAvailable does not count a reserved pool, so a budget that must see it - the copy arena on DS4_COPY_HUGETLB -
/// adds this.)
inline uint64_t huge_free_bytes() {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return 0;
    char line[256];
    uint64_t pages = 0, size_kb = 0;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        unsigned long long v = 0;
        if (std::sscanf(line, "HugePages_Free: %llu", &v) == 1) pages = v;
        else if (std::sscanf(line, "Hugepagesize: %llu kB", &v) == 1) size_kb = v;
    }
    std::fclose(f);
    return pages * size_kb * 1024ull;
}

/// Anonymous memory on explicit 2 MB huge pages (MAP_HUGETLB, from the kernel's pool - reserve it first, e.g.
/// `sysctl vm.nr_hugepages=N`): rounded up to a whole number of huge pages, `*got` its size.  nullptr: the pool is empty
/// or the kernel cannot.  (Unlike THP, a pin of this memory keeps 2 MB pages: a DMA from it does not need 4 KB
/// translations, which is what DS4_COPY_PIN's registered arena wanted.)
inline void* huge_alloc(size_t bytes, size_t* got = nullptr) {
#if defined(_WIN32) || defined(__APPLE__)   // (macOS has no MAP_HUGETLB)
    (void) bytes, (void) got;
    return nullptr;
#else
    const size_t hp = (size_t) 2 << 20;
    const size_t hb = (bytes + hp - 1) / hp * hp;
    void* m = ::mmap(nullptr, hb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    if (got != nullptr) *got = hb;
    return m;
#endif
}

/// Anonymous memory on NUMA node `node` of `nodes` (node < 0 or nodes < 2: wherever the first touch puts it), on huge
/// pages where the OS gives them; nullptr if it cannot be had.
inline void* anon_alloc(size_t bytes, int node, int nodes) {
    void* m = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return nullptr;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    // Skip MADV_HUGEPAGE when Linux THP defrag is [madvise]/[always]/[defer+madvise]: on long-uptime servers
    // with fragmented RAM, MADV_HUGEPAGE triggers synchronous kernel compaction across all copy threads
    // (dropping 80 GB load from ~5 GB/s down to ~40 MB/s). Allow opt-in via STRATA_DS4_THP=1.
    static const bool thp_madvise_ok = [] {
        if (const char* e = std::getenv("STRATA_DS4_THP")) return std::atoi(e) != 0;
        std::FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/defrag", "r");
        if (!f) return true;
        char buf[128] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        const std::string s(buf, n);
        return s.find("[madvise]") == std::string::npos && s.find("[always]") == std::string::npos &&
               s.find("[defer+madvise]") == std::string::npos;
    }();
    if (thp_madvise_ok) madvise(m, bytes, MADV_HUGEPAGE);
#elif defined(MADV_HUGEPAGE)
    madvise(m, bytes, MADV_HUGEPAGE);
#endif
    if (node >= 0 && nodes > 1) {
        unsigned long mask[4] = {0, 0, 0, 0};
        mask[node / 64] = 1ul << (node % 64);
        syscall(SYS_mbind, m, bytes, 2 /* MPOL_BIND */, mask, 256, 0);
    }
    return m;
}
/// An address range of `bytes` reserved (no memory behind it yet), and pieces of it made real: the store's arena is one range so a
/// kernel can tell its pointers by [lo, hi).  nullptr: it could not be had.
inline void* range_reserve(size_t bytes) {
    void* m = ::mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return m == MAP_FAILED ? nullptr : m;
}
inline bool range_commit(void* p, size_t bytes) {
    return ::mprotect(p, bytes, PROT_READ | PROT_WRITE) == 0;
}
/// A committed piece of a reserved range given back to the system (its address range stays reserved)
inline void range_decommit(void* p, size_t bytes) {
    ::madvise(p, bytes, MADV_DONTNEED);
    ::mprotect(p, bytes, PROT_NONE);
}
inline void range_release(void* p, size_t bytes) {
    if (p == nullptr) return;
    ::munmap(p, bytes);
}
inline void anon_free(void* p, size_t bytes) {
    if (p == nullptr) return;
    ::munmap(p, bytes);
}

/// The calling thread, or `t`, on logical CPU `cpu` (Windows: the first 64 CPUs, processor group 0).
inline void pin_self(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof set, &set);
}
inline void pin_thread(std::thread& t, int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(t.native_handle(), sizeof(set), &set);
}

/// A physical core: the logical CPUs of it this process may run on (the first one first), and its efficiency class
/// (Windows' EfficiencyClass - higher is faster; Linux: 1 for a hybrid Intel CPU's performance cores, 0 otherwise).
struct Core {
    std::vector<int> cpus;
    int eff = 0;
};


/// Windows' commit (RAM + page file, what every private allocation is charged to - on an integrated GPU the GPU's
/// own allocations too): the limit, what this process can still commit, the RAM; all ~0 where there is no such limit
/// (Linux overcommits; its RAM is ram_avail's business).
struct Commit {
    uint64_t limit = ~uint64_t{0}, avail = ~uint64_t{0}, ram = ~uint64_t{0};
};
inline Commit commit() {
    Commit c;
    return c;
}

}  // namespace strata::ds4::os
