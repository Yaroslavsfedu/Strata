// src/q4lite/q4_rdna23.cu - Per-device Real-Card Guard and sub-knobs for STRATA_RDNA23.
#include "q4_rdna23.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::q4lite::gpu {

namespace {

bool env_is_one(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] == '1' && e[1] == '\0';
}

bool env_subknob_on(const char* name) {
    const char* e = std::getenv(name);
    return !(e && e[0] == '0' && e[1] == '\0');
}

bool is_generic_amd_name(const char* name) {
    if (!name || name[0] == '\0') return true;
    return std::strcmp(name, "AMD Radeon") == 0 || std::strcmp(name, "AMD Radeon Graphics") == 0;
}


struct DevCacheEntry {
    bool initialized = false;
    Rdna23DeviceConfig cfg{};
};

std::mutex g_cache_mu;
std::array<DevCacheEntry, 64> g_dev_cache;
std::array<bool, 64> g_refused_logged{};

}  // namespace

bool rdna23_master_enabled() {
    static const bool on = env_is_one("STRATA_RDNA23");
    return on;
}

bool rdna23_exact_enabled() {
    static const bool ex = env_is_one("STRATA_RDNA23_EXACT");
    return ex;
}

Rdna23DeviceConfig rdna23_check_device(int dev) {
    if (!rdna23_master_enabled()) return {};
    if (dev < 0) {
        int cur = 0;
        if (cudaGetDevice(&cur) == cudaSuccess) dev = cur;
        else dev = 0;
    }
    const int idx = dev & 63;
    std::lock_guard<std::mutex> lk(g_cache_mu);
    if (g_dev_cache[idx].initialized) return g_dev_cache[idx].cfg;

    Rdna23DeviceConfig cfg{};
    cfg.exact = rdna23_exact_enabled();

    if (!g_refused_logged[idx]) {
        g_refused_logged[idx] = true;
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            std::fprintf(stderr, "strata-q4-lite: STRATA_RDNA23=1 refused on non-HIP device %d (name='%s')\n", dev, p.name);
        } else {
            std::fprintf(stderr, "strata-q4-lite: STRATA_RDNA23=1 refused on non-HIP device %d\n", dev);
        }
    }

    g_dev_cache[idx].initialized = true;
    g_dev_cache[idx].cfg = cfg;
    return cfg;
}

bool rdna23_cpu_moe_on(int dev) {
    static const bool kOn = env_subknob_on("STRATA_RDNA23_CPU_MOE");
    return kOn && rdna23_check_device(dev).active;
}

bool rdna23_hc_on(int dev) {
    static const bool kOn = env_subknob_on("STRATA_RDNA23_HC");
    return kOn && rdna23_check_device(dev).active;
}

bool rdna23_mtp_on(int dev) {
    static const bool kOn = env_subknob_on("STRATA_RDNA23_MTP");
    return kOn && rdna23_check_device(dev).active;
}

bool rdna23_pf_direct_on(int dev) {
    static const bool kOn = env_subknob_on("STRATA_RDNA23_PF_DIRECT");
    const auto cfg = rdna23_check_device(dev);
    return kOn && cfg.active && cfg.is_rdna3;
}

bool rdna23_pf_stage_on(int dev) {
    static const bool kOn = env_subknob_on("STRATA_RDNA23_PF_STAGE");
    return kOn && rdna23_check_device(dev).active;
}

int rdna23_pf_stage_mib() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_RDNA23_PF_STAGE_MB");
        const int n = e && e[0] ? std::atoi(e) : 160;
        return n > 32 ? n : 32;
    }();
    return v;
}

bool rdna23_rdna2_pf_on(int dev) {
    static const bool kOn = env_subknob_on("STRATA_RDNA23_RDNA2_PF");
    const auto cfg = rdna23_check_device(dev);
    return kOn && cfg.active && cfg.is_rdna2;
}

}  // namespace strata::q4lite::gpu
