// src/core/kv_park.cpp - see include/strata/core/kv_park.hpp.
//
// Plain stdio, no threads, no engine state: a chunk is a file, a warmup is a read, and a
// corruption is a refusal.  Everything here runs only when a caller has a directory in hand
// (STRATA_KV_NVME_DIR's), so the unset case touches nothing at all.
#include "strata/core/kv_park.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {
namespace kv_park {
namespace {

constexpr char kMagic[8] = {'S', 'T', 'R', 'K', 'V', 'P', 'K', '1'};
constexpr size_t kHeader = 8 + 8 + 4 + 4;   // magic, payload bytes, crc, flags

bool legal_id(const std::string& id) {
    if (id.empty() || id.size() > 200 || id == "." || id == "..") return false;
    for (char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
                        c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

std::string chunk_path(const std::string& dir, const std::string& id, const char* suffix) {
    return dir + "/" + id + suffix;
}

void put16(uint8_t* p, uint32_t v) {   // little-endian, byte by byte so the format is host-independent
    p[0] = (uint8_t) (v & 0xFF);
    p[1] = (uint8_t) ((v >> 8) & 0xFF);
    p[2] = (uint8_t) ((v >> 16) & 0xFF);
    p[3] = (uint8_t) ((v >> 24) & 0xFF);
}

void put64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = (uint8_t) ((v >> (8 * i)) & 0xFF);
}

uint32_t get16(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

uint64_t get64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t) p[i] << (8 * i);
    return v;
}

/// Reads exactly `n` bytes, failing short on a truncated file.
bool rd(FILE* f, void* p, size_t n) { return n == 0 || std::fread(p, 1, n, f) == n; }

}  // namespace

bool dir_from_env(std::string& dir) {
    const char* v = std::getenv("STRATA_KV_NVME_DIR");
    dir = v != nullptr ? std::string(v) : std::string();
    return !dir.empty();
}

uint32_t crc32(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (uint32_t) -((int32_t) (c & 1u)));
    }
    return c ^ 0xFFFFFFFFu;
}

bool park_put(const std::string& dir, const std::string& id, const void* data, size_t bytes) {
    if (dir.empty() || !legal_id(id) || (data == nullptr && bytes != 0)) return false;
    const std::string tmp = chunk_path(dir, id, ".kvp.tmp");
    const std::string fin = chunk_path(dir, id, ".kvp");
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) return false;
    uint8_t head[kHeader];
    std::memcpy(head, kMagic, 8);
    put64(head + 8, bytes);
    put16(head + 16, crc32(data, bytes));
    put16(head + 20, 0);   // flags, reserved
    bool ok = std::fwrite(head, 1, kHeader, f) == kHeader;
    if (ok && bytes != 0) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        while (bytes != 0) {   // streamed, so a gigabyte chunk is not a gigabyte of memory at once
            const size_t n = bytes < (1u << 20) ? bytes : (1u << 20);
            ok = std::fwrite(p, 1, n, f) == n;
            if (!ok) break;
            p += n;
            bytes -= n;
        }
    }
    if (ok) ok = std::fflush(f) == 0 && std::ferror(f) == 0;
    if (ok) ok = 0 == std::fclose(f);
    if (!ok) {
        std::remove(tmp.c_str());
        return false;
    }
    if (std::rename(tmp.c_str(), fin.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

namespace {

/// The header of `fin`, verified, or false.  `bytes` receives the payload size.
bool read_header(const std::string& path, uint64_t& bytes) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    uint8_t head[kHeader];
    const bool ok = rd(f, head, kHeader) && std::memcmp(head, kMagic, 8) == 0;
    std::fclose(f);
    if (!ok) return false;
    bytes = get64(head + 8);
    return bytes <= (uint64_t) (1) << 40;   // a chunk above a TiB is a corrupt header, not a park
}

}  // namespace

bool park_get(const std::string& dir, const std::string& id, void* out, size_t cap, size_t& got) {
    got = 0;
    if (dir.empty() || !legal_id(id) || out == nullptr) return false;
    uint64_t bytes = 0;
    if (!read_header(chunk_path(dir, id, ".kvp"), bytes)) return false;
    if (bytes > (uint64_t) cap) return false;
    FILE* f = std::fopen(chunk_path(dir, id, ".kvp").c_str(), "rb");
    if (f == nullptr) return false;
    uint8_t head[kHeader];
    bool ok = rd(f, head, kHeader);
    uint64_t left = bytes;
    uint8_t* o = static_cast<uint8_t*>(out);
    while (ok && left != 0) {
        const size_t n = left < (1u << 20) ? (size_t) left : (1u << 20);
        ok = rd(f, o, n);
        o += n;
        left -= n;
    }
    if (ok) ok = std::ferror(f) == 0;
    std::fclose(f);
    if (!ok) return false;
    if (crc32(out, (size_t) bytes) != get16(head + 16)) return false;
    got = (size_t) bytes;
    return true;
}

bool park_warm(const std::string& dir, const std::string& id, std::vector<uint8_t>& buf) {
    buf.clear();
    size_t n = 0;
    if (!park_size(dir, id, n)) return false;
    buf.resize(n);
    size_t got = 0;
    if (!park_get(dir, id, buf.data(), buf.size(), got) || got != n) {
        buf.clear();
        return false;
    }
    return true;
}

bool park_drop(const std::string& dir, const std::string& id) {
    if (dir.empty() || !legal_id(id)) return false;
    const bool had = std::remove(chunk_path(dir, id, ".kvp").c_str()) == 0;
    (void) std::remove(chunk_path(dir, id, ".kvp.tmp").c_str());   // a crashed write's remains, if any
    return had;
}

bool park_size(const std::string& dir, const std::string& id, size_t& bytes) {
    bytes = 0;
    if (dir.empty() || !legal_id(id)) return false;
    uint64_t n = 0;
    if (!read_header(chunk_path(dir, id, ".kvp"), n)) return false;
    bytes = (size_t) n;
    return true;
}

}  // namespace kv_park
}  // namespace strata::core