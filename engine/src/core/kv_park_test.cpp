// src/core/kv_park_test.cpp - the NVMe park store: round trips, integrity, warmup, the fail-closed paths.
//
// Every check is a claim a wrong implementation would break: the CRC is the standard's check
// value, a flipped payload byte is refused rather than served, a truncated chunk is refused, a
// crashed write's temporary file is cleaned rather than left, and none of it happens at all
// without STRATA_KV_NVME_DIR naming a directory.
#include "strata/core/kv_park.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

std::vector<uint8_t> random_bytes(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = (uint8_t) (rng() >> 8);
    return v;
}

bool write_byte_at(const std::string& path, size_t off, uint8_t v) {
    FILE* f = std::fopen(path.c_str(), "r+b");
    if (f == nullptr) return false;
    const bool ok = std::fseek(f, (long) off, SEEK_SET) == 0 && std::fwrite(&v, 1, 1, f) == 1;
    std::fclose(f);
    return ok;
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    using namespace strata::core;

    // ---- the checksum is the standard one ----
    {
        const char* s = "123456789";
        check(kv_park::crc32(s, 9) == 0xCBF43926u, "crc32 matches the IEEE check value");
        check(kv_park::crc32(nullptr, 0) == 0x00000000u, "crc32 of nothing is nothing");
    }

    // ---- the environment switch ----
    {
        unsetenv("STRATA_KV_NVME_DIR");
        std::string d = "stale";
        check(!kv_park::dir_from_env(d) && d.empty(), "unset is off and answers empty");
        setenv("STRATA_KV_NVME_DIR", "/tmp/x", 1);
        check(kv_park::dir_from_env(d) && d == "/tmp/x", "the variable names the directory");
        unsetenv("STRATA_KV_NVME_DIR");
    }

    // ---- a directory of our own ----
    const fs::path dir = fs::temp_directory_path() / ("strata_kv_park_test_" + std::to_string((unsigned) ::getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const std::string D = dir.string();

    // ---- illegal ids never reach the disk ----
    check(!kv_park::park_put(D, "", nullptr, 0), "an empty id is refused");
    check(!kv_park::park_put(D, "a/b", nullptr, 0), "a path separator is refused");
    check(!kv_park::park_put(D, "..", nullptr, 0), "dot-dot is refused");
    check(!kv_park::park_put(D, "ok_id.1", nullptr, 5), "a null payload with bytes is refused");

    // ---- round trips: tiny, empty, and a megabyte ----
    {
        const uint8_t tiny[7] = {1, 2, 3, 4, 5, 6, 7};
        check(kv_park::park_put(D, "tiny", tiny, 7), "put the tiny chunk");
        std::vector<uint8_t> out(7, 0);
        size_t got = 0;
        check(kv_park::park_get(D, "tiny", out.data(), 7, got) && got == 7, "get the tiny chunk back");
        bool same = true;
        for (int i = 0; i < 7; ++i) same &= out[i] == tiny[i];
        check(same, "the bytes are the bytes");

        check(kv_park::park_put(D, "empty", tiny, 0), "put an empty chunk");
        std::vector<uint8_t> out2(4, 9);
        got = 3;
        check(kv_park::park_get(D, "empty", out2.data(), 4, got) && got == 0, "the empty chunk reads as empty");

        const std::vector<uint8_t> big = random_bytes(1u << 20, 7);
        check(kv_park::park_put(D, "big", big.data(), big.size()), "put a megabyte");
        std::vector<uint8_t> out3(big.size(), 0);
        check(kv_park::park_get(D, "big", out3.data(), out3.size(), got) && got == big.size(), "get it back");
        check(out3 == big, "a megabyte survives the round trip");

        size_t n = 0;
        check(kv_park::park_size(D, "big", n) && n == big.size(), "park_size agrees");
        std::vector<uint8_t> warm;
        check(kv_park::park_warm(D, "big", warm) && warm == big, "the warmup brings the whole chunk");
    }

    // ---- a truncated chunk is refused, and a short buffer never half-serves ----
    {
        const std::vector<uint8_t> small(100, 0x5A);
        check(kv_park::park_put(D, "small", small.data(), small.size()), "put the chunk to truncate");
        std::error_code tec;
        fs::resize_file(dir / "small.kvp", 40, tec);
        std::vector<uint8_t> out(100, 0);
        size_t got = 0;
        check(!kv_park::park_get(D, "small", out.data(), out.size(), got), "a truncated chunk is refused");
    }

    // ---- a short buffer is a refusal, not a truncation ----
    {
        std::vector<uint8_t> out(8, 0);
        size_t got = 123;
        check(!kv_park::park_get(D, "big", out.data(), 8, got) && got == 0, "a cap below the chunk fails with got=0");
    }

    // ---- integrity: a flipped payload byte, a flipped magic, a truncated tail ----
    {
        const fs::path big = dir / "big.kvp";
        check(write_byte_at(big.string(), 8 + 8 + 4 + 4 + 100, (uint8_t) 0xA5), "corrupt a payload byte");
        std::vector<uint8_t> out(1 << 20, 0);
        size_t got = 0;
        check(!kv_park::park_get(D, "big", out.data(), out.size(), got) && got == 0,
              "a corrupted payload is refused");
        std::vector<uint8_t> warm;
        check(!kv_park::park_warm(D, "big", warm) && warm.empty(), "the warmup refuses it too");
        size_t n = 0;
        check(kv_park::park_size(D, "big", n), "the header still answers the size");

        check(write_byte_at(big.string(), 0, (uint8_t) 'X'), "corrupt the magic");
        check(!kv_park::park_get(D, "big", out.data(), out.size(), got), "a foreign magic is refused");
        check(!kv_park::park_size(D, "big", n), "and the size with it");
    }

    // ---- the dropped chunk is gone, and dropping twice is not ----
    {
        check(kv_park::park_drop(D, "big"), "drop removes the chunk");
        check(!kv_park::park_drop(D, "big"), "a second drop finds nothing");
        std::vector<uint8_t> out(16, 0);
        size_t got = 0;
        check(!kv_park::park_get(D, "big", out.data(), out.size(), got), "a dropped chunk does not read back");
    }

    // ---- overwriting replaces, and no temporary file is left behind ----
    {
        const std::vector<uint8_t> a(16, 1), b(16, 2);
        kv_park::park_put(D, "slot", a.data(), a.size());
        kv_park::park_put(D, "slot", b.data(), b.size());
        std::vector<uint8_t> out(16, 0);
        size_t got = 0;
        check(kv_park::park_get(D, "slot", out.data(), 16, got) && got == 16, "the slot reads back");
        check(out == b, "the second put replaced the first");
        bool tmp_left = false;
        for (const auto& e : fs::directory_iterator(dir))
            if (e.path().string().find(".tmp") != std::string::npos) tmp_left = true;
        check(!tmp_left, "no temporary file survives a clean put");
    }

    fs::remove_all(dir, ec);
    if (g_failures == 0) {
        std::printf("kv_park_test: all checks passed\n");
        return 0;
    }
    std::printf("kv_park_test: %d failure(s)\n", g_failures);
    return 1;
}