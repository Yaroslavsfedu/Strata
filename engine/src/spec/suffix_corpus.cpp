// src/spec/suffix_corpus.cpp - see include/strata/spec/suffix_corpus.hpp.
//
// Pure host code: stdio, no CUDA, no threads.  The file is small by design (the budget bounds it), so
// every operation reads or rewrites the whole thing instead of maintaining an index - simpler to audit
// and impossible to desynchronize.
#include "strata/spec/suffix_corpus.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::spec {
namespace {

constexpr char kMagic[8] = {'S', 'T', 'R', 'A', 'S', 'C', '1', '\0'};
constexpr size_t kMaxBudget = size_t{1} << 20;
constexpr uint64_t kRecCap = uint64_t{1} << 24;   // one record above this is corruption, not a corpus

bool read_exact(FILE* f, void* p, size_t n) {
    return std::fread(p, 1, n, f) == n;
}

/// Reads every well-formed record after the magic.  `torn` is set when the file stops mid-record; the
/// records before it are kept either way.  A missing magic (or no file) leaves `recs` empty and sets
/// `bad` - the caller decides whether that is an error worth a line on stderr or silence.
void read_records(FILE* f, std::vector<std::vector<int32_t>>& recs, bool& torn, bool& bad) {
    char magic[8];
    if (!read_exact(f, magic, sizeof magic) || std::memcmp(magic, kMagic, sizeof magic) != 0) {
        bad = true;
        return;
    }
    for (;;) {
        uint64_t n = 0;
        const bool got_n = read_exact(f, &n, sizeof n);
        if (!got_n) {
            torn = std::feof(f) == 0;   // a clean EOF between records is not torn
            return;
        }
        if (n == 0 || n > kRecCap) {
            bad = true;
            return;
        }
        std::vector<int32_t> buf(static_cast<size_t>(n));
        if (std::fread(buf.data(), sizeof(int32_t), static_cast<size_t>(n), f) != static_cast<size_t>(n)) {
            torn = true;
            return;
        }
        recs.push_back(std::move(buf));
    }
}

bool write_records(const std::string& path, const std::vector<std::vector<int32_t>>& recs) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    const bool ok = std::fwrite(kMagic, 1, sizeof kMagic, f) == sizeof kMagic;
    if (ok) {
        for (const auto& r : recs) {
            const uint64_t n = static_cast<uint64_t>(r.size());
            if (std::fwrite(&n, sizeof n, 1, f) != 1 ||
                (n != 0 && std::fwrite(r.data(), sizeof(int32_t), static_cast<size_t>(n), f) != static_cast<size_t>(n))) {
                std::fclose(f);
                return false;
            }
        }
    }
    const bool flushed = ok && std::fflush(f) == 0;
    std::fclose(f);
    return flushed;
}

}  // namespace

bool corpus_path_from_env(std::string& path) {
    const char* v = std::getenv("STRATA_SUFFIX_CORPUS");
    path = v != nullptr ? std::string(v) : std::string();
    return !path.empty();
}

size_t corpus_token_budget() {
    const char* v = std::getenv("STRATA_SUFFIX_CORPUS_MAX_TOKENS");
    if (v == nullptr || *v == '\0') return 32768;
    const long long n = std::atoll(v);
    if (n <= 0) return 0;
    return static_cast<size_t>(n > static_cast<long long>(kMaxBudget) ? kMaxBudget : n);
}

uint64_t corpus_append_record(const std::string& path, const int32_t* tokens, size_t n, size_t token_budget) {
    if (path.empty() || tokens == nullptr || n == 0 || token_budget == 0 || n > kRecCap) return 0;
    std::vector<std::vector<int32_t>> recs;
    {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (f != nullptr) {
            bool torn = false, bad = false;
            read_records(f, recs, torn, bad);
            std::fclose(f);
        }
    }
    recs.emplace_back(tokens, tokens + n);
    // Trim from the oldest whole records while the file passes the budget; the newest record always stays,
    // so a session whose reply alone exceeds the budget still leaves something to learn from.
    size_t total = 0;
    for (const auto& r : recs) total += r.size();
    size_t drop = 0;
    while (total > token_budget && drop + 1 < recs.size()) {
        total -= recs[drop].size();
        ++drop;
    }
    if (drop != 0) recs.erase(recs.begin(), recs.begin() + static_cast<long>(drop));
    if (!write_records(path, recs)) return 0;
    return static_cast<uint64_t>(total);
}

size_t corpus_load_into(const std::string& path, std::vector<int32_t>& out, size_t max_tokens) {
    out.clear();
    if (path.empty() || max_tokens == 0) return 0;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return 0;
    std::vector<std::vector<int32_t>> recs;
    bool torn = false, bad = false;
    read_records(f, recs, torn, bad);
    std::fclose(f);
    if (bad && recs.empty()) {
        std::fprintf(stderr, "strata suffix corpus: %s is not a corpus file (bad magic); ignored\n", path.c_str());
        return 0;
    }
    size_t total = 0;
    for (const auto& r : recs) {
        const size_t take = std::min(r.size(), max_tokens - total);
        out.insert(out.end(), r.begin(), r.begin() + static_cast<long>(take));
        total += take;
        if (total >= max_tokens) break;
    }
    if (torn)
        std::fprintf(stderr, "strata suffix corpus: %s ends mid-record; the %zu intact token%s before it load\n",
                     path.c_str(), total, total == 1 ? "" : "s");
    return total;
}

}  // namespace strata::spec