// src/spec/suffix_corpus_test.cpp - the corpus file round-trips, trims, fails soft, and seeds a drafter.
//
// The last case is the one that matters: a token history written by one "session" and read back by the
// next must land in the SuffixDrafter's tables exactly as if it had been appended live, so that a prompt
// resuming the old text proposes the old continuation.  Everything before it checks the file's own rules:
// budget trimming keeps the newest record, a torn tail costs proposals and nothing else, and a missing or
// foreign file is silence, not a crash.
#include "strata/spec/suffix_corpus.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <vector>

#include "strata/spec/suffix_drafter.hpp"

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

bool same(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    return a.size() == b.size() && (a.empty() || std::equal(a.begin(), a.end(), b.begin()));
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "strata_suffix_corpus_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const fs::path file = dir / "corpus.bin";

    // 1. Round trip: two records come back in order.
    const std::vector<int32_t> r1 = {1, 2, 3, 4, 5}, r2 = {6, 7, 8};
    check(strata::spec::corpus_append_record(file.string(), r1.data(), r1.size(), 1000) == 5, "append r1");
    check(strata::spec::corpus_append_record(file.string(), r2.data(), r2.size(), 1000) == 8, "append r2");
    std::vector<int32_t> loaded;
    check(strata::spec::corpus_load_into(file.string(), loaded, 1000) == 8, "load count");
    const std::vector<int32_t> both = [] {
        std::vector<int32_t> v;
        for (int32_t x : {1, 2, 3, 4, 5, 6, 7, 8}) v.push_back(x);
        return v;
    }();
    check(same(loaded, both), "load content");

    // 2. Budget: the oldest records go first; the newest record always stays.
    const std::vector<int32_t> big(12, 9);
    strata::spec::corpus_append_record(file.string(), big.data(), big.size(), 10);
    loaded.clear();
    strata::spec::corpus_load_into(file.string(), loaded, 1000);
    check(same(loaded, big), "trim keeps only the newest record");

    // 3. A load budget shorter than the file stops mid-record and returns what fit.
    const std::vector<int32_t> rec(20, 3);
    strata::spec::corpus_append_record(file.string(), rec.data(), rec.size(), 1000);
    loaded.clear();
    check(strata::spec::corpus_load_into(file.string(), loaded, 15) == 15, "budget clamp count");
    check(loaded.size() == 15 && loaded[12] == 3, "budget clamp content");

    // 4. A foreign file and a missing file are silence.
    {
        FILE* f = std::fopen(file.c_str(), "wb");
        std::fputs("this is not a corpus", f);
        std::fclose(f);
    }
    loaded.assign(7, 42);
    check(strata::spec::corpus_load_into(file.string(), loaded, 100) == 0, "bad magic loads nothing");
    check(loaded.empty(), "bad magic clears the output");
    check(strata::spec::corpus_load_into((dir / "nope.bin").string(), loaded, 100) == 0, "missing file");

    // 5. The point of the whole module: a seeded drafter proposes the old continuation.
    std::filesystem::remove(file, ec);
    const std::vector<int32_t> story = {101, 102, 103, 104, 105, 106, 107, 108, 201, 202, 203};
    strata::spec::corpus_append_record(file.string(), story.data(), story.size(), 1000);
    {
        std::vector<int32_t> seed;
        check(strata::spec::corpus_load_into(file.string(), seed, 1000) == story.size(), "seed load");
        strata::spec::SuffixDrafter d(3, 32, size_t{1} << 16);
        d.append(seed.data(), seed.size());
        const std::vector<int32_t> prompt = {101, 102, 103, 104, 105, 106, 107, 108};
        d.append(prompt.data(), prompt.size());
        int32_t out[4] = {0, 0, 0, 0};
        const int k = d.propose(4, out);
        check(k >= 1, "seeded drafter proposes");
        check(k >= 1 && out[0] == 201, "the proposal is the recorded continuation");
        // An unseeded drafter over the same prompt has nothing to say.
        strata::spec::SuffixDrafter bare(3, 32, size_t{1} << 16);
        bare.append(prompt.data(), prompt.size());
        int32_t out2[4] = {1, 1, 1, 1};
        check(bare.propose(4, out2) == 0, "unseeded drafter stays quiet");
    }

    std::error_code ignored;
    fs::remove_all(dir, ignored);
    if (g_failures == 0) {
        std::printf("suffix_corpus_test: all checks passed\n");
        return 0;
    }
    std::printf("suffix_corpus_test: %d failure(s)\n", g_failures);
    return 1;
}