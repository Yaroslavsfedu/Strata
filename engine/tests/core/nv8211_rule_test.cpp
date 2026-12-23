// Host test of the #8211 card rule (strata/core/nv8211.hpp): opt-in on every card, and the switches.
// The rule is a pure function of (hip, the STRATA_NV8211 text, the architecture switch text); the card's
// compute capability only decides which architecture switch nv8211_arch_env reads (8.6 / 8.9 have one, the
// rest - including the removed Blackwell ranks - answer nullptr).
#include "strata/core/nv8211.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

using strata::nv8211_arch_env;
using strata::nv8211_env_tri;
using strata::nv8211_rule;

int main() {
    unsetenv("STRATA_SM86_PERF");
    unsetenv("STRATA_SM89_PERF");
    unsetenv("STRATA_NV8211");

    // nv8211_env_tri: -1 unset / empty, 0 off ("0"), 1 on (anything else)
    assert(nv8211_env_tri(nullptr) == -1);
    assert(nv8211_env_tri("") == -1);
    assert(nv8211_env_tri("0") == 0);
    assert(nv8211_env_tri("1") == 1);
    assert(nv8211_env_tri("2") == 1);

    // nothing set: the released path on every card (the #8211 parts are opt-in)
    for (int cc : {60, 61, 70, 75, 80, 86, 89, 90, 120, 121}) {
        assert(!nv8211_rule(false, cc, nullptr, nullptr));
        assert(!nv8211_rule(false, cc, "", ""));
    }
    // a HIP / SYCL / Metal build never takes them
    assert(!nv8211_rule(true, 86, "1", "1"));
    // STRATA_NV8211=1: every card, whatever its architecture or SKU
    for (int cc : {60, 75, 80, 86, 89, 120, 121}) assert(nv8211_rule(false, cc, "1", nullptr));
    // =0 on either switch turns everything off
    assert(!nv8211_rule(false, 86, "0", "1"));
    assert(!nv8211_rule(false, 86, "1", "0"));
    // the architecture switch alone (STRATA_SM86_PERF / STRATA_SM89_PERF = 1) turns them on when STRATA_NV8211 is unset
    assert(nv8211_rule(false, 86, nullptr, "1"));
    assert(nv8211_rule(false, 89, nullptr, "1"));
    // the rule ignores cc; the card's architecture picks which switch nv8211_arch_env reads
    assert(nv8211_arch_env(86) == nullptr);    // STRATA_SM86_PERF unset here
    assert(nv8211_arch_env(89) == nullptr);    // STRATA_SM89_PERF unset here
    assert(nv8211_arch_env(75) == nullptr);    // no switch of its own
    assert(nv8211_arch_env(120) == nullptr);   // the Blackwell ranks are gone; no switch
    std::printf("nv8211_rule_test: ok\n");
    return 0;
}
