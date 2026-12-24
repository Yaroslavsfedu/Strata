// src/core/arch_defaults.cpp - the CUDA request-stack and GDN-stack defaults (see the header for what each is and why).
#include "strata/core/arch_defaults.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

static void set_default(const std::pair<std::string, std::string>& kv) {
    setenv(kv.first.c_str(), kv.second.c_str(), 0);
}

static std::vector<std::pair<std::string, std::string>> parallel_stack_table() {
    return {
        {"STRATA_CKPT_POOL", "1"},
        {"STRATA_CKPT_POOL_READY", "4"},
        {"STRATA_SLOT_CKPT_MOVE", "1"},
        {"STRATA_SLOT_COPY_DIRECT", "1"},
        {"STRATA_SLOT_COPY_BATCHSYNC", "1"},
        {"STRATA_BATCH_GDN_GROUPS", "1"},
        {"STRATA_BATCH_ATTN_ROWS", "1"},
        {"STRATA_BATCH_SELF_COMMIT", "1"},
        {"STRATA_QSA_SLOTS", "1"},
    };
}

std::vector<std::pair<std::string, std::string>> parallel_default_env_cuda(bool linux_cuda, int batch_slots, bool piped_mtp) {
    if (!linux_cuda || batch_slots < 2) return {};
    auto t = parallel_stack_table();
    if (piped_mtp)   // #6160: STRATA_BATCH_SELF_COMMIT turns STRATA_PIPED_MTP off
        t.erase(std::remove_if(t.begin(), t.end(), [](const auto& kv) { return kv.first == "STRATA_BATCH_SELF_COMMIT"; }), t.end());
    return t;
}

std::vector<std::string> apply_parallel_defaults_cuda(bool linux_cuda, int batch_slots, bool piped_mtp) {
    std::vector<std::string> set;
    for (const auto& kv : parallel_default_env_cuda(linux_cuda, batch_slots, piped_mtp)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, =0 included
        set_default(kv);
        set.push_back(kv.first);
    }
    return set;
}

void apply_self_commit_default() {
    for (const auto& kv : parallel_stack_table())
        if (kv.first == "STRATA_BATCH_SELF_COMMIT" && std::getenv(kv.first.c_str()) == nullptr) set_default(kv);
}

std::vector<std::pair<std::string, std::string>> gdn_default_env_cuda(bool linux_cuda) {
    if (!linux_cuda) return {};
    return {{"STRATA_GDN_TC", "1"}, {"STRATA_GDN_CONVL2", "2"}};
}

std::vector<std::string> apply_gdn_defaults_cuda(bool linux_cuda) {
    std::vector<std::string> set;
    for (const auto& kv : gdn_default_env_cuda(linux_cuda)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, =0 included
        set_default(kv);
        set.push_back(kv.first);
    }
    return set;
}

}  // namespace strata::core
