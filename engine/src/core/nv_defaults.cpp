// src/core/nv_defaults.cpp - see include/strata/core/nv_defaults.hpp.
#include "strata/core/nv_defaults.hpp"

#include "strata/core/defaults_026.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/nv_arch_class.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/core/q4_opt.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/prefill/fused_tile_rule.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::core {

namespace {
bool off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0';
}
}  // namespace

bool adapt_fetch_default_card(int major, int minor, uint64_t vram_bytes) {
    const int cc = strata::cc_of(major, minor);
    if (vram_bytes == 0) return false;
    if (cc == 86) return vram_bytes <= kAdaptFetchLowVramBytes;
    return false;
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor) {
    return nv_default_env(major, minor, strata::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026) {
    return nv_default_env(major, minor, defaults026, 0);
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026, uint64_t main_vram_bytes) {
    return nv_default_env(major, minor, defaults026, main_vram_bytes, 0, 0);
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026, uint64_t main_vram_bytes, int cudart_version) {
    return nv_default_env(major, minor, defaults026, main_vram_bytes, cudart_version, 0);
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026, uint64_t main_vram_bytes, int cudart_version, int main_sm_count) {
    std::vector<std::pair<std::string, std::string>> t;
    constexpr uint64_t kVheadMinVramBytes = 22ull << 30;
    const NvArchClass ac = classify_nv_arch(major, minor, main_sm_count);
    if (ac == NvArchClass::Ampere) {
        if (off("STRATA_SM86_PERF")) return t;
        t = {
            {"STRATA_ADAPT_LAG", "2"},
            {"STRATA_CPU_IQ_ALL_EXACT1", "1"},
            {"STRATA_SIDE_MIXER", "2"},
            {"STRATA_ATTN_DAILY", "1"},
            {"STRATA_GR_UP75", "1"},
            {"STRATA_GU_SWIGLU", "1"},
            {"STRATA_QSA_ROWS", "1"},
            {"STRATA_B6_MMVQ_ROWS", "1"},
            {"STRATA_DEQUANT_SIDE", "1"},
            {"STRATA_LFUSE", "1"},
            {"STRATA_PLE_COMPACT", "1"},
            {"STRATA_PLE_COPY_STREAM", "1"},
            {"STRATA_PF_FUSED_KQ", "1"},
            {"STRATA_HC_UPMIX", "1"},
            {"STRATA_Q80_ROWS1", "1"},
            {"STRATA_EXP_MODE", "8"},
            {"STRATA_PREFILL_CPU_SHARE_NT", "32"},
        };
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled()) {
            t.push_back({"STRATA_QFUSE", "1"});
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
        if (!defaults026) {
            t.push_back({"STRATA_RTX30_Q4", "1"});
            t.push_back({"STRATA_KQP_CUDA", "1"});
            t.push_back({"STRATA_KQP_CUDA_FAST", "1"});
            t.push_back({"STRATA_HC_BF16TC", "1"});
            t.push_back({"STRATA_K256_CPASYNC", "1"});
            t.push_back({"STRATA_PF_GEMM_W8A8", "1"});
            t.push_back({"STRATA_PA_I8_TR", "1"});
            t.push_back({"STRATA_DQ_FAST", "1"});
            t.push_back({"STRATA_Q8_V70", "1"});
            t.push_back({"STRATA_MMVQ_IL_86Q", "1"});
            t.push_back({"STRATA_ATTN_PF", "1"});
            t.push_back({"STRATA_UC_SWZ", "1"});
            if (main_vram_bytes >= kVheadMinVramBytes) t.push_back({"STRATA_VHEAD_BITPLANE", "1"});
        }
        if (!defaults026 && adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"STRATA_ADAPT_FETCH", "2"});
#ifdef STRATA_RTX30_CUDA
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes ||
                 (!defaults026 && main_vram_bytes > kAdaptFetchLowVramBytes &&
                  strata::core::rtx30_q4_request().mode == 2 &&
                  strata::core::rtx30_q4_env_sub("STRATA_RTX30_Q4_DEVHITS", true))) {
            t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
        }
#else  // not STRATA_RTX30_CUDA: the base text
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
#endif  // STRATA_RTX30_CUDA
    }
    return t;
}

std::vector<std::string> apply_nv_defaults(int major, int minor, uint64_t main_vram_bytes, int cudart_version, int main_sm_count) {
    const NvArchClass ac = classify_nv_arch(major, minor, main_sm_count);
    std::vector<std::string> set;
    bool fetch_set = false;
    for (const auto& kv : nv_default_env(major, minor, strata::qwen_defaults_026(), main_vram_bytes, cudart_version, main_sm_count)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
        set.push_back(kv.first);
        if (kv.first == "STRATA_ADAPT_FETCH") fetch_set = true;
    }
    adapt_fetch_default_flag() = fetch_set;
    if (!set.empty()) {
        const char* arch_label = nv_arch_class_name(ac);
        std::fprintf(stderr, "strata: %s: %zu speed switches on by default (STRATA_SM86_PERF=0 turns them off; a switch you set is kept%s): ",
                     arch_label, set.size(),
                     fetch_set ? "; ADAPT_FETCH is on because this card has 16 GiB of memory or less, it does not give bit-for-bit the same text, STRATA_ADAPT_FETCH=0 turns it off" : "");
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    return set;
}

std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor) {
    return nv_kq_default_env(min_major, min_minor, strata::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (defaults026) return t;
    if (strata::cc_of(min_major, min_minor) / 10 < 8) return t;   // Volta / Turing / Pascal: not measured, keep the FP16 prompt path
    const char* sw = std::getenv("STRATA_NV_KQ_DEFAULT");
    if (sw != nullptr && sw[0] == '0') return t;
    if (!kNvKqDefaultOn && !(sw != nullptr && sw[0] == '1')) return t;
    t.push_back({"STRATA_MMQ_KQ", "1"});
    (void) min_minor;
    return t;
}

bool nv_kq_fused_here(int major, int minor, int sms) {
    namespace ft = strata::prefill::fused_tile;
    if (ft::pf_env(std::getenv("STRATA_PF_FUSED")) == 0) return false;
    const ft::Card c{false, false, sms, ft::s86_class(major, minor, off("STRATA_PF_FUSED_SM86"))};   // s120 / s121: the Blackwell and GB10 classes are gone; sm_86 drives the rule
    return ft::kq_takes(ft::pf_env(std::getenv("STRATA_PF_FUSED_KQ")), c, ft::sm40_env_of(std::getenv("STRATA_PF_FUSED_SM40")));
}

std::string nv_kq_default_line(bool fused_here) {
    return nv_kq_default_line(fused_here, true);
}

std::string nv_kq_default_line(bool fused_here, bool mmq_built) {
    if (!mmq_built) {   // a build without MMQ: Strata's own kernels read every K-quant layer
        if (fused_here)
            return "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own kernels "
                   "(Q4_K and Q5_K gate/up with a Q5_1 or Q8_0 down); the 'prompt kernels' line below gives the counts";
        return "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own int8 kernels (this engine has no MMQ kernels)";
    }
    if (fused_here)
        return "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own kernels where they cover the layer "
               "(Q4_K and Q5_K gate/up with a Q5_1 or Q8_0 down) and on llama.cpp's MMQ kernels for the rest (STRATA_PF_FUSED_KQ=0 gives all of them back to MMQ)";
    return "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on llama.cpp's MMQ kernels "
           "(STRATA_MMQ_KQ=0 or STRATA_NV_KQ_DEFAULT=0 turns it off)";
}

bool nv_kq_expert_type(int ggml_type) {
    // ggml type ids: Q5_1 = 7, Q4_K = 12, Q5_K = 13, Q6_K = 14 (the cases of prefill::mmq::supported() behind kq_ok())
    return ggml_type == 7 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14;
}

bool nv_kq_line_wanted(const std::vector<std::pair<int, int>>& layer_gate_up_down_types) {
    for (const auto& l : layer_gate_up_down_types)
        if (nv_kq_expert_type(l.first) || nv_kq_expert_type(l.second)) return true;
    return false;
}

std::vector<std::string> apply_nv_kq_default(int min_major, int min_minor, bool fused_here, bool say) {
    std::vector<std::string> set;
    for (const auto& kv : nv_kq_default_env(min_major, min_minor)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
        set.push_back(kv.first);
    }
    if (say && !set.empty())   // the engine passes say = false and prints the line after the expert layout is loaded, only for a set with K-quant experts (nv_kq_line_wanted)
        std::fprintf(stderr, "%s\n", nv_kq_default_line(fused_here).c_str());
    return set;
}

void apply_spec_adapt_default(int major, int minor) {
    const int cc = strata::cc_of(major, minor);
    const int mj = cc / 10, mn = cc % 10;
    // sm_86 only: the P100 (sm_60) gained 4-16% on JSON/code/chat/tool calls but lost 3% on the 4K agent transcript (5/5 pairs), so there it stays opt-in
    // Owner round 9 (2026-10-22): on the z440 A4000s the 5-pair A/B against 0.2.2 was 0.995 (code 0.996, json 1.019, tool 0.973,
    // agent 0.991) and the 3060 was length-confounded, so the earlier +9..17% did not reproduce: opt-in (STRATA_SPEC_ADAPT_SM86=1)
    // until a clean A/B shows it.
    const bool sm86 = mj == 8 && mn == 6;
    if (!sm86) return;
    if (const char* v = std::getenv("STRATA_SPEC_ADAPT_SM86"); v == nullptr || v[0] != '1') return;
    if (off("STRATA_SM86_PERF")) return;
    const std::pair<const char*, const char*> kv[2] = {{"STRATA_SPEC_ADAPT_EVERY", "2"}, {"STRATA_SPEC_ADAPT_WARM", "200"}};
    for (const auto& p : kv) {
        if (std::getenv(p.first) != nullptr) continue;
        setenv(p.first, p.second, 0);
    }
}

}  // namespace strata::core
