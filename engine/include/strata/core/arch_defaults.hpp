// include/strata/core/arch_defaults.hpp - the request-stack and GDN-stack defaults the engine applies to itself at start.
//
// What was here for the AMD integrated and discrete parts (the gfx1151 / gfx103x / gfx12 tables, the KFD and page-cache
// rules, the Windows launcher rules) went with the HIP builds they were measured on.  What stays is the engine's own
// Linux CUDA behaviour: the exact parallel-request stack for a managed start with 2 or more batch slots, and the GDN
// prompt-scan defaults.  A switch the user set (to anything) is never overridden; each keeps =0 as its off switch.
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace strata::core {

/// The exact parallel-request stack (checkpoint pool, device slot copies, one-launch slot windows) for Linux CUDA with
/// 2 or more batch slots: what serve/server.py's PARALLEL_STACK_ENV set for a managed start, now the engine's own so a
/// plain start is the same.  QUAL-PAR: bit-exact against the plain slots (greedy identity at c=1, first-token KL 0).
/// `piped_mtp` (STRATA_PIPED_MTP asked for) leaves STRATA_BATCH_SELF_COMMIT out: PIPED_MTP does not run with it, so the
/// default would turn off what was asked for (#6160).  Empty when `linux_cuda` is false or below 2 slots.
std::vector<std::pair<std::string, std::string>> parallel_default_env_cuda(bool linux_cuda, int batch_slots, bool piped_mtp = false);

/// Sets `parallel_default_env_cuda` in this process's environment where the user has not set the variable; returns the
/// names it set.  Call once, before any engine code reads its switches.
std::vector<std::string> apply_parallel_defaults_cuda(bool linux_cuda, int batch_slots, bool piped_mtp = false);

/// Sets STRATA_BATCH_SELF_COMMIT to the stack's value where the user has not set it: for the start that left it out for
/// STRATA_PIPED_MTP and then found PIPED_MTP cannot run (#6160).  Before the verifiers read it (Verifier::init_slots).
void apply_self_commit_default();

/// The tensor-core GDN prompt scan and the one-pass conv (QUAL-GDN, l620: prompt +4.4% at 4K, +5.5% at 16K, +5.7% at
/// 32K; first-token KL mean 0.0019, max 0.0125; owner yes 2026-11-07): STRATA_GDN_TC=1 and STRATA_GDN_CONVL2=2 on
/// Linux CUDA.  The engine still gates the scan at run time (compute capability 8 or more, one SM per value head,
/// shared memory) and falls back to the old kernels.  Empty when `linux_cuda` is false.  Silent.
std::vector<std::pair<std::string, std::string>> gdn_default_env_cuda(bool linux_cuda);
std::vector<std::string> apply_gdn_defaults_cuda(bool linux_cuda);

}  // namespace strata::core
