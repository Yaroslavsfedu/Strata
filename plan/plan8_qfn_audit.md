# Wave-4 commit-1 audit: Pro-Strata's "QFN prefill" against our tree

Date: 2026-12-24.  Sources: `refs/Pro-Strata` commits `51c0419` (v0.1.01 QFN prefill
overhaul), `8d414e8` (QFN 2K+ prefill optimizations), `b694fbb`; our `engine/src/prefill/`,
`engine/src/kernels/cuda/qsa_prompt_attn.cu`, `engine/src/core/verify.cpp`, `engine/src/core/nv_defaults.cpp`.

"QFN" in Pro-Strata is Qwen3.8-Flash-Next - the same model family our compiled geometry is
built for (H=2560, FF=640, NE=512), and Pro-Strata is a sibling fork of this tree.  The audit
asked what of their prefill work is NOT already here, item by item:

| Pro-Strata item | Our tree | Verdict |
|---|---|---|
| INT8 tensor-core QSA prompt attention on sm_80+ (`STRATA_PROMPT_ATTN_IMMA=1`, on by default since their 0.2.7) | `qsa_prompt_attn.cu` v3 int8 kernel + `qsa_prompt_attn_parity.cpp`; `prompt_attn_imma_default()` in `sm86_series.hpp`, ON by default since our 0.2.7 | **already here** |
| Fused int8 small-prompt path (`STRATA_PF_FUSED*`, `kFusedDiskStreamMin=2048`, skip unrouted SSD experts) | the `STRATA_PF_FUSED*` family in `nv_defaults.cpp` (+ its default test) | **already here** |
| Cache-bias routing with a disk-streaming crossover (`STRATA_PF_ROUTE_PRIOR`, `kFusedBiasedStreamMin`) | `STRATA_ROUTE_PRIOR` residency-biased routing in `verify.cpp` (`route_prior.cu`), off unless asked, small-card default | **already here** (same idea, our own threshold) |
| `cp.async`-pipelined FP16 prompt attention (`f16v2`, warp-local, 2 blocks/SM) | `qsa_prompt_attn.cu` has its own v2/v3 lineages with cp.async pipelining; the kernel names and tile shapes differ | **shaped differently**; porting their tile scheme is a kernel rewrite, not an adaptation |
| INT8 TC Q4_0 prompt kernel `q4v3` (3-limb 24-bit fixed point) | not present; our v3 is int8-KV INT8-TC, verified by our own parity test | **missing** - a kernel variant, owner-hardware work |
| Direct MoE scatter-accumulate (`moe_init_bo_shared`, `direct_bo`, atomicAdd) eliminating the per-slot `m.Dm` buffer (1.56-3.12 GiB at 16K-32K) | `m.Dm` is allocated as ours stands (`prefill.cpp:3184`) | **missing** - the one item with real memory value for a 16 GB laptop, but it restructures the combine pass of a ten-thousand-line file; not shippable blind |
| Adaptive sub-batched GDN/QSA/HC execution (`STRATA_PF_ATTN_SUB`), single-chunk 32K auto-prefill (`STRATA_PREFILL_AUTO_32K`) | not present under those names; we have `STRATA_PREFILL_PIPE*`, `STRATA_PREFILL_RING`, `STRATA_PREFILL_STREAM_AHEAD` | **missing** - kernel-schedule work |
| Persistent LendBackup, `STRATA_AUTO_RAM_BUDGET` (2->5 GiB auto-expansion) | `STRATA_RAM_ADAPT_QUEUE`, `STRATA_RTX30_LAZY_HEADROOM_MIB` cover the same ground differently | **different mechanism**; auto-expansion on a 16 GB box sharing RAM with a live 25 GB server is a foot-gun, declined |
| Windows WDDM VidMm demotion guard, GTT pinning guard | Windows/APU-only | **not applicable** (Linux, discrete card) |

## What this wave therefore ships

Nothing in `engine/src/prefill/` changes: the honest finding is that the bulk of the QFN work
is already in this tree under our own names, and the three genuinely missing pieces (the Dm
buffer's elimination, sub-batched execution, the q4v3-style kernel variant) are each kernel
surgery whose verification needs the sm_86 card this workspace does not run on.  They are
recorded here as the follow-up candidates they are, in the order of their value to a 6 GB
laptop: Dm elimination first (gigabytes of buffers at long prompts), sub-batching second,
kernel variants last.

A prefill change that could not be measured on the hardware that decides whether it is
correct is not a change; it is a hazard with a commit message.  The tree keeps its bits.
