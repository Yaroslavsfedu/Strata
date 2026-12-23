// ncx_hip_iq.cuh - Cleanroom AMD HIP Wave32 DP4A/v_perm_b32/DPP/INT8-WMMA GGUF IQ* / Q4_K / Q8_0 / R4 Kernels.
// Included by ncx_kernels.cu on HIP after ncx_hip_iq_repack.cuh and ncx_expert_grouped.inc (inside namespace ncx).
//
// Features:
//   1. Template-specialized zero-spill dec8_i8<CODE> across all 9 GGUF IQ/K/Q8 codecs + 5 lossless R4 codecs:
//      - Uses __builtin_amdgcn_perm (v_perm_b32), 3-instr sign negation, __popc parity signs (zero ksigns LUT),
//        and native __dp4a (v_dot4_i32_iu8 on RDNA3/3.5/4, v_dot4_i32_i8 on RDNA2).
//   2. Per-32-element symmetric int8 activation quantization (2-shuffle subblock max, exact subblock alignment).
//   3. Multi-token LDS-staged trunk GEMV (k_gemv_iq_hip<CODE, MT, RW, ACT, OutT>):
//      - Decodes every superblock ONCE across M=1..8 tokens & RW=2 rows/warp; 100% bit-exact M=1 == M=2..8!
//   4. Single-pair & Deduplicated T=2..8 verify routed expert kernels (k_expert_iq_w1/w2 + dedup):
//      - Fuses act_relu2 + per-32 int8 quantize into W1 epilogue (stored in existing sc.h, 0 extra VRAM!).
//      - Bit-exact between single-pair and dedup (1..4 pairs/expert) -> 100% lossless DMTP-5 parity!
//   5. Grouped Prefill (T >= 32):
//      - RDNA4 (gfx120x) & RDNA3/3.5 (gfx11xx): Native Wave32 INT8 WMMA 16x16x16 bucketed grouped experts.
//      - RDNA2 (gfx103x): Zero-spill Wave32 sdot4 8-token grouped experts.
//   6. Fast superblock-parallel R4 -> BF16/F32 decoder (k_decode_r4_mat) for M > 8 trunk prefill.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
