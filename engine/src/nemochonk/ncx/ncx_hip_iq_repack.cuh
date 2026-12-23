// ncx_hip_iq_repack.cuh - Cleanroom Lossless AMD Wave32 VRAM-Headroom IQ* -> R4 Repacker (ncx/hip-multiarch).
// Included by ncx_kernels.cu on HIP after ncx_iq_codec.cuh (inside namespace ncx).
//
// Repacks slow ALU/LUT-bound GGUF IQ* matrices (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) into a
// 16-byte-aligned 144 B / 256-weight HipR4Block with sequential per-lane (lo4, hi4) nibble layout:
//   - 100% mathematically lossless (exact FP32 d_super + exact integer subblock scales, 0 requantization error)
//   - 1 coalesced 128-byte Wave32 load per superblock (1 uint32_t per lane)
//   - ZERO LUT loads, ZERO unaligned loads, ZERO selector bit-spreading before __builtin_amdgcn_perm (v_perm_b32)!
//   - Works identically across RDNA4 (gfx120x), RDNA3/3.5 (gfx11xx), and RDNA2 (gfx103x) with 0 VGPR spills.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
