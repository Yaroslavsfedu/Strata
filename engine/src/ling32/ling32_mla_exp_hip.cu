// src/ling32/ling32_mla_exp_hip.cu - EXPANDED-form MLA attention for prefill chunks on AMD (HIP, WMMA 16x16x16 f16; gfx11 and gfx12).
//
// The same function as the CUDA kernel of L32-CUDA (ling32_mla_exp.cu, branch f-ling32-mla), written from its design note for the AMD WMMA fragments:
//   * per chunk and MLA layer the latent cache rows of the whole key range are projected, slab by slab, into per-head keys K_nope = c . wk_b^T (128 wide) and values V = c . wv_b^T (128 wide);
//     the 64 rope values of a key (k_pe) are shared by the heads; scores are 192 deep (128 + 64), values 128 wide: 2 x (192 + 128) flops per (query, key, head) instead of 2 x (576 + 512);
//   * every product of two fp32 numbers is the three-term fp16 split (x = hi + lo / 2048, hi = fp16(x), lo = fp16((x - hi) 2048): a b = hi hi + (hi lo + lo hi) / 2048, fp32 accumulate),
//     the BF16 projection weights are converted once to fp16 x 256 (exact), so a projection term has two products (c_hi W, c_lo W / 2048);
//   * softmax, scale, running sums, the rescale and the accumulation across tiles and slabs are fp32.
// AMD differences: a WMMA fragment is a 16-row tile of one operand with k contiguous per lane (ling32_dev.cuh: wmma_load), the accumulator element i of a lane is row wmma_row_of(i, lane) and
// column lane % 16 (gfx12: 8 (lane / 16) + i, gfx11: 2 i + lane / 16).  So scores S = Q K^T put the 16 keys of an n-tile in the 16 lanes of a half-wave and a softmax row reduction is a xor-shuffle
// over 16 lanes; P goes through a small per-wave LDS tile into the A fragment of P V; V is stored TRANSPOSED ([head][v][key]) by the projection, so its B fragment is 16 contiguous keys of one v.
// Q is split once per chunk into fp16 hi / lo planes in the workspace (the fragments are re-read per tile; the registers of gfx11 do not hold 24 of them).
//
// Workspace (mla_exph_workspace_bytes): K hi / lo [H][S][192] fp16, Vt hi / lo [H][128][S] fp16, Q hi / lo [Nmax][H][192] fp16, O [Nmax][H][128] f32, ML [Nmax][H][2] f32.
#include "ling32_kernels.hpp"

