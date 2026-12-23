// STRATA_R9700_Q4 (gfx1201, RDNA 4, wave32): Custom 128x128 BK=64 swizzled FP16/BF16 WMMA Dense GEMM.
// Computes Y[T, ldy] = beta * Y[T, ldy] + X[T, ldx] @ W[N, K]^T (FP32 accumulation, deterministic K order).
// Geometry: 256 threads (8 waves = 4 M-waves x 2 N-waves), each wave computes 2x4 = 8 16x16 tiles (32x64).
// LDS: sA[128][64] (16,384 B) + sB[128][64] (16,384 B) = 32,768 B exact -> 2 CTAs/CU, 0 bank conflicts!
// Software-pipelined global->reg loads overlapped with 32 WMMAs/stage + 2D L2-grouped CTA swizzle.

