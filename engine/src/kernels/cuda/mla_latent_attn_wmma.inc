// mla_latent_attn_wmma.inc - AMD WMMA decode / verify kernel of mla_latent_attn.cu (included inside its anonymous namespace; compiled for gfx11 and gfx12 only).
//
// Cache: type kF16x2, one fp32 value x per cache element stored as two fp16 numbers, hi = fp16(x), lo = fp16((x - hi) * 2048), in two planes of one row:
//   row = [hi[576] | lo[576]] halves (2304 B, the bytes of an fp32 row), 512 latent values then 64 rope values.  Nothing is converted in the kernel.
// Precision: a product is  hi_a hi_b + (hi_a lo_b + lo_a hi_b) / 2048  (the lo * lo term, ~2^-22 relative, is dropped), three WMMA 16x16x16 f16 -> f32 per product, the cross terms in a
// second accumulator that is added with the exact factor 1/2048: the arithmetic of the CUDA tensor-core split path (mla_latent_attn_tc.inc), fp32-class accuracy.
//
// One block = one query token x 16 heads, 8 waves of 32.  Dense visibility only (n_kv of the token), key tiles of 16 slots, split-K chunks as in the other kernels.
//   scores   S^T[16 keys x 16 heads] = C[16 x 576] . Q^T: A = the key tile (rows = keys, k = dims, from LDS), B = the query (columns = heads, hi / lo fragments in registers).  Wave w owns the
//            k-steps w, w + 8, ... (4 or 5 of the 36), its partial sums go to LDS and are added in a fixed order (waves 0 .. 7).
//   softmax  thread (head tid / 16, key tid % 16), online, as in the other kernels; P is written as fp16 hi / lo.
//   PV       O[16 heads x 512] += P[16 x 16 keys] . C: A = P (rows = heads, k = keys), B = the key tile read against its layout (k = 16 keys of one dim, strided LDS reads);
//            wave w owns the 64 dims [64 w, 64 w + 64).  Both accumulators are rescaled with the online-softmax correction every tile.
// Fragment layouts (see ling32_dev.cuh): gfx11 A / B fragments are 16 halves per lane (lane l = row / column l % 16, lanes 16..31 repeat 0..15), accumulator element i of lane l is
// (row 2 i + l / 16, column l % 16); gfx12: 8 halves per lane (lane l = row / column l % 16, k = 8 (l / 16) .. +7), accumulator element i is (row 8 (l / 16) + i, column l % 16).

constexpr int kMwCS = kW + 8;   // smem row stride of a key tile plane (halves): 584 = 8 mod 32 words
constexpr int kMwPS = 24;       // smem row stride of P (halves)

constexpr size_t mw_smem_bytes() {
    return static_cast<size_t>(2) * 16 * kMwCS * 2 + 8 * 16 * 16 * 4 + static_cast<size_t>(2) * 16 * kMwPS * 2 + (16 + 32) * 4 + 64;
}

__global__ void mla_wmma_kernel(const DevArgs) {}
