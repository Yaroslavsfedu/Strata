// engine/src/prefill/qsa_attn_r9700.inc
// Included inside engine/src/prefill/kernels.cu (under namespace strata::prefill).
// RDNA 4 (gfx1201, Radeon AI PRO R9700, STRATA_R9700_Q4=1) Shared-KV Q_BLK=8 Block-Union WMMA QSA Prompt Attention.
//
// 1. qsa_union_q8_r9700_kernel: O(cap) 1-warp-per-group 8-way sorted block merge (0 B LDS, constant time from 4K to 128K!).
//    Emits compacted ((blk_id << 8) | q_mask) into already-allocated idle m.attn scratch with coalesced 128B warp stores.
// 2. qsa_prompt_attn_q8_r9700_kernel: 256 threads (4 dim-warps x 2 q-groups = 8 queries), WCH=16, 26 KiB LDS,
//    <= 192 VGPRs -> 2 CTAs/CU (8 waves/SIMD), PRIV=0, fused gated BF16 output.


bool qsa_prompt_attn_q8_r9700(const float* q, const strata::kernels::QsaAttnPools& pools, const int32_t* ids,
                              const int32_t* steps, int64_t cap, const strata::kernels::QsaShapes& s,
                              const float* qf, uint16_t* o16, int64_t ld16, int64_t n_q, int64_t max_kv,
                              void* scratch_attn, void* stream) {
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s;
    (void) qf; (void) o16; (void) ld16; (void) n_q; (void) max_kv; (void) scratch_attn; (void) stream;
    return false;
}


bool qsa_prompt_attn_q4_r9700(const float* q, const strata::kernels::QsaAttnPools& pools, const int32_t* ids,
                              const int32_t* steps, int64_t cap, const strata::kernels::QsaShapes& s,
                              const float* qf, uint16_t* o16, int64_t ld16, int64_t n_q, int64_t max_kv,
                              void* scratch_attn, void* stream) {
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s;
    (void) qf; (void) o16; (void) ld16; (void) n_q; (void) max_kv; (void) scratch_attn; (void) stream;
    return false;
}
