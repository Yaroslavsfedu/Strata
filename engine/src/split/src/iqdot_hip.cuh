// src/iqdot_hip.cuh - HIP decode dots of IQ3_S, IQ3_XXS and IQ2_S weights against Q8_1 activations (split engine, AMD multi-GPU).
//
// Written from the packet spec (phaseA-tests/clean/P2-INTERFACES.md 2.13) and FORMAT-SPEC Part II sections 15 and 16.  Replaces iqdot_hip.cuh.
//
// One call returns the partial dot of ONE sub-block (32 weights, s = iqs / 2) with bq8_1[s]:
//     result = ((float) d_w * (float) d_a) * (float) sumi
// d_w the weight block's half scale, d_a the low half of bq8_1[s].ds, sumi an int built from P, the exact integer sum over the 32 elements
// of (grid value x sign) x q_i, with the sub-block scale applied IN INTEGERS (C truncating division; this is the bit contract):
//     IQ3_S    sumi = P * (1 + 2 * nibble)
//     IQ3_XXS  sumi = (ls * P + P / 2) / 2                      ls = the sub-block word >> 28
//     IQ2_S    sumi = (P0 * ls0 + P1 * ls1 + (P0 + P1) / 2) / 4  P0 elements 0..15, P1 elements 16..31
//
// Signs: the four (or eight) sign bits of a run are spread to one byte each, and a grid byte g (never 0: the grids hold 1..62) becomes
// -g by (g ^ 0xFF) + 1, so the signed grid word is (g ^ m) + u with u = 0x01 in the bytes to negate and m = 0xFF there: no compare, no
// per-byte subtract, no carry between bytes.  The products then run through qd_dp4a.
#pragma once

