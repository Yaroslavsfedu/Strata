// Strata. The gfx11/gfx12 WMMA fragments one warp's 16x16x16 tile is fed and read through (the expert kernels'
// mx_set_wmma_kernel and the attention kernel's matrix-core path share this form).  Each lane gives its row's (or
// column's) 16 values of a k-step - on gfx12 its half of them - and holds 8 of the 16x16 results: row set_wmma_row(i, hi),
// column lane % 16.
#pragma once
#include <cstdint>
