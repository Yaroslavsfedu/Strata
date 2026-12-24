// include/strata/core/basin_kv.hpp - the BasinKV retention policy: a hard VRAM budget for the KV working set.
//
// Long contexts do not fit a small card's KV arena, and the engine's streamed plan keeps a fixed window resident
// (STRATA_KV_RESIDENT_MIN) however much VRAM the experts and the graph have left.  BasinKV - the donor engines'
// sparse-KV idea, restated here for our plan resolver - turns that window into a budget: a byte figure the resident
// cells may not exceed, spent first on the two regions every long-context run needs (the attention-sink prefix and
// the recent sliding window) and then, block by block, on the most valuable older blocks.  Value is a per-block
// score where the engine has one (the QSA indexer's), and recency - blocks nearer the frontier - where it does not;
// both are deterministic, so the same inputs always keep the same cells.
//
// This module is the policy only: it decides which cells stay, and never touches memory.  The plan resolver turns
// the cell count into pages; eviction, streaming and the prefetch of a non-resident block's bytes are the KV
// machinery's, unchanged.  Nothing here runs unless STRATA_BASINKV=1: with the variable unset the engine keeps
// exactly the window it kept before, bit for bit.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {
namespace basin_kv {

/// STRATA_BASINKV: set and not "0".  Read once per process.
bool enabled();

/// STRATA_BASINKV_BUDGET_MIB: the resident KV budget in mebibytes (default 128).  Read once per process.
uint64_t budget_bytes();

/// STRATA_BASINKV_SINK: attention-sink prefix cells, always resident (default 64).  Read once per process.
int64_t sink_cells();

/// STRATA_BASINKV_WINDOW: recent sliding-window cells, always resident (default 2048).  Read once per process.
int64_t window_cells();

/// STRATA_BASINKV_BLOCK: scoring block granularity in cells (default 16, the donor's).  Read once per process.
int64_t block_cells();

/// One retention decision.  `keep[i]` is 1 when cell i stays in VRAM; the rest stream like any cold cell.
struct Plan {
    std::vector<uint8_t> keep;   ///< one flag per cell, n_cells of them
    int64_t n_cells = 0;
    int64_t resident_cells = 0;  ///< popcount(keep)
    uint64_t resident_bytes = 0; ///< resident_cells * bytes_per_cell
    bool clamped = false;        ///< the budget could not hold sink + window: those win, the budget is exceeded
};

/// The retention plan for `n_cells` cells at `bytes_per_cell` each under `budget` bytes.
///
/// The sink prefix and the recent window are marked first and never evicted; the budget's remainder is spent on
/// whole scoring blocks of `block_cells` cells, ranked by `scores` descending where given (null: recency - the
/// blocks nearest the frontier first), ties broken toward the frontier.  A block is taken only when it fits the
/// remaining budget whole and touches no already-kept cell.  `bytes_per_cell` of 0 means "cells are free": the
/// plan keeps everything.  Deterministic: same inputs, same keep[].
Plan plan(int64_t n_cells, uint64_t bytes_per_cell, uint64_t budget, const float* scores, int64_t n_blocks);

/// The resident-cell count the plan resolver should use: the budget expressed in cells, capped by n_cells.  This
/// is the hard cap - the sink/window floor is informational (a budget below them is exceeded, as plan() reports
/// with clamped).  n_cells <= 0 answers 0.
int64_t resident_cells(int64_t n_cells, uint64_t bytes_per_cell);

}  // namespace basin_kv
}  // namespace strata::core