// include/strata/core/kv_park.hpp - cold KV pages parked on NVMe: the chunk store behind STRATA_KV_NVME_DIR.
//
// A long session's KV lives in VRAM and, once it spills, in host RAM - and on a laptop with
// sixteen gigabytes shared with everything else, that host tier is the one that runs out
// first.  The donor engines answer with a disk tier under the KV pool; this is the same
// idea in our terms: whole chunks of KV bytes (a page range, a slot's cells, a snapshot's
// layers - the caller decides what a "page" is) written to one file each under a directory
// the environment names, read back whole when the session returns (the warmup), and dropped
// when the conversation ends.
//
// The format is deliberately small and fail-closed: an eight-byte magic, the payload's byte
// count, a CRC-32 of the payload, four reserved bytes, then the bytes.  A read verifies the
// CRC and refuses a mismatch instead of handing back short or corrupted KV - KV that decodes
// to wrong attention is worse than KV that errors.  Writes go to a temporary file and are
// renamed, so a crash mid-write leaves the previous chunk (or nothing) and never a half one.
//
// Nothing here runs unless STRATA_KV_NVME_DIR names a directory; with the variable unset the
// engine touches no disk and keeps exactly the tiers it had.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {
namespace kv_park {

/// STRATA_KV_NVME_DIR: the park directory.  True when it names a non-empty path.
bool dir_from_env(std::string& dir);

/// The CRC-32 (IEEE 802.3, reflected) of `data` - the checksum the format stores and every
/// read verifies.  Exposed so the test can check it against the standard's check value.
uint32_t crc32(const void* data, size_t n);

/// Writes `bytes` from `data` as chunk `id` under `dir`, atomically (temporary file, then
/// rename).  `id` is a single path component: letters, digits, '.', '_' and '-'.  Returns
/// false when the write cannot be completed; the previous chunk, if any, is untouched.
bool park_put(const std::string& dir, const std::string& id, const void* data, size_t bytes);

/// Reads chunk `id` into `out` (at most `cap` bytes; `got` receives the chunk's size).  A
/// CRC mismatch, a short buffer, a missing or malformed chunk all return false - `got` is 0
/// and `out` is untouched in every failure, so a caller never sees half a chunk.
bool park_get(const std::string& dir, const std::string& id, void* out, size_t cap, size_t& got);

/// The warmup: chunk `id` read whole into `buf` (which is cleared first).  Same fail-closed
/// rules as park_get.  This is what a returning session calls before its KV is touched again.
bool park_warm(const std::string& dir, const std::string& id, std::vector<uint8_t>& buf);

/// Removes chunk `id`.  True when a chunk was removed, false when there was nothing there
/// (or `id` is not a legal name) - dropping what was never parked is not an error to report.
bool park_drop(const std::string& dir, const std::string& id);

/// The chunk's stored size without reading its payload (header only), or false when the
/// chunk is missing or malformed.  For the tier's bookkeeping, never for correctness.
bool park_size(const std::string& dir, const std::string& id, size_t& bytes);

}  // namespace kv_park
}  // namespace strata::core