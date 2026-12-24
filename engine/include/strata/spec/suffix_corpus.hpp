// include/strata/spec/suffix_corpus.hpp - the Tier-2 suffix corpus: past sessions' token histories on disk.
//
// A session's SuffixDrafter starts empty and forgets everything when the process exits, so a server that
// answers the same kind of request every day re-learns the same continuations from scratch each morning.
// This module is the disk half of the fix: one append-only file of token records, written when a session
// ends and seeded into the drafter before the next session's first prompt.  Seeding replays the records
// through SuffixDrafter::append, the same call a live session makes, so the tables come out exactly as if
// those tokens had been typed today.  A draft is only ever a proposal the model verifies token by token,
// so no record here can change what a temperature-0 session answers - only how quickly it gets there.
//
// Format v1, little-endian: an 8-byte magic "STRASC1\0", then records of [uint64 token count][int32
// tokens...].  Readers stop at the first record they cannot fully read and keep what came before it: the
// file is a cache, never a checkpoint, and a torn tail costs proposals, never correctness.
//
// Everything here is opt-in through STRATA_SUFFIX_CORPUS (the file's path).  Unset, no function touches
// the disk and the engine behaves exactly as it did before this module existed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::spec {

/// STRATA_SUFFIX_CORPUS: the file's path.  True when the variable names a non-empty path.
bool corpus_path_from_env(std::string& path);

/// STRATA_SUFFIX_CORPUS_MAX_TOKENS: the seed budget in tokens; default 32768, clamped to [0, 1<<20].
/// The file is trimmed to the budget on write (oldest whole records first; the newest record is never
/// dropped even when it alone passes the budget).
size_t corpus_token_budget();

/// Appends one record to `path` and rewrites the file within the budget.  Returns the tokens in the file
/// afterwards, or 0 when nothing was written (no path, empty tokens, unwritable file).
uint64_t corpus_append_record(const std::string& path, const int32_t* tokens, size_t n, size_t token_budget);

/// Reads records from `path` into `out` (which is cleared first) until the budget is reached.  Returns the
/// tokens read; 0 for a missing file, a bad magic or an empty corpus.  A torn or malformed tail is kept
/// out of `out` and noted on stderr once - the records before it still load.
size_t corpus_load_into(const std::string& path, std::vector<int32_t>& out, size_t max_tokens);

}  // namespace strata::spec