// strata/platform/io_priority.hpp - #4733.  On Windows a process starts with the disk (I/O) priority of the program that
// started it.  An engine started from a low-priority launcher (a Task Scheduler task, a service, a terminal that an IDE or a
// coding agent runs at low priority) therefore reads its model at Low I/O priority, even when its CPU priority is Normal:
// the reporter measured PLE direct reads about 15x slower, cold prompt reads 3-5x slower and decode 14% slower on the same
// drive, with the drive blamed ("--ple-io direct measures slow here").  restore_normal_io_priority() used to put the process
// back to Normal when it started lower, and said so in one plain line.  Raising from Low to Normal needs no privilege.
// The Windows backend is gone from this tree (Linux x86-64 + NVIDIA CUDA only): on Linux the process I/O priority is the
// caller's and nothing needs restoring, so this header is an inline no-op that keeps the old signature.
#pragma once

#include <cstdio>

namespace strata::platform {

/// No-op: nothing to restore on Linux.  Returns -1 ("nothing changed"), as the old implementation did outside Windows.
inline int restore_normal_io_priority(std::FILE* log = stderr) {
    (void)log;
    return -1;
}

}  // namespace strata::platform
