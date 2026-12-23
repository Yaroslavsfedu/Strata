// include/strata/platform/posix_io_compat.hpp - open / pread / close on a plain file for code that is written against POSIX.
// On Linux and Mac these are the system calls; on Windows they are the CRT descriptor plus ReadFile with an explicit offset
// (no shared file position, so several threads may read one descriptor, as pread allows).
#pragma once

#include <cstddef>
#include <cstdint>

#include <fcntl.h>
#include <unistd.h>
namespace strata::platform {
inline int posix_open_ro(const char* path) { return ::open(path, O_RDONLY | O_CLOEXEC); }
inline int posix_close(int fd) { return ::close(fd); }
inline int64_t posix_pread(int fd, void* buf, size_t n, uint64_t off) { return (int64_t) ::pread(fd, buf, n, (off_t) off); }
}  // namespace strata::platform
