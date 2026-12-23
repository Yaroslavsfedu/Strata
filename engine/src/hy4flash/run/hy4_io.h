// hy4_io.h - sequential, unbuffered 4 KiB-aligned file reads for the 62 GB .strata (Windows ReadFile NO_BUFFERING, POSIX pread fallback)
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>

#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

namespace hy4 {

class AlignedFile {
public:
    ~AlignedFile() { close(); }
    bool open(const std::string& path, bool unbuffered = true) {
        direct_ = false;
        fadv_dontneed_ = false;
        if (unbuffered) {
#ifdef O_DIRECT
            fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (fd_ >= 0) direct_ = true;
#endif
        }
        if (fd_ < 0) {
            fd_ = ::open(path.c_str(), O_RDONLY);
            if (fd_ < 0) return false;
            if (unbuffered) fadv_dontneed_ = true;
        }
        size_ = (uint64_t)lseek(fd_, 0, SEEK_END);
        return true;
    }
    void close() {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }
    uint64_t size() const { return size_; }
    // off and n must be multiples of 4096 when unbuffered (n is clipped at EOF by the OS); dst must be 4096-aligned. Returns bytes read.
    size_t read_at(uint64_t off, void* dst, size_t n) const {
        size_t got = 0;
        while (got < n) {
            ssize_t r = pread(fd_, (char*)dst + got, n - got, (off_t)(off + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (r == 0) break;
            got += (size_t)r;
        }
#if defined(POSIX_FADV_DONTNEED)
        if (fadv_dontneed_ && got > 0) posix_fadvise(fd_, (off_t)off, (off_t)got, POSIX_FADV_DONTNEED);
#endif
        return got;
    }

private:
    uint64_t size_ = 0;
    int fd_ = -1;
    bool direct_ = false;
    bool fadv_dontneed_ = false;
};

}  // namespace hy4
