#pragma once

#include <fcntl.h>
#include <sys/file.h>

#include "utils.hpp"

namespace moonep::jit {

class FileDescriptor {
public:
    const int fd;

    FileDescriptor(const fs::path& path, int flags) : fd(::open(path.c_str(), flags | O_CLOEXEC, 0600)) {
        if (fd == -1) throw std::system_error(errno, std::generic_category(), path.string());
    }
    FileDescriptor(const FileDescriptor&) = delete;
    FileDescriptor& operator=(const FileDescriptor&) = delete;
    ~FileDescriptor() { ::close(fd); }
};

inline void sync_path(const fs::path& path) {
    FileDescriptor file(path, O_RDONLY);
    while (::fsync(file.fd) == -1)
        if (errno != EINTR) throw std::system_error(errno, std::generic_category(), path.string());
}

// Every rank sharing this directory sees a complete hgbin and matching entry
// together. The lock covers the second lookup, compilation and publication.
template <typename Build>
fs::path cached_binary(const fs::path& root, const std::string& name,
                       const std::string& digest, Build build) {
    const auto target = root / (name + "-" + digest);
    auto ready = [&](bool locked) {
        for (const auto* file : {"kernel.cu", "kernel.hgbin", "entry"}) {
            const auto path = target / file;
            std::error_code ec;
            const auto size = fs::file_size(path, ec);
            // Retry under the lock. Only a missing or empty file warrants
            // removing an entry that other ranks may already be reading.
            if (ec && locked && ec != std::errc::no_such_file_or_directory)
                throw fs::filesystem_error("file_size", path, ec);
            if (ec || size == 0) return false;
        }
        return true;
    };
    if (ready(/*locked=*/false)) return target;

    fs::create_directories(root);
    FileDescriptor lock(root / (digest + ".lock"), O_CREAT | O_RDWR);
    while (::flock(lock.fd, LOCK_EX) == -1)
        if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "flock");
    if (ready(/*locked=*/true)) return target;
    if (fs::exists(target)) fs::remove_all(target);

    std::string pattern = (root / ".build-XXXXXX").string();
    if (!::mkdtemp(pattern.data()))
        throw std::system_error(errno, std::generic_category(), "mkdtemp");
    fs::path tmp(pattern);
    try {
        build(tmp);
        for (const auto* file : {"kernel.cu", "kernel.hgbin", "entry"}) sync_path(tmp / file);
        sync_path(tmp);
        fs::rename(tmp, target);
        sync_path(root);
    } catch (...) {
        std::error_code ignored;
        fs::remove_all(tmp, ignored);
        throw;
    }
    return target;
}

}  // namespace moonep::jit
