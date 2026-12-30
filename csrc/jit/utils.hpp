#pragma once

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace moonep::jit {

namespace fs = std::filesystem;

inline std::string env(const char* name, const std::string& fallback = {}) {
    const char* value = std::getenv(name);
    return value && *value ? value : fallback;
}

inline const fs::path& sdk_root() {
    // Ordinary kernels and OKI may first run in different working directories.
    static const auto root = fs::absolute(env("PPU_SDK", "/usr/local/PPU_SDK"));
    return root;
}

inline fs::path sdk_tool(const char* variable, const char* name) {
    const fs::path tool = env(variable, sdk_root() / "bin" / name);
    // Resolve paths before entering the build directory. Bare names use PATH.
    return tool.has_parent_path() ? fs::absolute(tool) : tool;
}

inline std::string read_file(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot read " + path.string());
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

inline void write_file(const fs::path& path, const std::string& content) {
    std::ofstream file(path, std::ios::binary);
    file.write(content.data(), content.size());
    file.close();
    if (!file) throw std::runtime_error("Cannot write " + path.string());
}

// Length-prefixed FNV-1a for reproducible cache keys across processes.
class Fingerprint {
    uint64_t value_ = 14695981039346656037ull;

public:
    void add(const std::string& data) {
        value_ = (value_ ^ data.size()) * 1099511628211ull;
        for (unsigned char byte : data) value_ = (value_ ^ byte) * 1099511628211ull;
    }

    std::string hex() const {
        std::ostringstream out;
        out << std::setfill('0') << std::setw(16) << std::hex << value_;
        return out.str();
    }
};

// Pass arguments verbatim. The compiler runs in the private build directory,
// with stdout and stderr sharing a file so verbose diagnostics cannot block it.
inline std::string run(std::vector<std::string> args, const fs::path& cwd = {}) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    std::unique_ptr<FILE, decltype(&std::fclose)> log(std::tmpfile(), &std::fclose);
    if (!log) throw std::system_error(errno, std::generic_category(), "tmpfile");

    posix_spawn_file_actions_t actions;
    int err = posix_spawn_file_actions_init(&actions);
    if (err) throw std::system_error(err, std::generic_category(), "posix_spawn_file_actions_init");
    if (!cwd.empty()) err = posix_spawn_file_actions_addchdir_np(&actions, cwd.c_str());
    if (!err) err = posix_spawn_file_actions_adddup2(&actions, fileno(log.get()), STDOUT_FILENO);
    if (!err) err = posix_spawn_file_actions_adddup2(&actions, fileno(log.get()), STDERR_FILENO);
    pid_t pid;
    if (!err) err = posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (err) throw std::system_error(err, std::generic_category(), args.front());

    int status;
    while (waitpid(pid, &status, 0) == -1)
        if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "waitpid");
    std::rewind(log.get());
    std::string output;
    char buffer[4096];
    while (auto n = std::fread(buffer, 1, sizeof(buffer), log.get())) output.append(buffer, n);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::ostringstream message;
        message << "MoonEP JIT failed running";
        for (const auto& arg : args) message << ' ' << std::quoted(arg);
        throw std::runtime_error(message.str() + "\n" + output);
    }
    return output;
}

}  // namespace moonep::jit
