#pragma once

#include <algorithm>
#include <map>
#include <mutex>
#include <utility>

#include "cache.hpp"
#include "device_runtime.hpp"
#include "kernel_runtime.hpp"

namespace moonep::jit {

struct Settings {
    fs::path include_dir;
    std::vector<std::string> extra_flags;
};

struct CompileOptions {
    // HGCC's -O3 sets host optimization. Set the device level explicitly
    // for the routing and transfer kernels, as in the original JIT.
    std::vector<std::string> flags{"--dopt=3"};
    fs::path device_library;
    std::vector<fs::path> extra_headers;
};

inline const CompileOptions kDefaultOptions{};

inline const Settings& settings(const Settings& initial = {}) {
    static const Settings value = initial;
    return value;
}

// Called once during package import. Defer toolchain and device queries until
// the first actual request outside graph capture.
inline void init(const std::string& include_dir, const std::vector<std::string>& extra_flags = {}) {
    const auto path = include_dir.empty() ? fs::path{} : fs::absolute(include_dir);
    const auto& current = settings({path, extra_flags});
    if (current.include_dir != path || current.extra_flags != extra_flags)
        throw std::runtime_error("MoonEP JIT already initialized with different settings");
}

inline std::string kernel_source(const std::string& header, const std::string& name,
                                 const std::vector<int64_t>& params) {
    constexpr auto identifiers = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
    if (header.empty() || header.find_first_not_of(identifiers) != std::string::npos ||
        name.empty() || name.find_first_not_of(identifiers) != std::string::npos)
        throw std::invalid_argument("Invalid MoonEP kernel header or name");

    std::string source = "#include <moonep/impls/" + header + ".cuh>\n";
    if (params.empty()) return source;  // OKI declares a non-template entry.
    source += "static void __instantiate_kernel() {\n"
              "    (void)reinterpret_cast<void*>(&moonep::" + name + "<";
    for (size_t i = 0; i < params.size(); ++i) {
        if (i) source += ", ";
        source += std::to_string(params[i]);
    }
    return source + ">);\n}\n";
}

inline std::string find_entry(const std::string& name, const std::string& symbols) {
    std::istringstream lines(symbols);
    std::string entry;
    for (std::string line; std::getline(lines, line);) {
        if (line.compare(0, 4, "Func") != 0) continue;
        std::istringstream fields(line);
        std::string symbol;
        while (fields >> symbol) {}
        if (symbol.find(name) == std::string::npos) continue;
        if (!entry.empty()) throw std::runtime_error("Multiple entries for " + name + " in " + symbols);
        entry = symbol;
    }
    if (entry.empty()) throw std::runtime_error("Missing entry for " + name + " in " + symbols);
    return entry;
}

class Compiler {
    const fs::path hgcc_ = sdk_tool("MOONEP_JIT_HGCC_COMPILER", "hgcc");
    const fs::path objdump_ = sdk_tool("MOONEP_JIT_OBJDUMP", "hgobjdump");
    fs::path root_;
    Fingerprint dependencies_;

public:
    Compiler() {
        const auto& include_dir = settings().include_dir;
        if (include_dir.empty()) throw std::runtime_error("MoonEP JIT has not been initialized");
        auto cache_dir = env("MOONEP_JIT_CACHE_DIR", "~/.cache/moonep-ppu");
        if (cache_dir.compare(0, 2, "~/") == 0) {
            auto home = env("HOME");
            if (home.empty()) throw std::runtime_error("Set HOME or MOONEP_JIT_CACHE_DIR for MoonEP JIT");
            cache_dir.replace(0, 1, home);
        }
        root_ = fs::absolute(cache_dir);
        dependencies_.add(hgcc_);
        dependencies_.add(run({hgcc_, "--version"}));
        // Source checkouts link to csrc, which also contains host code.
        // Fingerprint only the device headers that ship in the wheel.
        std::vector<fs::path> headers;
        for (const auto& file : fs::recursive_directory_iterator(
                 include_dir, fs::directory_options::follow_directory_symlink))
            if (file.path().extension() == ".cuh" && file.is_regular_file())
                headers.push_back(file.path());
        std::sort(headers.begin(), headers.end());
        for (const auto& header : headers) {
            dependencies_.add(header.lexically_relative(include_dir));
            dependencies_.add(read_file(header));
        }
    }

    fs::path build(int device, const std::string& name, const std::string& source,
                   const CompileOptions& options) const {
        const auto arch = arch_flag(device);
        const bool rdc = !options.device_library.empty();
        std::vector<std::string> command{"-std=c++20", arch, "-O3",
                                         "--expt-relaxed-constexpr", "--expt-extended-lambda"};
        command.insert(command.end(), options.flags.begin(), options.flags.end());
        const auto& extra = settings().extra_flags;
        command.insert(command.end(), extra.begin(), extra.end());
        command.insert(command.end(), {"kernel.cu", rdc ? "-dc" : "-hgbin",
                                       "-o", rdc ? "kernel.o" : "kernel.hgbin"});
        std::vector<std::string> link;
        if (rdc)
            link = {hgcc_, arch, "-dlink", "-hgbin", "kernel.o", options.device_library, "-o", "kernel.hgbin"};
        auto key = dependencies_;
        key.add(name);
        key.add(source);
        for (const auto& arg : command) key.add(arg);
        for (const auto& arg : link) key.add(arg);
        if (rdc) key.add(read_file(options.device_library));
        for (const auto& header : options.extra_headers) key.add(read_file(header));

        return cached_binary(root_, name, key.hex(), [&](const fs::path& dir) {
            write_file(dir / "kernel.cu", source);
            // The header contents identify the wheel across installation paths.
            command.insert(command.begin(), {hgcc_, "-I", settings().include_dir});
            run(std::move(command), dir);
            if (rdc) {
                run(link, dir);
                fs::remove(dir / "kernel.o");
            }
            const auto symbols = run({objdump_, "--list-elf", "kernel.hgbin"}, dir);
            write_file(dir / "entry", find_entry(name, symbols));
        });
    }
};

// A captured graph may replay a kernel long after the original launch. Never
// evict loaded modules, and never compile or load a disk hit during capture.
inline const KernelRuntime& get_kernel(int device, uintptr_t stream,
                                       const std::string& header, const std::string& name,
                                       const std::vector<int64_t>& params, const LaunchConfig& config,
                                       const CompileOptions& options = kDefaultOptions) {
    auto key = std::make_tuple(device, header, name, params, config.key(), options.flags, options.device_library);
    static std::map<decltype(key), KernelRuntime> runtimes;
    static std::mutex mutex;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (auto it = runtimes.find(key); it != runtimes.end()) return it->second;
    }
    require_warmup_outside_capture(stream, name);
    static const Compiler compiler;
    auto dir = compiler.build(device, name, kernel_source(header, name, params), options);
    auto entry = read_file(dir / "entry");
    std::lock_guard<std::mutex> lock(mutex);
    return runtimes.try_emplace(std::move(key), dir / "kernel.hgbin", entry, device, config).first->second;
}

}  // namespace moonep::jit
