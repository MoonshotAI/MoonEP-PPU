// Standalone host checks, no PPU SDK required. From the repository root:
// mkdir -p build && c++ -std=c++17 tests/test_jit_host.cpp -o build/test_jit_host && build/test_jit_host
#include <cassert>

#include "../csrc/jit/cache.hpp"

using namespace moonep::jit;

void test_cache_lookup() {
    int builds = 0;
    auto lookup = [&] {
        return cached_binary("cache", "test", "digest", [&](const fs::path& dir) {
            ++builds;
            for (const auto* file : {"kernel.cu", "kernel.hgbin", "entry"}) write_file(dir / file, file);
        });
    };
    const auto dir = lookup();
    const auto entry = dir / "entry";

    // A symlink loop makes file_size fail even though the directory is accessible.
    fs::rename(entry, dir / "saved");
    fs::create_symlink("entry", entry);
    try {
        lookup();
        throw std::runtime_error("Expected a cache lookup error");
    } catch (const fs::filesystem_error& error) {
        assert(error.code() == std::errc::too_many_symbolic_link_levels);
        assert(error.path1() == entry);
    }
    fs::rename(dir / "saved", entry);
    lookup();
    assert(builds == 1);

    fs::remove(entry);
    lookup();
    assert(builds == 2);
    write_file(entry, "");
    lookup();
    assert(builds == 3 && read_file(entry) == "entry");
}

void test_tool_paths() {
    fs::create_directories("sdk/bin");
    fs::create_symlink("/bin/echo", "sdk/bin/hgcc");
    fs::create_symlink("/bin/echo", "sdk/bin/hgobjdump");
    fs::create_directory("build");
    ::setenv("PPU_SDK", "sdk", 1);
    ::setenv("MOONEP_JIT_HGCC_COMPILER", "./sdk/bin/hgcc", 1);
    ::unsetenv("MOONEP_JIT_OBJDUMP");

    const auto hgcc = sdk_tool("MOONEP_JIT_HGCC_COMPILER", "hgcc");
    const auto objdump = sdk_tool("MOONEP_JIT_OBJDUMP", "hgobjdump");
    assert(run({hgcc, "compile"}, "build") == "compile\n");
    assert(run({objdump, "inspect"}, "build") == "inspect\n");
    ::setenv("MOONEP_JIT_OBJDUMP", "hgobjdump", 1);
    assert(sdk_tool("MOONEP_JIT_OBJDUMP", "hgobjdump") == "hgobjdump");

    const auto sdk = fs::current_path() / "sdk";
    fs::current_path("build");
    assert(sdk_root() == sdk);
}

int main() {
    const auto cwd = fs::current_path();
    auto tmp = (fs::temp_directory_path() / "moonep-jit-XXXXXX").string();
    if (!::mkdtemp(tmp.data())) throw std::system_error(errno, std::generic_category(), "mkdtemp");
    fs::current_path(tmp);
    test_cache_lookup();
    test_tool_paths();
    fs::current_path(cwd);
    fs::remove_all(tmp);
}
