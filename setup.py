"""Build the HGCC host extension. All PPU device code is JIT-compiled at runtime."""

import os
from pathlib import Path


BUILD_TARGET = os.environ.get("MOONEP_BUILD_TARGET", "ppu").strip().lower()
if BUILD_TARGET != "ppu":
    raise RuntimeError(
        "moonep-ppu only supports MOONEP_BUILD_TARGET='ppu', "
        f"got {BUILD_TARGET!r}"
    )

PPU_SDK = os.environ.get("PPU_SDK", "/usr/local/PPU_SDK")
hgcc = os.path.join(PPU_SDK, "bin", "hgcc")
os.environ["CC"] = hgcc
os.environ["CXX"] = hgcc
os.environ.setdefault("TORCH_DONT_CHECK_COMPILER_ABI", "1")

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CppExtension


cxx_flags = [
    "-O3",
    "-fno-strict-aliasing",
    "-Wno-psabi",
    # Keep local source and debug paths out of the host extension.
    "-Xcompiler=-g0",
    f"-Xcompiler=-ffile-prefix-map={Path(__file__).resolve().parent}=.",
]


class PpuBuildExtension(BuildExtension):
    def build_extensions(self):
        # Incremental builds may still have the old device library in build/lib.
        (Path(self.build_lib) / "moonep/libmoonep_oki.so").unlink(missing_ok=True)
        super().build_extensions()


extension = CppExtension(
    name="moonep._C",
    sources=["csrc/bindings.cpp", "csrc/impls/oki_prefetch.cpp"],
    include_dirs=[
        os.path.join(PPU_SDK, "include"),
        os.path.join(PPU_SDK, "targets", "x86_64-linux", "include"),
    ],
    library_dirs=[
        os.path.join(PPU_SDK, "lib"),
        os.path.join(PPU_SDK, "lib64"),
        os.path.join(PPU_SDK, "targets", "x86_64-linux", "lib"),
    ],
    libraries=["lt_oki", "hggc"],
    extra_compile_args={
        "cxx": cxx_flags + [
            "--forward-unknown-to-host-compiler",
            "-std=c++17",
        ],
    },
    extra_link_args=[
        "-Wl,--strip-debug",
        "--forward-unknown-to-host-compiler",
        "--forward-unknown-to-host-linker",
    ],
)

setup(
    name="moonep-ppu",
    version=os.environ.get("MOONEP_BUILD_VERSION", "0.0.1"),
    description="Expert-parallel routing and communication for PPU",
    python_requires=">=3.10",
    packages=find_packages(include=["moonep", "moonep.*"]),
    package_data={"moonep": ["include/moonep/common/*.cuh", "include/moonep/impls/*.cuh"]},
    install_requires=[],
    ext_modules=[extension],
    cmdclass={"build_ext": PpuBuildExtension.with_options(use_ninja=False)},
)
