"""Pass the calling PyTorch device and stream to the C++ PPU JIT."""

import os
from pathlib import Path
import shlex

import torch

from . import _C


# Register paths for both template kernels and OKI. Compilation is lazy.
_C.init_jit(str(Path(__file__).resolve().parent / "include"), shlex.split(os.getenv("MOONEP_JIT_EXTRA_FLAGS", "")))


def launch(name, params, args, *, header, blocks, threads, smem=0, bpm=1, cooperative=False, unconstrained=False):
    """Launch a single specialization. Pointer and scalar arguments follow its C++ signature."""
    device = next(x for x in args if isinstance(x, torch.Tensor)).get_device()
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device).cuda_stream
        _C.jit_launch(
            header, name, params, tuple(args), device, stream,
            blocks, threads, smem, bpm, cooperative, unconstrained,
        )
