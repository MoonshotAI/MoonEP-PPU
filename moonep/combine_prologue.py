"""In-place primary-row reduction on the local PPU communication shard."""

from __future__ import annotations

import torch

from ._jit import launch
from .comm_plan import MoonEPCommPlan


def launch_combine_prologue(ctx: dict, plan: MoonEPCommPlan) -> None:
    """Fold duplicates into their primary in the order recorded by dispatch."""
    if ctx["K"] == 1:
        return
    H = ctx["H"]
    hidden = ctx["hidden_buf_local"]
    assert hidden.dtype == torch.bfloat16 and hidden.is_contiguous()
    assert tuple(hidden.shape) == (ctx["NvS"], H)
    assert plan.NvS == ctx["NvS"]
    assert plan.dup_groups.device == plan.dup_loffs.device == plan.dup_counts.device == hidden.device
    bulk = H % 64 == 0 and hidden.data_ptr() % 128 == 0
    max_sms = ctx.get("max_sms") or torch.cuda.get_device_properties(hidden.device).multi_processor_count
    num_sms = ctx.get("num_sms_dedup", max_sms)
    mult = 4
    bpm = 0 if num_sms >= max_sms else mult
    with torch.cuda.device(hidden.device):
        launch(
            "combine_prologue_impl",
            (H, bulk),
            (hidden, plan.dup_groups, plan.dup_loffs, plan.dup_counts),
            blocks=num_sms * mult,
            threads=384,
            bpm=bpm,
            unconstrained=True,
            header="combine_prologue",
        )
