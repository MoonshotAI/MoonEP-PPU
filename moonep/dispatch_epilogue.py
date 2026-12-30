"""Expand duplicate rows in the local PPU communication shard."""

from __future__ import annotations

import torch

from ._jit import launch
from .comm_plan import MoonEPCommPlan


def _validate_epilogue_plan(
    ctx: dict, plan: MoonEPCommPlan, device: torch.device
) -> None:
    NvS = int(ctx["NvS"])
    assert isinstance(plan, MoonEPCommPlan)
    assert plan.NvS == NvS

    def check(tensor, name, shape):
        assert tensor.dtype == torch.int32 and tensor.is_contiguous(), (
            f"{name} must be contiguous int32"
        )
        assert tuple(tensor.shape) == shape, (
            f"{name} must be shape {shape}, got {tuple(tensor.shape)}"
        )
        assert tensor.device == device, f"{name} must be on {device}"

    check(plan.dup_groups, "dup_groups", (NvS, 3))
    check(plan.dup_loffs, "dup_loffs", (NvS,))
    check(plan.dup_counts, "dup_counts", (2,))


def launch_dispatch_epilogue(ctx: dict, plan: MoonEPCommPlan) -> None:
    """Use the compact group prefix from fresh dispatch or a saved plan."""
    NvS, H = ctx["NvS"], ctx["H"]
    hidden = ctx["hidden_buf_local"]
    assert hidden.dtype == torch.bfloat16 and hidden.is_contiguous(), (
        "hidden_buf_local must be contiguous bf16"
    )
    assert tuple(hidden.shape) == (NvS, H), (
        f"hidden_buf_local must be shape ({NvS}, {H}), got {tuple(hidden.shape)}"
    )
    _validate_epilogue_plan(ctx, plan, hidden.device)
    if ctx["K"] == 1:
        return
    bulk = H % 64 == 0 and hidden.data_ptr() % 128 == 0
    max_sms = ctx.get("max_sms") or torch.cuda.get_device_properties(hidden.device).multi_processor_count
    num_sms = ctx.get("num_sms_dedup", max_sms)
    mult = 2
    bpm = 0 if num_sms >= max_sms else mult
    with torch.cuda.device(hidden.device):
        launch(
            "dispatch_epilogue_impl",
            (H, bulk),
            (hidden, plan.dup_groups, plan.dup_loffs, plan.dup_counts),
            blocks=num_sms * mult,
            bpm=bpm,
            threads=512,
            cooperative=False,
            unconstrained=True,
            header="dispatch_epilogue",
        )
