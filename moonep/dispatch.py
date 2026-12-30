"""Launch the PPU dispatch and duplicate-map builder on the current stream."""

from __future__ import annotations

import torch

from ._jit import launch
from .comm_plan import MoonEPCommPlan


def _validate_dispatch_plan(
    ctx: dict, plan: MoonEPCommPlan, device: torch.device
) -> None:
    S = int(ctx["S"])
    K = int(ctx["K"])
    R = int(ctx["R"])
    epn = int(ctx["E"]) // R
    NvS = int(ctx["NvS"])
    assert isinstance(plan, MoonEPCommPlan)
    plan._check_token_layout(ctx)

    def check(tensor, name, shape):
        assert tensor.dtype == torch.int32 and tensor.is_contiguous(), (
            f"{name} must be contiguous int32"
        )
        assert tuple(tensor.shape) == shape, (
            f"{name} must be shape {shape}, got {tuple(tensor.shape)}"
        )
        assert tensor.device == device, f"{name} must be on {device}"

    check(plan.dst, "dst", (S * K,))
    check(plan.zero_fill_ranges, "zero_fill_ranges", (2 * epn, 2))
    check(plan.dup_groups, "dup_groups", (NvS, 3))
    check(plan.dup_loffs, "dup_loffs", (NvS,))
    check(plan.dup_counts, "dup_counts", (2,))


def launch_dispatch(
    ctx: dict,
    hidden_sh: torch.Tensor,
    route_weights_sk: torch.Tensor | None,
    plan: MoonEPCommPlan,
    *,
    build_dedup_map: bool = True,
) -> None:
    """Scatter primary rows and all weights, then publish them to the EP group."""
    S, H, K = ctx["S"], ctx["H"], ctx["K"]
    assert hidden_sh.dtype == torch.bfloat16, "hidden_sh must be bf16"
    assert hidden_sh.is_cuda and hidden_sh.device == ctx["hidden_buf"].device, (
        "hidden_sh must be on the buffer device"
    )
    assert tuple(hidden_sh.shape) == (S, H), (
        f"hidden_sh must be shape [S={S}, H={H}], got {tuple(hidden_sh.shape)}"
    )
    _validate_dispatch_plan(ctx, plan, hidden_sh.device)
    if route_weights_sk is not None:
        assert route_weights_sk.dtype == torch.float32, "route_weights_sk must be fp32"
        assert tuple(route_weights_sk.shape) == (S, K), (
            f"route_weights_sk must be shape [S={S}, K={K}], "
            f"got {tuple(route_weights_sk.shape)}"
        )
        assert route_weights_sk.device == hidden_sh.device

    blocks = ctx["num_sms"]
    R = int(ctx["R"])
    meta_chunk_padded = int(ctx["meta_chunk_padded"])
    with torch.cuda.device(hidden_sh.device):
        # Raw kernel pointers expose storage, including the unnegated values of
        # lazy views such as z.conj().imag. Materialize them on the launch stream.
        hidden_sh = hidden_sh.resolve_neg()
        if route_weights_sk is not None:
            route_weights_sk = route_weights_sk.resolve_neg()

        # A contiguous slice may start at an unaligned storage offset. Only use
        # warp bulk copies when every source and destination row is 128 B aligned.
        hs, hc = hidden_sh.stride()
        ws, wc = route_weights_sk.stride() if route_weights_sk is not None else (0, 0)
        bulk = H % 64 == 0 and hc == 1 and hs % 64 == 0 and hidden_sh.data_ptr() % 128 == 0

        # A full 1024-thread block keeps concurrent TX, metadata, and zero-fill
        # warps active. Short sequences use 512 threads to avoid idle warps.
        threads = 1024 if bulk and S >= 512 else 512
        nvs_align = int(ctx["DISPATCH_INBOX_NVS_ALIGN"])
        launch(
            "dispatch_impl",
            (
                H, R, S, K, plan.zero_fill_ranges.size(0),
                ctx["NvS"], ctx["NvS_padded"], meta_chunk_padded,
                blocks, threads, route_weights_sk is not None, bool(build_dedup_map),
                hs, hc, ws, wc, bulk,
            ),
            (
                hidden_sh, ctx["hidden_buf"], route_weights_sk, plan.dst,
                ctx["meta_buf"], plan.zero_fill_ranges, ctx["grid_sync_bar"],
                plan.dup_groups, plan.dup_loffs, plan.dup_counts,
                ctx["rank"], ctx["WEIGHTS_OFF"], ctx["BARRIER_OFF"],
                ctx["DISPATCH_META_CTRL_OFF"], ctx["DISPATCH_INBOX_OFF"], nvs_align,
                ctx["dispatch_wt_items"], ctx["dispatch_dd_grps"],
                ctx["dispatch_dd_loffs"],
            ),
            blocks=blocks,
            threads=threads,
            cooperative=True,
            header="dispatch",
        )
