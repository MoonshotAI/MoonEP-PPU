"""Gather expert outputs from the peer-mapped PPU buffer."""

from __future__ import annotations

import torch

from ._jit import launch
from .sync import launch_inter_rank_sync


def launch_combine(
    ctx: dict,
    output_sh: torch.Tensor,
    dst: torch.Tensor,
    output_sk: torch.Tensor | None = None,
) -> None:
    """Sum primary routes in top-k order and optionally gather every route weight."""
    S, H, K = ctx["S"], ctx["H"], ctx["K"]
    assert output_sh.dtype == torch.bfloat16 and output_sh.is_contiguous(), (
        "hidden_sh must be contiguous bf16"
    )
    assert tuple(output_sh.shape) == (S, H), (
        f"hidden_sh must be shape [S={S}, H={H}], got {tuple(output_sh.shape)}"
    )
    assert dst.dtype == torch.int32 and dst.is_contiguous(), (
        "dst must be contiguous int32"
    )
    assert tuple(dst.shape) == (S * K,), (
        f"dst must be shape [{S * K}], got {tuple(dst.shape)}"
    )
    hidden = ctx["hidden_buf"]
    meta = ctx["meta_buf"]
    assert dst.device == output_sh.device == hidden.device == meta.device
    if output_sk is not None:
        assert output_sk.dtype == torch.float32 and output_sk.is_contiguous(), (
            "output_sk must be contiguous fp32"
        )
        assert tuple(output_sk.shape) == (S, K), (
            f"output_sk must be shape [S={S}, K={K}], got {tuple(output_sk.shape)}"
        )
        assert output_sk.device == output_sh.device
    if not 0 < K <= 32:
        raise ValueError("PPU combine requires 1 <= K <= 32")

    # The remote unit needs a warp-uniform address. Misaligned slices and
    # irregular row strides use ordinary loads without rounding up the read.
    bulk = H % 64 == 0 and (hidden.data_ptr() | output_sh.data_ptr()) % 128 == 0
    R = int(ctx["R"])
    meta_chunk_padded = int(ctx["meta_chunk_padded"])
    with_weights = output_sk is not None
    # Group multiple 512 B stripes per warp when the max remote fan-out is <= 3
    # and H >= 1536 (stripes >= 6) so ping-pong double buffering overlaps ICN RTT
    # across stripes. For H <= 1024 or larger fan-outs, 2-stripe windows maximize
    # warp concurrency and HBM burst length without 1-iteration bubble stalls.
    if bulk and H >= 1536 and H % 512 == 0 and S >= 64 and 0 < min(R - 1, K) <= 3:
        stripes = H // 256
        half = stripes // 2
        group_stripes = half if (half % 2 == 0 and half >= 4) else stripes
    else:
        group_stripes = 2

    with torch.cuda.device(output_sh.device):
        # Publish all ranks' staged rows and in-place duplicate sums. Keeping
        # this barrier separate lets the gather use several CTAs per SM.
        launch_inter_rank_sync(ctx)
        launch(
            "combine_impl",
            (H, group_stripes, with_weights, bulk),
            (
                output_sh, output_sk, hidden, meta, dst, S, K, ctx["NvS"],
                int(ctx["NvS_padded"]), meta_chunk_padded,
                ctx["rank"], ctx["WEIGHTS_OFF"],
            ),
            blocks=ctx["num_sms"] * 4,
            threads=512,
            bpm=4,
            header="combine",
        )
