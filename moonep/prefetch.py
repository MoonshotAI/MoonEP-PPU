"""Owner-push expert weight and scale transfers on PPU using 1-CU OKI ICN DMA."""

from __future__ import annotations

import math
from itertools import pairwise

import torch

from . import _C


def prefetch_retile_nbytes(per_expert_nbytes: int) -> int:
    """Round the byte extent of one expert to the 128-byte OKI DMA alignment."""
    alignment = 128
    return (per_expert_nbytes + alignment - 1) // alignment * alignment


def retile_for_prefetch(t: torch.Tensor) -> torch.Tensor:
    """Return a 3-D [N, 128, per_expert // 128] uint8 view of a 128B-aligned expert tensor."""
    assert t.is_contiguous(), "retile_for_prefetch requires a contiguous tensor"
    n = int(t.shape[0])
    per_expert = math.prod(t.shape[1:]) * t.element_size()
    required = prefetch_retile_nbytes(per_expert)
    assert per_expert > 0 and per_expert == required, (
        f"retile_for_prefetch requires a positive multiple of 128 bytes per expert "
        f"(expected {required} bytes, got {per_expert})"
    )
    return t.view(torch.uint8).view(n, 128, per_expert // 128)


def _pair_disjoint(pairs):
    """Check output payloads against each other and all contiguous sources."""
    if len(pairs) <= 1:
        return True
    sources = [(t.data_ptr(), t.data_ptr() + t.nbytes) for t, _ in pairs]

    def disjoint(spans):
        spans.sort()
        return all(end <= start for (_, end), (start, _) in pairwise(spans)) and all(
            end <= src or stop <= begin
            for begin, end in spans
            for src, stop in sources
        )

    pools = [(p.data_ptr(), p.stride(0) * p.element_size(), p.nbytes // p.size(0), p.size(0))
             for _, p in pairs]
    # Independent allocations need only one interval per pool. In a combined
    # mapping the gaps between rank payloads may contain valid local weights.
    if disjoint([(base, base + (n - 1) * stride + size) for base, stride, size, n in pools]):
        return True
    return disjoint([(base + r * stride, base + r * stride + size)
                     for base, stride, size, n in pools for r in range(n)])


def launch_prefetch(
    local_weights: tuple[torch.Tensor, ...],
    prefetch_buffers: tuple[torch.Tensor, ...],
    experts_to_copy: torch.Tensor,
    *,
    rank: int,
    num_sms: int,
    meta_buf: torch.Tensor,
    meta_stride: int,
    barrier_off: int,
    grid_sync_bar: torch.Tensor,
    oki_queues: int,
    scales: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
    two_stage: torch.Tensor | None = None,
    sb_flag_off: int = 0,
    sb_flag_slots: int = 0,
) -> None:
    """Push expert rows after every rank has finished its previous pool reads.

    Order those reads before this call on each rank. Launches and graph replays
    sharing a Buffer's OKI queues must be stream ordered.
    """
    del grid_sync_bar  # The single-CTA kernel synchronizes ranks directly.
    if type(oki_queues) is not int or oki_queues <= 0:
        raise ValueError("oki_queues must be a positive queue handle from the owning Buffer")
    if len(local_weights) != 3 or len(prefetch_buffers) != 3:
        raise ValueError("prefetch requires three weights and three pools")
    if (
        experts_to_copy.dtype != torch.int32
        or not experts_to_copy.is_contiguous()
    ):
        raise ValueError("experts_to_copy must be contiguous int32 [R, epn]")
    if experts_to_copy.ndim != 2:
        raise ValueError("experts_to_copy must have rank 2")
    world_size, slots = (int(value) for value in experts_to_copy.shape)
    if two_stage is not None:
        if (
            two_stage.dtype != torch.int32
            or not two_stage.is_contiguous()
            or two_stage.numel() != world_size * slots
        ):
            raise ValueError("two_stage must be contiguous int32 [R * epn]")
        if sb_flag_slots <= 0:
            raise ValueError("two_stage prefetch requires a positive sb_flag_slots region")
    max_world = int(_C.OKI_MAX_WORLD_SIZE)
    if not 1 <= world_size <= max_world:
        raise ValueError(
            f"OKI prefetch requires 1 <= world_size <= {max_world}, got {world_size}"
        )
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} is outside world_size={world_size}")
    if type(num_sms) is not int or num_sms <= 0:
        raise ValueError(f"num_sms must be a positive int, got {num_sms}")
    min_meta_stride = int(barrier_off) + 3 + int(_C.OKI_FENCE_RESERVE_INT32)
    if int(meta_stride) < min_meta_stride:
        raise ValueError(
            f"meta_stride ({meta_stride}) must be at least {min_meta_stride} for OKI fence reserve"
        )

    pairs = list(zip(local_weights, prefetch_buffers, strict=True))
    pairs.extend(scales or ())
    max_projs = int(_C.OKI_MAX_PROJECTIONS)
    if len(pairs) > max_projs:
        raise ValueError(f"OKI prefetch supports at most {max_projs} projections, got {len(pairs)}")
    for idx, (local, pool) in enumerate(pairs):
        if not local.is_contiguous() or local.ndim < 2:
            raise ValueError("local experts must be contiguous with rank >= 2")
        if not 0 < local.shape[0] == local_weights[0].shape[0] <= slots:
            raise ValueError("local expert count must agree across projections and fit the slot count")
        if pool.dtype != local.dtype or pool.ndim != local.ndim + 1:
            raise ValueError(
                "prefetch pool rank or dtype does not match local experts"
            )
        if tuple(pool.shape[:2]) != (world_size, slots):
            raise ValueError("prefetch pool must have leading shape [R, epn]")
        if tuple(pool.shape[2:]) != tuple(local.shape[1:]):
            raise ValueError("prefetch pool row shape does not match local experts")
        if not pool[0].is_contiguous():
            raise ValueError("each rank's prefetch pool must be contiguous")
        if world_size > 1 and int(pool.stride(0)) < pool[0].numel():
            raise ValueError("prefetch pool rank payloads must not overlap")
        row_bytes = int(local.nbytes // local.size(0))
        if row_bytes <= 0 or row_bytes % 128 != 0:
            raise ValueError(
                f"projection {idx} per-expert physical size must be a positive multiple "
                f"of 128 bytes, got {row_bytes}"
            )
        if local.data_ptr() % 128 != 0:
            raise ValueError("local experts must be 128-byte aligned")
        if pool.data_ptr() % 128 != 0:
            raise ValueError("prefetch pool must be 128-byte aligned")
        if world_size > 1 and (int(pool.stride(0)) * pool.element_size()) % 128 != 0:
            raise ValueError("prefetch pool rank stride must be 128-byte aligned")

    if _pair_disjoint(pairs):
        batches = [pairs]
    else:
        # Preserve local ordering for aliases. The entry barrier makes every
        # peer use direct sends if any rank needs more than one batch.
        batches = []
        for start in range(0, len(pairs), 3):
            group = pairs[start:start + 3]
            if _pair_disjoint(group):
                batches.append(group)
            else:
                batches.extend((pair,) for pair in group)

    with torch.cuda.device(experts_to_copy.device):
        device_id = int(experts_to_copy.device.index)
        stream = int(torch.cuda.current_stream(device_id).cuda_stream)
        local_count = int(local_weights[0].size(0))
        for index, batch in enumerate(batches):
            sources, pools = zip(*batch, strict=True)
            _C.oki_prefetch_launch(
                device_id, stream, world_size, slots, rank, local_count,
                sources, pools,
                [int(p.stride(0) * p.element_size()) for p in pools],
                [int(t.nbytes // local_count) for t in sources],
                experts_to_copy, meta_buf, int(meta_stride), int(barrier_off),
                first_batch=index == 0,
                last_batch=index == len(batches) - 1,
                queue_handle=oki_queues,
                two_stage=two_stage,
                sb_flag_off_int32=int(sb_flag_off),
                sb_flag_slots_int32=int(sb_flag_slots),
            )
