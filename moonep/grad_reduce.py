"""PPU expert-gradient reductions over ICN-mapped replica slots."""

from __future__ import annotations

from itertools import pairwise

import torch

from . import _C
from ._jit import launch
from .sync import launch_inter_rank_sync

SB_SCHED_WORDS = _C.GRAD_REDUCE_SCHED_WORDS


def _exec_blocks(num_sms: int) -> int:
    return num_sms * 4 if num_sms % 8 == 0 else num_sms


def _supports_sb(world_size: int, slots: int, matrix: int, num_sms: int, sb_flag_slots: int) -> bool:
    """Check SB geometry shared by the launcher and the communication estimator."""
    return (
        2 <= world_size <= 64
        and world_size * slots <= 4096
        and slots <= 1024
        and 128 <= matrix <= (1 << 30)
        and matrix % 128 == 0
        and 3 * world_size * _exec_blocks(num_sms) <= sb_flag_slots < (1 << 31)
    )


def _validate_pair(local_expert_grads, reduce_buffers, world_size, slots):
    if local_expert_grads.dtype != torch.float32 or not local_expert_grads.is_contiguous():
        raise ValueError("local_expert_grads must be contiguous fp32 [epn,H,H']")
    if reduce_buffers.dtype != torch.float32:
        raise ValueError("reduce_buffers must be fp32 [R,epn,H,H']")
    if local_expert_grads.ndim != 3:
        raise ValueError("local_expert_grads must have rank 3")
    if reduce_buffers.ndim != 4:
        raise ValueError("reduce_buffers must have rank 4")
    local, h, hp = local_expert_grads.shape
    if tuple(reduce_buffers.shape[:2]) != (world_size, slots):
        raise ValueError("reduce_buffers and experts_to_copy disagree on [R,epn]")
    if tuple(reduce_buffers.shape[2:]) != (h, hp):
        raise ValueError("reduce_buffers and local_expert_grads row shapes differ")
    if not 0 < local <= slots:
        raise ValueError(f"local expert count must fit the plan slot count, got {local} and {slots}")
    if not reduce_buffers[0].is_contiguous():
        raise ValueError("each rank's reduce buffer must be contiguous")
    rank_stride = reduce_buffers.stride(0)
    if world_size > 1 and rank_stride < reduce_buffers[0].numel():
        raise ValueError("reduce-buffer rank payloads must not overlap")
    row_bytes = h * hp * 4
    if row_bytes <= 0 or row_bytes % 128 != 0:
        raise ValueError(
            f"gradient expert projection physical size must be a positive multiple of 128 bytes, got {row_bytes}"
        )
    if local_expert_grads.data_ptr() % 128 != 0:
        raise ValueError("local expert grads must be 128-byte aligned")
    if reduce_buffers.data_ptr() % 128 != 0:
        raise ValueError("reduce buffers must be 128-byte aligned")
    if world_size > 1 and rank_stride * 4 % 128 != 0:
        raise ValueError("reduce buffer rank stride must be 128-byte aligned")
    return local, h * hp


def _projection_args(pairs):
    """Both reduction kernels take three (grad, pool, rank stride) triples."""
    args = []
    for grad, pool in pairs:
        args.extend((grad, pool, pool.stride(0)))
    args.extend((None, None, 0) * (3 - len(pairs)))
    return args


def launch_grad_reduces(
    local_grads: tuple[torch.Tensor, ...],
    reduce_buffers: tuple[torch.Tensor, ...],
    experts_to_copy: torch.Tensor,
    rank: int,
    num_sms: int,
    meta_buf: torch.Tensor,
    meta_stride: int,
    barrier_off: int,
    grid_sync_bar: torch.Tensor,
    *,
    two_stage: torch.Tensor | None = None,
    sb_flag_off: int = 0,
    sb_flag_slots: int = 0,
    sched_buf: torch.Tensor | None = None,
) -> None:
    """Pull one or three gradients, drain peer readers once and clear used slots.

    All ranks must agree on the plan, two_stage, SM budget and flag region.
    meta_buf is contiguous int32 storage on the plan device. Strides, offsets
    and sizes are in int32 elements. Each rank needs three barrier words and,
    for SB, a fixed, initially zeroed flag region disjoint from the barrier.
    Order calls sharing metadata or an explicit sched_buf on the device.
    """
    del grid_sync_bar  # Kept for signature compatibility; rank sync does not use grid_sync_bar.
    count = len(local_grads)
    if count not in (1, 3) or len(reduce_buffers) != count:
        raise ValueError("expected one or three gradient and reduce-buffer pairs")
    if experts_to_copy.numel() == 0:
        return
    if experts_to_copy.dtype != torch.int32 or not experts_to_copy.is_contiguous():
        raise ValueError("experts_to_copy must be contiguous int32 [R,B]")
    if experts_to_copy.ndim != 2:
        raise ValueError("experts_to_copy must have rank 2")
    world_size, slots = experts_to_copy.shape
    threads = 512
    # FullGradRows stores zero-based peer, slot and local expert IDs as uint16.
    if world_size > (1 << 16) or slots > (1 << 16):
        raise ValueError(
            f"grad_reduce supports at most 65536 ranks and 65536 slots per rank, got {world_size} and {slots}"
        )
    # collect_batch advances its int32 cursor by a full CTA even on the last partial tile.
    if world_size * slots > (1 << 31) - threads:
        raise ValueError("grad_reduce plan rounded up to a full tile exceeds int32 indexing")
    rank = int(rank)
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} is outside world_size={world_size}")
    if not isinstance(num_sms, int) or num_sms <= 0:
        raise ValueError(f"num_sms must be a positive int, got {num_sms}")

    if two_stage is not None:
        if (
            two_stage.dtype != torch.int32
            or not two_stage.is_contiguous()
            or two_stage.numel() != world_size * slots
        ):
            raise ValueError("two_stage must be contiguous int32 [R * epn]")
        if type(sb_flag_off) is not int or type(sb_flag_slots) is not int:
            raise ValueError("sb_flag_off and sb_flag_slots must be integers")

    layouts = [_validate_pair(g, p, world_size, slots) for g, p in zip(local_grads, reduce_buffers, strict=True)]
    if len(set(layouts)) != 1:
        raise ValueError("gradient projections must agree on local expert count and matrix size")
    local_count, matrix = layouts[0]

    if (
        not isinstance(meta_buf, torch.Tensor)
        or meta_buf.dtype != torch.int32
        or not meta_buf.is_contiguous()
        or meta_buf.device != experts_to_copy.device
    ):
        raise ValueError(f"meta_buf must be contiguous int32 on {experts_to_copy.device}")
    if type(meta_stride) is not int or not 0 < meta_stride < (1 << 63):
        raise ValueError("meta_stride must be a positive int64")
    if type(barrier_off) is not int or not 0 <= barrier_off < (1 << 31) or barrier_off + 3 > meta_stride:
        raise ValueError("barrier_off must be a nonnegative int32 with three words inside meta_stride")

    exec_blocks = _exec_blocks(num_sms)
    exec_bpm = exec_blocks // num_sms
    barrier_end = barrier_off + 3
    flag_end = sb_flag_off + sb_flag_slots if two_stage is not None else 0
    use_sb = (
        two_stage is not None
        and _supports_sb(world_size, slots, matrix, num_sms, sb_flag_slots)
        and 0 <= sb_flag_off < (1 << 31)
        and flag_end <= meta_stride
        and (barrier_end <= sb_flag_off or flag_end <= barrier_off)
    )
    # Only the direct path passes the stride to inter_rank_sync_impl as int32.
    if not use_sb and meta_stride >= (1 << 31):
        raise ValueError("meta_stride must fit int32 for direct gradient reduction")
    # The SB plan uses the end of the flag region even for an empty schedule.
    # The last shard needs no trailing padding beyond the regions we access.
    end = max(barrier_end, flag_end) if use_sb else barrier_end
    required = (world_size - 1) * meta_stride + end
    if meta_buf.numel() < required:
        raise ValueError(f"meta_buf needs at least {required} int32 elements, got {meta_buf.numel()}")

    if use_sb:
        if sched_buf is not None:
            if (
                sched_buf.dtype != torch.int32
                or not sched_buf.is_contiguous()
                or sched_buf.numel() < SB_SCHED_WORDS
                or sched_buf.device != experts_to_copy.device
                or sched_buf.data_ptr() % 16  # SbExecOp uses 16-byte vector stores.
            ):
                raise ValueError(
                    f"sched_buf must be 16-byte aligned, contiguous int32 on {experts_to_copy.device} "
                    f"with at least {SB_SCHED_WORDS} elements"
                )
        else:
            # Plan and exec run on the allocation stream. During capture the
            # graph's memory pool owns this storage throughout replay.
            sched_buf = torch.empty(SB_SCHED_WORDS, dtype=torch.int32, device=experts_to_copy.device)

    pairs = tuple(zip(local_grads, reduce_buffers, strict=True))
    spans = sorted((g.data_ptr(), g.data_ptr() + g.nbytes) for g in local_grads)
    overlapping = any(end > start for (_, end), (start, _) in pairwise(spans))
    # Unified dispatch: when use_sb is True, grad_reduce_sb_plan_impl +
    # grad_reduce_sb_exec_impl handle both direct-only (two_stage == 0) and
    # hybrid SB+direct plans and fuse the exit rank barrier into exec's epilogue.
    if use_sb:
        launch(
            "grad_reduce_sb_plan_impl", (world_size, slots, matrix, count, threads),
            (
                experts_to_copy, two_stage, sched_buf,
                meta_buf, int(meta_stride),
                int(sb_flag_off), int(sb_flag_slots), int(exec_blocks),
                int(barrier_off), rank, local_count,
            ),
            blocks=1, threads=threads, bpm=1, header="grad_reduce",
        )
        exec_args = _projection_args(pairs)
        exec_args.extend((sched_buf, meta_buf, int(meta_stride), rank))
        # Overlapping local_grads on this rank: run Phase 0 identically to peers
        # (keeping fused proj==3 signals lockstep), then serialize Phase 1/2
        # writes per projection (0, 1, 2) with the fused exit barrier on pass 4.
        for exec_filter in ((1, 2, 3, 4) if overlapping else (0,)):
            launch(
                "grad_reduce_sb_exec_impl",
                (world_size, slots, matrix, count, threads, exec_filter),
                exec_args,
                blocks=exec_blocks, threads=threads, bpm=exec_bpm, header="grad_reduce",
            )
    else:
        # Only serialize overlapping outputs on this rank. All ranks still
        # perform exactly one publication barrier and a single slot clear.
        batches = ((pair,) for pair in pairs) if overlapping else (pairs,)
        for batch in batches:
            args = _projection_args(batch)
            args.extend((experts_to_copy, rank, local_count))
            launch(
                "grad_reduce_impl", (world_size, slots, matrix, len(batch), threads), args,
                blocks=exec_blocks, threads=threads, bpm=exec_bpm, header="grad_reduce",
            )

        # Same-stream kernel boundaries finish every read before signalling peers.
        # A full-residency grid barrier would be unsafe with several CTAs per SM.
        launch_inter_rank_sync({
            "R": world_size,
            "meta_buf": meta_buf,
            "meta_chunk_padded": meta_stride,
            "BARRIER_OFF": barrier_off,
            "rank": rank,
        })

    local_views = tuple(pool[rank] for pool in reduce_buffers) + (None,) * (3 - count)
    max_sms = torch.cuda.get_device_properties(reduce_buffers[0].device).multi_processor_count
    # Use full-GPU HBM bandwidth for post-barrier local slot clearing, capped
    # so warps stay populated on smaller tensors.
    warps = threads // 32
    total_quads = (matrix // 512) * count if matrix % 128 == 0 else ((matrix // 4) * count + 31) // 32
    max_clear_blocks = max(num_sms, max_sms * 2)
    clear_blocks = min(max_clear_blocks, max(num_sms, (total_quads + warps - 1) // warps))
    launch(
        "grad_reduce_clear_impl", (slots, matrix, count), (*local_views, experts_to_copy, rank),
        blocks=clear_blocks, threads=threads, bpm=0, unconstrained=True, header="grad_reduce",
    )


def launch_grad_reduce(
    local_expert_grads: torch.Tensor,
    reduce_buffers: torch.Tensor,
    experts_to_copy: torch.Tensor,
    rank: int,
    num_sms: int,
    meta_buf: torch.Tensor,
    meta_stride: int,
    barrier_off: int,
    grid_sync_bar: torch.Tensor,
    *,
    two_stage: torch.Tensor | None = None,
    sb_flag_off: int = 0,
    sb_flag_slots: int = 0,
    sched_buf: torch.Tensor | None = None,
) -> None:
    """Single-projection entry point used by kernel tests and benchmarks."""
    launch_grad_reduces(
        (local_expert_grads,), (reduce_buffers,), experts_to_copy, rank,
        num_sms, meta_buf, meta_stride, barrier_off, grid_sync_bar,
        two_stage=two_stage, sb_flag_off=sb_flag_off, sb_flag_slots=sb_flag_slots,
        sched_buf=sched_buf,
    )
