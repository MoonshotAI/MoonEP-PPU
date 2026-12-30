"""
Remote expert prefetch correctness test.

Run with:
    torchrun --nproc_per_node=8 -m pytest -s tests/test_prefetch.py

Coverage axes:
  - shapes: single tile, multi tile, rectangular tiles,
    5376x4096 (>2^31-element local expert offsets at local ids >= 98).
  - plans: hand-picked (holes, duplicates, self/remote slots, multiple
    owners), empty, asymmetric send/receive, random multi-seed.
  - transfers: local SM copies and remote OKI DMA, including split rows.
  - fused inputs: three independent weight pools and optional three scale
    pools share one launch.
  - lifecycle: collective completion and repeated launches on one Buffer.
"""


import time

import pytest
import torch
import torch.distributed as dist

from moonep import Buffer, ExpertSpec, _C
from moonep.buffer import (
    create_icn_dist_tensor,
    pad_to_granularity,
)
from moonep.prefetch import _pair_disjoint, launch_prefetch
from tests.kernel_test_utils import local_device_index


# Synthetic hidden and intermediate sizes for packed MXFP4 projections.
PACKED_HIDDEN, PACKED_INTERMEDIATE = 5376, 2048


def _random_experts(epn, num_slots, seed):
    """Random local ids with ~40% holes and possible duplicates."""
    g = torch.Generator()
    g.manual_seed(seed)
    live = torch.rand(num_slots, generator=g) < 0.6
    ids = torch.randint(0, epn, (num_slots,), generator=g, dtype=torch.int32)
    return torch.where(live, ids, torch.full_like(ids, -1)).tolist()


# Contain both aligned cases and rank padding cases without enlarging epn.
CASES = [
    {
        "name": "single_tile_one_buffer",
        "epn": 64,  # 2 MiB bf16 rank chunk at 128x128.
        "H": 128,
        "Hp": 128,
        "num_sms": 1,
        "owner_offset": 1,
        "experts": lambda epn: [epn - 1],
    },
    {
        "name": "multi_tile_with_unused_slot",
        "epn": 16,  # 2 MiB bf16 rank chunk at 256x256.
        "H": 256,
        "Hp": 256,
        "num_sms": 8,
        "owner_offset": 1,
        "pattern": "self_remote",
        "experts": lambda epn: [0, epn - 1, epn // 2, -1],
    },
    {
        "name": "rectangular_wide_tiles_duplicates",
        "epn": 32,  # 6 MiB bf16 rank chunk at 256x384.
        "H": 256,
        "Hp": 384,
        "num_sms": 16,
        "owner_offset": 2,
        "pattern": "multiple_owners",
        "experts": lambda epn: [epn - 1, 0, epn // 2, epn // 2, -1],
    },
    {
        "name": "more_sms_than_tiles",
        "epn": 16,
        "H": 512,
        "Hp": 128,
        "num_sms": 32,
        "owner_offset": 3,
        "pattern": "asymmetric",
        "experts": lambda epn: [epn - 1, 1, -1],
    },
    # Empty plans still join both rank barriers and leave every sentinel intact.
    {
        "name": "empty_plan",
        "epn": 64,  # 2 MiB bf16 rank chunk at 128x128.
        "H": 128,
        "Hp": 128,
        "num_sms": 8,
        "owner_offset": 1,
        "repeats": 2,
        "experts": lambda epn: [-1, -1, -1, -1],
    },
    # Repeated pushes reuse queue sequences and wrap the barrier phase.
    {
        "name": "pipeline_wraparound",
        "epn": 16,
        "H": 512,
        "Hp": 384,
        "num_sms": 2,
        "owner_offset": 1,
        "repeats": 3,
        "experts": lambda epn: [3, epn - 1, 3, 0, epn // 2, epn - 1, 7, 1],
    },
    # Large expert shape where local_expert * H * Hp crosses 2^31
    # elements (local ids >= 98 at 5376x4096). Catches 32-bit offset
    # arithmetic in the source and destination addresses.
    {
        "name": "i64_offset_5376x4096",
        "epn": 104,
        "H": 5376,
        "Hp": 4096,
        "num_sms": 32,
        "owner_offset": 1,
        "experts": lambda epn: [epn - 1, 98, -1],
    },
    # ---- Quantized experts -------------------------------------------------
    {
        "name": "mxfp4_packed_gate_up",
        "epn": 8,
        "H": 2 * PACKED_INTERMEDIATE,
        "Hp": PACKED_HIDDEN // 2,
        "num_sms": 32,
        "owner_offset": 1,
        "dtype": torch.uint8,
        "experts": lambda epn: [epn - 1, 0, -1],
    },
    {
        "name": "mxfp4_packed_down",
        "epn": 8,
        "H": PACKED_HIDDEN,
        "Hp": PACKED_INTERMEDIATE // 2,
        "num_sms": 32,
        "owner_offset": 2,
        "pattern": "multiple_owners",
        "dtype": torch.uint8,
        "experts": lambda epn: [1, epn - 1, 1, -1],
    },
    # ue8m0 block scales, re-tiled. Hp=4096 pads the scale extent so an epn=8
    # rank chunk is VMM-granularity aligned.
    {
        "name": "mxfp4_sf_gate_up_retiled",
        "epn": 8,
        "H": 128,
        "Hp": 4096,  # 4 MiB uint8 rank chunk at epn=8.
        "num_sms": 16,
        "owner_offset": 1,
        "dtype": torch.uint8,
        "scales": True,
        "experts": lambda epn: [epn - 1, 2, 2, -1],
    },
    {
        "name": "mxfp4_sf_down_retiled",
        "epn": 8,
        "H": 128,
        "Hp": 4096,  # 4 MiB uint8 rank chunk at epn=8.
        "num_sms": 16,
        "owner_offset": 3,
        "dtype": torch.uint8,
        "scales": True,
        "experts": lambda epn: [0, epn - 1, -1],
    },
    # Random plans (holes, duplicates, uneven coverage) with 16 active slots.
    {
        "name": "random_plan_s1",
        "epn": 32,
        "H": 256,
        "Hp": 128,
        "num_sms": 16,
        "owner_offset": 2,
        "experts": lambda epn: _random_experts(epn, 16, seed=1),
    },
    {
        "name": "random_plan_s2",
        "epn": 32,
        "H": 256,
        "Hp": 128,
        "num_sms": 16,
        "owner_offset": 1,
        "experts": lambda epn: _random_experts(epn, 16, seed=2),
    },
    {
        "name": "random_plan_s3",
        "epn": 32,
        "H": 256,
        "Hp": 128,
        "num_sms": 16,
        "owner_offset": 3,
        "experts": lambda epn: _random_experts(epn, 16, seed=3),
    },
    {
        "name": "strided_small_epn",
        "epn": 3,
        "H": 128,
        "Hp": 128,
        "num_sms": 1,
        "owner_offset": 1,
        "experts": lambda epn: [2, 0, -1],
    },
    {
        "name": "strided_non_row_aligned_mixed_pools",
        "epn": 3,
        "H": 384,
        "Hp": 640,
        "num_sms": 2,
        "owner_offset": 1,
        "pattern": "multiple_owners",
        "mixed_strides": True,
        "offset_bytes": 128,
        "repeats": 3,
        "experts": lambda epn: [2, 0, 2],
    },
    {
        "name": "strided_same_shape_different_stride",
        "epn": 3,
        "H": 384,
        "Hp": 640,
        "num_sms": 2,
        "owner_offset": 1,
        "extra_rank_pages": 1,
        "experts": lambda epn: [2, 0, -1],
    },
    {
        "name": "strided_empty_plan",
        "epn": 3,
        "H": 128,
        "Hp": 128,
        "num_sms": 8,
        "owner_offset": 1,
        "repeats": 2,
        "experts": lambda epn: [-1, -1, -1],
    },
    {
        "name": "strided_epn1",
        "epn": 1,
        "H": 128,
        "Hp": 128,
        "num_sms": 1,
        "owner_offset": 1,
        "repeats": 2,
        "experts": lambda epn: [0],
    },
    {
        "name": "strided_weights_fp32_scales",
        "epn": 3,
        "H": 256,
        "Hp": 256,
        "num_sms": 2,
        "owner_offset": 1,
        "pattern": "multiple_owners",
        "dtype": torch.uint8,
        "scales": True,
        "scale_dtype": torch.float32,
        "scale_shape": (64, 64),
        "mixed_strides": True,
        "offset_bytes": 128,
        "repeats": 3,
        "experts": lambda epn: [2, 0, -1],
    },
]


def _fill_random(shape, dtype, gen):
    if dtype.is_floating_point:
        return torch.randn(shape, dtype=dtype, device="cuda", generator=gen)
    info = torch.iinfo(dtype)
    return torch.randint(
        info.min, info.max, shape, dtype=dtype, device="cuda", generator=gen
    )


def _sentinel_for(dtype):
    if dtype.is_floating_point:
        return -123.0
    return 0xAB if dtype == torch.uint8 else 123


def _remote_owner(rank, R, owner_offset):
    owner_offset %= R
    if owner_offset == 0:
        owner_offset = 1
    return (rank + owner_offset) % R


def _expert_seed(owner, local_expert, epn, H, Hp, tensor_id):
    return (
        2026 + owner * 100_003 + local_expert + epn * 13 + H * 17 + Hp * 19
        + tensor_id * 1_000_003
    )


def _expert_value(owner, local_expert, epn, H, Hp, dtype, tensor_id):
    gen = torch.Generator(device="cuda").manual_seed(
        _expert_seed(owner, local_expert, epn, H, Hp, tensor_id)
    )
    return _fill_random((H, Hp), dtype, gen)


def _make_local_experts(rank, epn, H, Hp, dtype, tensor_id):
    local = torch.empty(epn, H, Hp, dtype=dtype, device="cuda")
    for local_expert in range(epn):
        local[local_expert].copy_(
            _expert_value(rank, local_expert, epn, H, Hp, dtype, tensor_id)
        )
    return local


def _make_plan(case, R, epn):
    local_ids = case["experts"](epn)
    assert len(local_ids) <= epn
    plan = torch.full((R, epn), -1, dtype=torch.int32)
    pattern = case.get("pattern", "ring")
    for dst in range(R):
        for b, local_expert in enumerate(local_ids):
            if local_expert < 0:
                continue
            if pattern == "ring":
                owner = _remote_owner(dst, R, case["owner_offset"])
            elif pattern == "self_remote":
                owner = dst if b % 2 == 0 else _remote_owner(
                    dst, R, case["owner_offset"]
                )
            elif pattern == "multiple_owners":
                owner = (dst + 1 + b) % R
            elif pattern == "asymmetric":
                if dst != 0:
                    continue
                owner = 1
            else:
                raise ValueError(f"unknown prefetch pattern: {pattern}")
            plan[dst, b] = owner * epn + local_expert
    return plan.to("cuda")


def _make_pool(rank, R, epn, H, Hp, dtype, case, tensor_id):
    offset_bytes = case.get("offset_bytes", 0)
    extra_pages = tensor_id if case.get("mixed_strides", False) else case.get("extra_rank_pages", 0)
    stride_bytes = pad_to_granularity(epn * H * Hp * dtype.itemsize + offset_bytes)
    stride_bytes += extra_pages * pad_to_granularity(1)
    rank_stride = stride_bytes // dtype.itemsize
    backing = create_icn_dist_tensor([rank_stride], dtype, rank, R).view(R, rank_stride)
    pool = backing.as_strided(
        (R, epn, H, Hp),
        (rank_stride, H * Hp, Hp, 1),
        storage_offset=offset_bytes // dtype.itemsize,
    )
    return pool, backing


def run_case(rank, R, case):
    epn = case["epn"]
    H = case["H"]
    Hp = case["Hp"]
    num_sms = case["num_sms"]
    dtype = case.get("dtype", torch.bfloat16)
    dev = "cuda"

    assert H % 128 == 0 and Hp % 128 == 0, \
        f"{case['name']}: H/Hp must be multiples of 128"

    local_weights = tuple(
        _make_local_experts(rank, epn, H, Hp, dtype, tensor_id)
        for tensor_id in range(3)
    )
    prefetch_buffers, weight_backings = zip(*(
        _make_pool(rank, R, epn, H, Hp, dtype, case, tensor_id)
        for tensor_id in range(3)
    ))
    if case.get("scales", False):
        scale_dtype = case.get("scale_dtype", dtype)
        scale_H, scale_Hp = case.get("scale_shape", (H, Hp))
        local_scales = tuple(
            _make_local_experts(rank, epn, scale_H, scale_Hp, scale_dtype, tensor_id)
            for tensor_id in range(3, 6)
        )
        scale_buffers, scale_backings = zip(*(
            _make_pool(rank, R, epn, scale_H, scale_Hp, scale_dtype, case, tensor_id)
            for tensor_id in range(3, 6)
        ))
        scales = tuple(zip(local_scales, scale_buffers, strict=True))
    else:
        scale_buffers = ()
        scale_backings = ()
        scales = None
    experts_to_copy = _make_plan(case, R, epn)
    buffer = Buffer(
        S=1,
        H=H,
        K=1,
        E=epn * R,
        num_ep_ranks=R,
        weight=ExpertSpec.from_tensors(*local_weights), grad=None,
        scale=ExpertSpec.from_tensors(*local_scales) if scales else None,
        num_sms=num_sms,
        token_padding=1,
        explicitly_destroy=True,
    )
    try:
        ctx = buffer._require_ctx()
        ok = True
        for _ in range(case.get("repeats", 1)):
            for backing in (*weight_backings, *scale_backings):
                backing[rank].fill_(_sentinel_for(backing.dtype))
            torch.cuda.synchronize()
            dist.barrier(device_ids=[local_device_index()])

            launch_prefetch(
                local_weights,
                prefetch_buffers,
                experts_to_copy,
                rank=rank,
                num_sms=num_sms,
                meta_buf=ctx["meta_buf"],
                meta_stride=int(ctx["meta_chunk_padded"]),
                barrier_off=int(ctx["BARRIER_OFF"]),
                grid_sync_bar=ctx["grid_sync_bar"],
                oki_queues=ctx["oki_queues"],
                scales=scales,
            )
            torch.cuda.synchronize()

            for tensor_id, prefetch_buffer in enumerate(
                (*prefetch_buffers, *scale_buffers)
            ):
                sentinel = _sentinel_for(prefetch_buffer.dtype)
                for b in range(epn):
                    expert = int(experts_to_copy[rank, b].item())
                    if expert < 0:
                        expected = torch.full_like(
                            prefetch_buffer[rank, b], sentinel
                        )
                    else:
                        owner, local_expert = divmod(expert, epn)
                        expected = _expert_value(
                            owner, local_expert, epn, *prefetch_buffer.shape[2:],
                            prefetch_buffer.dtype, tensor_id
                        )
                    if not torch.equal(prefetch_buffer[rank, b], expected):
                        ok = False
                        diff = (
                            prefetch_buffer[rank, b].float() - expected.float()
                        ).abs().max().item()
                        print(
                            f"[rank {rank}] {case['name']} mismatch: "
                            f"tensor={tensor_id}, slot={b}, expert={expert}, "
                            f"max_abs_diff={diff}"
                        )
            for pool, backing in zip(
                (*prefetch_buffers, *scale_buffers), (*weight_backings, *scale_backings), strict=True
            ):
                begin = pool.storage_offset()
                end = begin + pool[rank].numel()
                sentinel = _sentinel_for(backing.dtype)
                padding_ok = bool((backing[rank, :begin] == sentinel).all()) and bool(
                    (backing[rank, end:] == sentinel).all()
                )
                if not padding_ok:
                    ok = False
                    print(f"[rank {rank}] {case['name']}: pool padding was modified")
    finally:
        buffer.destroy()

    ok_tensor = torch.tensor([int(ok)], dtype=torch.int32, device=dev)
    dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN)
    assert ok_tensor.item() == 1, f"{case['name']} failed"

    if rank == 0:
        print(
            f"  [PASS] {case['name']}: epn={epn}, "
            f"H={H}, Hp={Hp}, dtype={dtype}, num_sms={num_sms}"
        )

    dist.barrier(device_ids=[local_device_index()])


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_prefetch_case(multi_rank_env, case):
    rank, R = multi_rank_env
    if rank == 0:
        print(f"[test_prefetch] Running case={case['name']} with R={R}")
    run_case(rank, R, case)


def test_prefetch_rank_strided_intervals():
    """Adjacent sources and interleaved pools share storage without sharing bytes."""
    backing = torch.empty((4, 3, 128), dtype=torch.uint8)
    for rank in range(4):
        src = backing[rank, 0]
        assert _pair_disjoint([(src, backing[:, 1]), (src, backing[:, 2])])
        assert not _pair_disjoint([(src, backing[:, 1]), (backing[rank, 1], backing[:, 2])])
        assert not _pair_disjoint([(src, backing[:, 1]), (src, backing[:, 1])])


def test_prefetch_adjacent_weights_and_split_batches(multi_rank_env, monkeypatch):
    """A split on either the owner or a relay must switch the whole group to direct."""
    rank, world = multi_rank_env
    if world < 3:
        pytest.skip("requires an owner and two relays")
    tokens, h, slots = 128, 2048, 2
    buf = Buffer(tokens, h, 1, slots * world, world, token_padding=1,
                 weight=ExpertSpec.from_gate_shape("bf16", (h, h)), grad=None)
    try:
        x = torch.ones((tokens, h), device="cuda", dtype=torch.bfloat16)
        ids = torch.zeros((tokens, 1), device="cuda", dtype=torch.int32)
        counts = torch.zeros(slots * world, device="cuda", dtype=torch.int32)
        counts[0] = tokens
        _, _, _, plan = buf.dispatch(x, None, ids, counts)
        assert plan.rail.two_stage[0].item() == 1
        assert (plan.experts_to_copy[1:, 0] == 0).all()

        # The next rank's source is in the gap after the preceding pool payload.
        pairs = []
        kwargs = {}
        for name in ("gate", "up", "down"):
            bank = create_icn_dist_tensor([2, slots, h, h], torch.bfloat16, rank, world)
            bank = bank.view(world, 2, slots, h, h)
            src, pool = bank[rank, 0], bank[:, 1]
            pairs.append((src, pool))
            kwargs[f"local_{name}_weight"] = src
            kwargs[f"{name}_prefetch_buffer"] = pool

        ctx = buf._require_ctx()
        off = ctx["SB_PREFETCH_FLAG_OFF"]
        flags = ctx["meta_buf_local"][off:off + ctx["SB_PREFETCH_FLAG_SLOTS"]]
        # Exercise both barrier polarities and resume SB after a split.
        for epoch, split_rank in enumerate((None, 1, 0, None)):
            flags.zero_()
            for i, (src, pool) in enumerate(pairs):
                src.fill_(10 * epoch + i + rank)
                pool[rank].fill_(-1)
            with monkeypatch.context() as patch:
                if rank == split_rank:
                    patch.setattr("moonep.prefetch._pair_disjoint", lambda pairs: False)
                buf.prefetch_weight(plan, **kwargs)
            ok = (flags != 0).any() == (rank != 0 and split_rank is None)
            for i, (_, pool) in enumerate(pairs):
                ok &= (pool[rank, 0] == (10 * epoch + i if rank else -1)).all()
                ok &= (pool[rank, 1] == -1).all()
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            assert ok.item(), f"prefetch path or data mismatch with split_rank={split_rank}"
    finally:
        buf.destroy()


@pytest.mark.parametrize(
    "mode,H,Hp,with_scales",
    [
        # Small cases exercise the runtime bottleneck saved-bytes gate's direct fallback
        # (including intact small scales <= 384 KiB (kSmallProjBytes) in Step 2A).
        ("single_hot", 512, 512, False),
        ("multi_role_cycle", 512, 512, False),
        ("mixed_direct_sb_self", 512, 384, True),
        # Large active SB cases (saved_bytes >= sb_min_saved_bytes on all R >= 3):
        # - large_waves: W = 4 wave pipelining (63 MiB/expert BF16)
        # - mixed_sb_waves: W = 2 active SB + direct + self + small FP32 scales (<= 384 KiB)
        # - mxfp8_mixed_sb: W = 1 active SB with 1 MiB uint8 weights (both dies) +
        #   32 KiB uint8 scales (intact, non-split) + mixed owner+relay+direct+self
        ("large_waves", 5376, 2048, False),
        ("mixed_sb_waves", 2048, 2048, True),
        ("owner_and_duplicate", 2048, 2048, False),
        ("mixed_sb_wrap", 1024, 1024, False),
        ("mxfp8_mixed_sb", 1024, 1024, True),
    ],
)
def test_prefetch_scatter_broadcast(multi_rank_env, mode, H, Hp, with_scales):
    """Verify 1-CU OKI DMA scatter-broadcast across direct fallback, active SB
    (W=1/2/4, mixed owner+relay+direct+self, 1 MiB two-die weights, <=384 KiB
    intact scales), and CUDA Graph capture + replay."""
    rank, R = multi_rank_env
    if R < 3:
        pytest.skip("two-stage scatter-broadcast requires R >= 3")

    if mode == "large_waves":
        epn = 2
    elif mode == "mxfp8_mixed_sb":
        epn = 16
    else:
        epn = 4
    dtype = torch.uint8 if mode == "mxfp8_mixed_sb" else torch.bfloat16
    local_weights = tuple(
        _make_local_experts(rank, epn, H, Hp, dtype, tid) for tid in range(3)
    )
    case_cfg = {}
    prefetch_buffers, weight_backings = zip(*(
        _make_pool(rank, R, epn, H, Hp, dtype, case_cfg, tid) for tid in range(3)
    ))
    if with_scales:
        if mode == "mxfp8_mixed_sb":
            scale_H, scale_Hp, scale_dtype = 128, 256, torch.uint8  # 32 KiB <= kSmallProjBytes
        else:
            scale_H, scale_Hp, scale_dtype = 64, 64, torch.float32  # 16 KiB <= kSmallProjBytes
        local_scales = tuple(
            _make_local_experts(rank, epn, scale_H, scale_Hp, scale_dtype, tid) for tid in range(3, 6)
        )
        scale_buffers, scale_backings = zip(*(
            _make_pool(rank, R, epn, scale_H, scale_Hp, scale_dtype, case_cfg, tid) for tid in range(3, 6)
        ))
        scales = tuple(zip(local_scales, scale_buffers, strict=True))
    else:
        local_scales = ()
        scale_buffers, scale_backings = (), ()
        scales = None

    plan = torch.full((R, epn), -1, dtype=torch.int32)
    two_stage = torch.zeros(R * epn, dtype=torch.int32)
    if mode in ("single_hot", "large_waves"):
        for r in range(1, R):
            plan[r, 0] = 0
        two_stage[0] = 1
    elif mode == "owner_and_duplicate":
        # Expert 0 has an owner copy. Expert 1 occurs twice on rank 1.
        two_stage[:2] = 1
        plan[:, 0] = 0
        plan[1:3, 1] = 1
        plan[1, 2] = 1
    elif mode == "multi_role_cycle":
        # Every active owner pushes one two-stage hot expert AND relays peers' hot experts.
        active_owners = min(R, epn)
        for owner in range(active_owners):
            e = owner * epn
            two_stage[e] = 1
            for r in range(R):
                if r != owner:
                    plan[r, owner] = e
    elif mode in ("mixed_sb_waves", "mixed_sb_wrap"):
        # Owner 0 scatters two experts. Relays 1 and 2 also send direct
        # copies to rank 0. Each rank has a self-copy in slot 3.
        for loc in (0, 1):
            two_stage[loc] = 1
            for r in range(1, R):
                plan[r, loc] = loc
        plan[0, 2] = epn + 2      # direct from rank 1 -> rank 0 (fan=1)
        plan[0, 1] = 2 * epn + 1  # direct from rank 2 -> rank 0 (fan=1)
        for r in range(R):
            plan[r, 3] = r * epn + 3
    elif mode == "mxfp8_mixed_sb":
        # Mixed owner+relay+direct+self with W=1, 1 MiB uint8 weights & 32 KiB uint8 scales:
        # rank 0 owns 12 SB experts (slots 0..11) and relays rank 1's 2 SB experts (slots 12..13);
        # rank 1 owns 2 SB experts and relays rank 0's 12 SB experts -> saved_bytes >= 36 MiB
        # for all R >= 3, exercising dir_q0=4 on mixed owner+relay ranks, both-die 1 MiB split,
        # intact <= 384 KiB scales, and multi-expert ready-first relay polling.
        for loc in range(12):
            two_stage[loc] = 1
            for r in range(1, R):
                plan[r, loc] = loc
        for loc in (12, 13):
            e = epn + loc
            two_stage[e] = 1
            for r in range(R):
                if r != 1:
                    plan[r, loc] = e
        plan[1, 14] = 14          # direct from rank 0 -> rank 1
        plan[0, 14] = epn + 14    # direct from rank 1 -> rank 0
        for r in range(R):
            plan[r, 15] = r * epn + 15
    else:
        # Mixed: expert 0 (SB, fan=R-1), expert epn+1 (direct fan=R-1),
        # expert 2*epn+2 (fan=1 direct), plus local self-copy in slot 3.
        for r in range(1, R):
            plan[r, 0] = 0
        two_stage[0] = 1
        for r in range(R):
            if r != 1:
                plan[r, 1] = epn + 1
        plan[0, 2] = 2 * epn + 2
        for r in range(R):
            plan[r, 3] = r * epn + 3

    plan = plan.cuda()
    two_stage = two_stage.cuda()

    buf = Buffer(
        S=1, H=H, K=1, E=epn * R, num_ep_ranks=R,
        weight=ExpertSpec.from_tensors(*local_weights), grad=None,
        scale=ExpertSpec.from_tensors(*local_scales) if scales else None,
        num_sms=8, token_padding=1, explicitly_destroy=True,
    )
    graph = None
    try:
        ctx = buf._require_ctx()
        all_pools = (*prefetch_buffers, *scale_buffers)
        all_backings = (*weight_backings, *scale_backings)

        def run_once(use_graph=False):
            if not use_graph:
                launch_prefetch(
                    local_weights, prefetch_buffers, plan,
                    rank=rank, num_sms=8,
                    meta_buf=ctx["meta_buf"],
                    meta_stride=int(ctx["meta_chunk_padded"]),
                    barrier_off=int(ctx["BARRIER_OFF"]),
                    grid_sync_bar=ctx["grid_sync_bar"],
                    oki_queues=ctx["oki_queues"],
                    scales=scales,
                    two_stage=two_stage,
                    sb_flag_off=int(ctx["SB_PREFETCH_FLAG_OFF"]),
                    sb_flag_slots=int(ctx["SB_PREFETCH_FLAG_SLOTS"]),
                )
            else:
                graph.replay()

        # Warmup eager run with skew on rank 0
        for backing in all_backings:
            backing[rank].fill_(_sentinel_for(backing.dtype))
        torch.cuda.synchronize()
        dist.barrier(device_ids=[local_device_index()])
        if rank == 0:
            time.sleep(0.02)
        run_once(use_graph=False)
        torch.cuda.synchronize()

        # Replay with fresh inputs and empty output pools at each checkpoint.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_once(use_graph=False)

        checkpoints = (1, 2)
        if mode == "mixed_sb_wrap" and R == 4:
            # Rank 1, QP7 posts three DMA descriptors, a trailer and three
            # finalize slots per call. Check the wrap and its successor at
            # both the correct stride and the old stride missing the trailer.
            wrap, old_wrap = _C.OKI_QP_DEPTH // 7, _C.OKI_QP_DEPTH // 6
            checkpoints = (wrap, wrap + 1, old_wrap, old_wrap + 1)
        next_seq = 1  # The eager warmup used sequence zero.
        for epoch, seq in enumerate(checkpoints, 1):
            for _ in range(next_seq, seq):
                graph.replay()
            next_seq = seq + 1
            for w in (*local_weights, *local_scales):
                if w.dtype.is_floating_point:
                    w.add_(1.0)
                else:
                    w.add_(1)
            for backing in all_backings:
                backing[rank].fill_(_sentinel_for(backing.dtype))
            torch.cuda.synchronize()
            dist.barrier(device_ids=[local_device_index()])
            run_once(use_graph=True)
            torch.cuda.synchronize()

            ok = True
            if mode == "owner_and_duplicate":
                # Owner copies use SM loads. The other ranks can still relay expert 0.
                off = ctx["SB_PREFETCH_FLAG_OFF"]
                flags = ctx["meta_buf_local"][off:off + ctx["SB_PREFETCH_FLAG_SLOTS"]]
                ok = bool(flags.any()) == (rank != 0)
            for tid, pool in enumerate(all_pools):
                sentinel = _sentinel_for(pool.dtype)
                for b in range(epn):
                    e = int(plan[rank, b].item())
                    if e < 0:
                        expected = torch.full_like(pool[rank, b], sentinel)
                    else:
                        owner, loc = divmod(e, epn)
                        expected = _expert_value(
                            owner, loc, epn, *pool.shape[2:], pool.dtype, tid
                        )
                        if expected.dtype.is_floating_point:
                            for _ in range(epoch):
                                expected = expected + 1.0
                        else:
                            for _ in range(epoch):
                                expected = expected + 1
                    if not torch.equal(pool[rank, b], expected):
                        ok = False
                        print(f"[rank {rank}] SB prefetch {mode} epoch={epoch} tid={tid} slot={b} e={e} mismatch")
            ok_t = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
            assert ok_t.item() == 1, f"SB prefetch {mode} failed at epoch={epoch}"
    finally:
        if graph is not None:
            graph.reset()
        buf.destroy()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
