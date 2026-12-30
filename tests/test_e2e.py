"""
End-to-end smoke test for the public Buffer dispatch/combine API.

Verifies sync/async dispatch, separate prefetch, combine behavior, and the
public plan-reuse dispatch path.

Run with:
    torchrun --nproc_per_node=8 -m pytest tests/test_e2e.py
"""

import os
import time
import weakref

import pytest
import torch
import torch.distributed as dist

from moonep import Buffer, ExpertPool, ExpertSpec, MoonEPCommPlan, MoonEPHandle, api
from moonep.api import allocate_planning_outputs
from moonep.buffer import get_vmm_granularity
from moonep.expert_layout import ExpertLayout
from moonep.prefetch import launch_prefetch, prefetch_retile_nbytes, retile_for_prefetch
from tests.kernel_test_utils import (
    clone_dedup_plan_fields,
    local_device_index,
    dedup_plan_fields_equal,
    dedup_plan_semantic_errors,
)


def make_inputs(rank, S, H, K, E, seed=0):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed + rank)
    hidden = torch.randn(S, H, dtype=torch.bfloat16, device=dev, generator=g)
    weights = torch.rand(S, K, dtype=torch.float32, device=dev, generator=g)
    topk = torch.randint(0, E, (S, K), dtype=torch.int32, device=dev, generator=g)
    tpe = torch.bincount(topk.flatten(), minlength=E).to(torch.int32)
    return hidden, weights, topk, tpe


def weight_base(experts, H, Hp, offset, dev):
    expert = experts.to(dtype=torch.float32, device=dev).view(-1, 1, 1)
    row = torch.arange(H, dtype=torch.float32, device=dev).view(1, H, 1)
    col = torch.arange(Hp, dtype=torch.float32, device=dev).view(1, 1, Hp)
    return (offset + expert * 17.0 + row * 0.125 + col * 0.0078125).to(
        torch.bfloat16
    )


def make_prefetch_args(rank, epn, H, Hp, allocator=None):
    dev = "cuda"
    local_ids = torch.arange(rank * epn, (rank + 1) * epn, device=dev)
    args = {}
    for name, offset in (("gate", 0.0), ("up", 1.0), ("down", 2.0)):
        args[f"local_{name}_weight"] = weight_base(
            local_ids, H, Hp, offset, dev
        ).contiguous()
        pool = ExpertPool((epn, H, Hp), torch.bfloat16, allocator=allocator)
        pool.local.zero_()
        args[f"{name}_prefetch_buffer"] = pool
    return args


def assert_prefetched(rank, H, Hp, prefetch_args, experts_to_copy):
    assert experts_to_copy.dim() == 2
    for b in range(experts_to_copy.shape[1]):
        expert = int(experts_to_copy[rank, b].item())
        if expert < 0:
            continue
        expert_id = torch.tensor([expert], device="cuda")
        for name, offset in (("gate", 0.0), ("up", 1.0), ("down", 2.0)):
            pool = prefetch_args[f"{name}_prefetch_buffer"]
            expected = weight_base(expert_id, H, Hp, offset, pool.local.device)[0]
            assert torch.equal(pool.local[b], expected), (
                f"{name} prefetch buffer {b} does not match expert {expert}"
            )


def fill_prefetch_slots(prefetch_args, value):
    for name in ("gate", "up", "down"):
        prefetch_args[f"{name}_prefetch_buffer"].local.fill_(value)


def assert_prefetch_slots_equal(prefetch_args, value):
    for name in ("gate", "up", "down"):
        slots = prefetch_args[f"{name}_prefetch_buffer"].local
        assert torch.equal(slots, torch.full_like(slots, value)), (
            f"{name} prefetch slots changed without prefetch_weight"
        )


def assert_dedup_plan_semantic_equal(actual, expected):
    errors = dedup_plan_semantic_errors("dedup plan", actual, expected)
    assert not errors, "; ".join(errors[:5])


def grad_base(rank, epn, H, Hp, offset, dev):
    expert = (
        rank * epn + torch.arange(epn, dtype=torch.float32, device=dev)
    ).view(epn, 1, 1)
    row = torch.arange(H, dtype=torch.float32, device=dev).view(1, H, 1)
    col = torch.arange(Hp, dtype=torch.float32, device=dev).view(1, 1, Hp)
    return offset + expert * 17.0 + row * 0.125 + col * 0.0078125


def reduce_base(R, epn, H, Hp, offset, dev):
    src = torch.arange(R, dtype=torch.float32, device=dev).view(R, 1, 1, 1)
    slot = torch.arange(epn, dtype=torch.float32, device=dev).view(1, epn, 1, 1)
    row = torch.arange(H, dtype=torch.float32, device=dev).view(1, 1, H, 1)
    col = torch.arange(Hp, dtype=torch.float32, device=dev).view(1, 1, 1, Hp)
    return offset + (src + 1.0) * 101.0 + slot * 11.0 + row * 0.03125 + col * 0.00390625


def make_grad_reduce_args(rank, R, epn, H, Hp, offsets, allocator=None):
    dev = "cuda"
    args = {}
    for i, name in enumerate(("gate", "up", "down")):
        args[f"local_{name}_grad"] = grad_base(
            rank, epn, H, Hp, offsets[i], dev
        ).contiguous()
        pool = ExpertPool((epn, H, Hp), torch.float32, allocator=allocator)
        pool.local.copy_(reduce_base(R, epn, H, Hp, offsets[i + 3], dev)[rank])
        args[f"{name}_reduce_buffer"] = pool
    torch.cuda.synchronize()
    dist.barrier(device_ids=[local_device_index()])
    return args


def expected_local_grad(rank, R, epn, H, Hp, grad_offset, reduce_offset, experts_to_copy):
    dev = "cuda"
    expected = grad_base(rank, epn, H, Hp, grad_offset, dev)
    reduce_vals = reduce_base(R, experts_to_copy.shape[1], H, Hp, reduce_offset, dev)
    local_start = rank * epn
    local_end = local_start + epn
    for src_rank in range(R):
        for b in range(experts_to_copy.shape[1]):
            expert = int(experts_to_copy[src_rank, b].item())
            if local_start <= expert < local_end:
                expected[expert - local_start].add_(reduce_vals[src_rank, b])
    return expected


def assert_grad_reduced(rank, R, epn, H, Hp, experts_to_copy, args, offsets):
    pairs = [
        ("gate", args["local_gate_grad"], args["gate_reduce_buffer"], offsets[0], offsets[3]),
        ("up", args["local_up_grad"], args["up_reduce_buffer"], offsets[1], offsets[4]),
        ("down", args["local_down_grad"], args["down_reduce_buffer"], offsets[2], offsets[5]),
    ]
    for name, local_grad, reduce_buffer, grad_offset, reduce_offset in pairs:
        expected = expected_local_grad(
            rank, R, epn, H, Hp, grad_offset, reduce_offset, experts_to_copy
        )
        assert torch.allclose(
            local_grad, expected, rtol=0.0, atol=1e-5
        ), f"{name} local grad reduce mismatch"

        original_reduce = reduce_base(
            R, experts_to_copy.shape[1], H, Hp, reduce_offset, reduce_buffer.local.device
        )
        for b in range(experts_to_copy.shape[1]):
            expert = int(experts_to_copy[rank, b].item())
            if expert >= 0:
                assert torch.equal(
                    reduce_buffer.local[b],
                    torch.zeros_like(reduce_buffer.local[b]),
                ), f"{name} consumed reduce slot ({rank}, {b}) was not cleared"
            else:
                assert torch.equal(
                    reduce_buffer.local[b],
                    original_reduce[rank, b],
                ), f"{name} unused reduce slot ({rank}, {b}) changed"


def assert_raises_assertion(expected_substr, fn):
    try:
        fn()
    except AssertionError as exc:
        assert expected_substr in str(exc), (
            f"expected assertion containing {expected_substr!r}, got {exc!r}"
        )
    else:
        raise AssertionError(f"expected AssertionError containing {expected_substr!r}")


@pytest.mark.parametrize("external", [False, True], ids=["internal", "external"])
def test_e2e(dist_env, monkeypatch, icn_allocator, external):
    rank, R = dist_env
    # Pool allocation pads each rank's chunk to the backend VMM granularity.
    S, H, K, E = 256, 1024, 4, R * 8
    epn = E // R
    Hp = 128
    num_sms = 8
    shape = (H, Hp)
    # Extra capacity exercises the actual rank strides in all four kernels.
    gran = get_vmm_granularity()

    def oversized(nbytes):
        return icn_allocator(nbytes + gran)

    allocator = oversized if external else None
    buffer = Buffer(S, H, K, E, R, num_sms=num_sms, allocator=allocator,
                    weight=ExpertSpec(torch.bfloat16, shape, shape, shape), grad=ExpertSpec(torch.float32))
    sync_prefetch_args = make_prefetch_args(rank, epn, H, Hp, allocator)
    async_prefetch_args = make_prefetch_args(rank, epn, H, Hp, allocator)
    reuse_prefetch_args = make_prefetch_args(rank, epn, H, Hp, allocator)
    no_prefetch_args = make_prefetch_args(rank, epn, H, Hp, allocator)

    hidden, weights, topk, tpe = make_inputs(rank, S, H, K, E)

    # --- Sync reference ---
    (h_sync, w_sync, cu_sync, plan_sync) = buffer.dispatch(
        hidden, weights, topk, tpe,
    )
    used = int(cu_sync[-1])
    h_sync_cpu = h_sync[:used].clone()
    w_sync_cpu = w_sync[:used].clone() if w_sync is not None else None
    cu_sync_cpu = cu_sync.clone()
    # Snapshot the plan's tensors so a later dispatch can't mutate them.
    assert isinstance(plan_sync, MoonEPCommPlan)
    plan_snapshot = plan_sync.clone()
    buffer.prefetch_weight(plan=plan_snapshot, **sync_prefetch_args)
    torch.cuda.synchronize()
    assert_prefetched(rank, H, Hp, sync_prefetch_args, plan_snapshot.experts_to_copy)

    # --- Async variant (fresh inputs to avoid buffer aliasing with sync run) ---
    hidden2, weights2, topk2, tpe2 = make_inputs(rank, S, H, K, E)
    assert torch.equal(hidden, hidden2)
    assert torch.equal(weights, weights2)

    def unexpected_record_stream(*args, **kwargs):
        pytest.fail("Buffer communication called Tensor.record_stream")

    monkeypatch.setattr(torch.Tensor, "record_stream", unexpected_record_stream)
    input_ref = weakref.ref(hidden2)
    h_a, w_a, cu_a, plan_a, dispatch_handle = buffer.dispatch(
        hidden2, weights2, topk2, tpe2, async_finish=True,
    )
    del hidden2, weights2, topk2, tpe2
    prefetch_handle = buffer.prefetch_weight(
        plan=plan_a, async_finish=True, **async_prefetch_args,
    )
    assert isinstance(dispatch_handle, MoonEPHandle)
    assert not isinstance(dispatch_handle, torch.cuda.Event)
    with pytest.raises(TypeError):
        torch.cuda.current_stream().wait_event(dispatch_handle)
    prefetch_handle.wait()
    assert input_ref() is not None
    dispatch_handle.wait(stream=torch.cuda.current_stream())
    assert input_ref() is None
    consumer = torch.cuda.Stream()
    with torch.cuda.stream(consumer):
        dispatch_handle.wait(stream=consumer)
        h_a_snap = h_a[:used].clone()
        w_a_snap = w_a[:used].clone() if w_a is not None else None
    torch.cuda.synchronize()
    assert dispatch_handle.query()
    assert_prefetched(rank, H, Hp, async_prefetch_args, plan_a.experts_to_copy)

    # Compare
    assert torch.equal(h_sync_cpu, h_a_snap), "dispatch hidden mismatch"
    assert torch.equal(w_sync_cpu, w_a_snap), "dispatch weights mismatch"
    assert torch.equal(cu_sync_cpu, cu_a), "cu_seqlens mismatch"
    for name in ("dst", "experts_to_copy", "zero_fill_ranges"):
        assert torch.equal(getattr(plan_snapshot, name), getattr(plan_a, name)), \
            f"plan.{name} mismatch"
    assert torch.equal(plan_snapshot.rail.two_stage, plan_a.rail.two_stage), \
        "plan.rail.two_stage mismatch"
    assert torch.equal(plan_snapshot.rail.slot_counts, plan_a.rail.slot_counts), \
        "plan.rail.slot_counts mismatch"
    assert_dedup_plan_semantic_equal(plan_a, plan_snapshot)

    # --- Public plan-reuse path: planning is skipped, caller passes the
    # saved plan back. ---
    reuse_dedup_before = clone_dedup_plan_fields(plan_snapshot)
    (h_reuse, w_reuse, cu_reuse, plan_reuse) = buffer.dispatch(
        hidden, plan=plan_snapshot,
    )
    buffer.prefetch_weight(plan=plan_snapshot, **reuse_prefetch_args)
    torch.cuda.synchronize()
    assert torch.equal(h_reuse[:used], h_sync_cpu), "plan-reuse hidden buffer mismatch"
    assert w_reuse is None, "plan-reuse hidden-only dispatch should not return weights buffer"
    assert cu_reuse is None, "plan-reuse path should skip planning outputs"
    assert plan_reuse is plan_snapshot, "plan-reuse should echo the input plan back"
    assert dedup_plan_fields_equal(plan_snapshot, reuse_dedup_before), \
        "plan-reuse dispatch should not rebuild or mutate dedup structures"
    assert_prefetched(rank, H, Hp, reuse_prefetch_args, plan_snapshot.experts_to_copy)

    # --- Public plan-reuse path without prefetch: same hidden scatter, but
    # prefetch slots must remain untouched. This matches backward redispatch.
    sentinel = 7.0
    fill_prefetch_slots(no_prefetch_args, sentinel)
    no_prefetch_dedup_before = clone_dedup_plan_fields(plan_snapshot)
    (h_no_prefetch, w_no_prefetch, cu_no_prefetch, plan_no_prefetch) = buffer.dispatch(
        hidden, plan=plan_snapshot,
    )
    torch.cuda.synchronize()
    assert torch.equal(h_no_prefetch[:used], h_sync_cpu), "no-prefetch hidden buffer mismatch"
    assert w_no_prefetch is None, "no-prefetch hidden-only dispatch should not return weights buffer"
    assert cu_no_prefetch is None, "no-prefetch plan-reuse path should skip planning outputs"
    assert dedup_plan_fields_equal(plan_snapshot, no_prefetch_dedup_before), \
        "no-prefetch plan-reuse dispatch should not rebuild or mutate dedup structures"
    assert plan_no_prefetch is plan_snapshot, "no-prefetch plan-reuse should echo the input plan back"
    assert_prefetch_slots_equal(no_prefetch_args, sentinel)

    (h_no_weights, _, _, _) = buffer.dispatch(
        hidden, plan=plan_snapshot,
    )
    torch.cuda.synchronize()
    assert torch.equal(h_no_weights[:used], h_sync_cpu), "dispatch without weights hidden mismatch"

    h_no_prefetch_async, _, _, _, handle = buffer.dispatch(
        hidden.clone(), plan=plan_snapshot, async_finish=True,
    )
    del handle
    torch.empty_like(hidden).fill_(99)  # Reuse on the origin must follow the dropped launch.
    torch.cuda.synchronize()
    assert torch.equal(
        h_no_prefetch_async[:used], h_sync_cpu
    ), "async no-prefetch hidden mismatch"

    # --- Combine: compare sync vs async for the symmetric path ---
    # Run synchronous dispatch again to use its output as the expert output.
    h_for_combine, w_for_combine, _, _ = buffer.dispatch(
        hidden, weights, topk, tpe,
    )

    out_sync, _, _ = buffer.combine(plan=plan_snapshot, hidden_nvsh=h_for_combine)
    out_sync_snap = out_sync.clone()
    torch.cuda.synchronize()

    h_for_combine, w_for_combine, _, _ = buffer.dispatch(
        hidden, weights, topk, tpe,
    )
    out_with_weights, gathered_weights, _ = buffer.combine(
        plan=plan_snapshot,
        hidden_nvsh=h_for_combine,
        route_weights_nvs=w_for_combine,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_sync_snap, out_with_weights), "combine weight-gather hidden mismatch"
    assert torch.equal(gathered_weights, weights), "combine route_weights_sk gather mismatch"

    # --- zero_copy round-trip: dispatch returns buffer views, the "FFN" is an
    # identity on the shard, combine consumes the views in place. Must match
    # the zero_copy=False result bit-exactly.
    h_zc, w_zc, _, plan_zc = buffer.dispatch(
        hidden, weights, topk, tpe, zero_copy=True, router_weights_zero_copy=True,
    )
    assert h_zc.data_ptr() == buffer._require_ctx()['hidden_buf_local'].data_ptr(), \
        "dispatch(zero_copy=True) must return the local shard view"
    assert torch.equal(h_zc[:used], h_for_combine[:used]), \
        "zero_copy dispatch hidden view mismatch vs copied tensor"
    assert torch.equal(w_zc[:used], w_for_combine[:used]), \
        "zero_copy dispatch weights view mismatch vs copied tensor"
    out_zc, gathered_weights_zc, _ = buffer.combine(
        plan=plan_zc,
        hidden_nvsh=h_zc,
        route_weights_nvs=w_zc,
        zero_copy=True,
        router_weights_zero_copy=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_sync_snap, out_zc), "zero_copy combine hidden mismatch"
    assert torch.equal(gathered_weights_zc, weights), \
        "zero_copy combine route_weights_sk gather mismatch"
    assert_raises_assertion(
        "alias",
        lambda: buffer.combine(
            plan=plan_zc,
            hidden_nvsh=h_for_combine,
            zero_copy=True,
        ),
    )

    # --- Combine + sync grad_reduce ---
    h_for_combine, _, _, _ = buffer.dispatch(
        hidden, weights, topk, tpe,
    )
    grad_offsets = (1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0)
    grad_args = make_grad_reduce_args(rank, R, epn, H, Hp, grad_offsets, allocator)
    out_grad_sync, _, _ = buffer.combine(
        plan=plan_snapshot,
        hidden_nvsh=h_for_combine,
    )
    buffer.reduce_grad(plan=plan_snapshot, **grad_args)
    torch.cuda.synchronize()
    assert torch.equal(out_sync_snap, out_grad_sync), "sync grad_reduce combine output mismatch"
    assert_grad_reduced(rank, R, epn, H, Hp, plan_snapshot.experts_to_copy, grad_args, grad_offsets)

    # Re-run dispatch to refill the buffer for async combine
    h_for_combine, _, _, _ = buffer.dispatch(
        hidden, weights, topk, tpe,
    )
    async_grad_offsets = (11000.0, 12000.0, 13000.0, 14000.0, 15000.0, 16000.0)
    async_grad_args = make_grad_reduce_args(rank, R, epn, H, Hp, async_grad_offsets, allocator)
    grad_plan = plan_snapshot.clone()
    plan_dst = weakref.ref(grad_plan.dst)
    out_async, _, combine_handle = buffer.combine(
        plan=grad_plan,
        hidden_nvsh=h_for_combine,
        async_finish=True,
    )
    reduce_handle = buffer.reduce_grad(
        plan=grad_plan,
        async_finish=True,
        **async_grad_args,
    )
    del grad_plan
    combine_handle.wait()
    assert plan_dst() is not None
    reduce_handle.wait()
    assert plan_dst() is None
    torch.cuda.synchronize()

    assert torch.equal(out_sync_snap, out_async), "combine output mismatch"
    assert_grad_reduced(
        rank, R, epn, H, Hp, plan_snapshot.experts_to_copy, async_grad_args, async_grad_offsets
    )

    if rank == 0:
        print("[test_e2e] PASS: public API sync/async, separate prefetch, and plan reuse match.")

    buffer.destroy()


@pytest.mark.parametrize("extra", [pytest.param(0, id="one-per-rank"), 1, 2])
def test_uneven_experts(dist_env, extra):
    rank, ranks = dist_env
    experts = ranks + extra
    slots = (experts + ranks - 1) // ranks
    start, end = rank * experts // ranks, (rank + 1) * experts // ranks
    S, H = 32, 128
    weight = ExpertSpec.from_gate_shape(torch.bfloat16, (H, H))
    buf = Buffer(S, H, 1, experts, ranks, num_sms=4, token_padding=8,
                 weight=weight, grad=ExpertSpec(torch.float32))
    local_ids = torch.arange(start, end, device="cuda")
    # Independent oracle for the transport table; unowned and unused slots map to -1.
    real_by_slot = [-1] * (ranks * slots + 1)
    for r in range(ranks):
        home = range(r * experts // ranks, (r + 1) * experts // ranks)
        real_by_slot[r * slots:r * slots + len(home)] = home
    real_by_slot = torch.tensor(real_by_slot, device="cuda")
    prefetch, reduce = {}, {}
    for name in ("gate", "up", "down"):
        prefetch[f"local_{name}_weight"] = local_ids[:, None, None].expand(-1, H, H).to(torch.bfloat16).contiguous()
        prefetch[f"{name}_prefetch_buffer"] = ExpertPool((slots, H, H), torch.bfloat16)
        reduce[f"local_{name}_grad"] = torch.zeros((end - start, H, H), device="cuda")
        reduce[f"{name}_reduce_buffer"] = ExpertPool((slots, H, H), torch.float32)
    x = torch.ones((S, H), dtype=torch.bfloat16, device="cuda")
    for async_finish in (False, True):
        ids = ((torch.arange(S, dtype=torch.int32, device="cuda") + rank) % experts).view(S, 1)
        if not async_finish:
            ids.fill_(experts - 1)  # A single active expert forces replicas on its peers.
        # Read both a non-contiguous top-k view and a histogram with a 4-byte offset.
        strided = torch.empty((S, 2), dtype=torch.int32, device="cuda")[:, 1:]
        strided.copy_(ids)
        ids = strided
        counts = torch.bincount(ids.flatten(), minlength=experts).int()
        storage = torch.empty(experts + 1, dtype=torch.int32, device="cuda")
        storage[1:].copy_(counts)
        counts = storage[1:]
        result = buf.dispatch(x, topk_experts_sk=ids, tokens_per_expert=counts, async_finish=async_finish)
        hidden, _, ends, plan = result[:4]
        event = buf.prefetch_weight(plan=plan, async_finish=async_finish, **prefetch)
        if async_finish:
            result[-1].wait()
            event.wait()
        assert plan.E == experts and plan.R == ranks
        assert plan.rail.two_stage.shape == (ranks * slots,)
        assert plan.rail.slot_counts.shape == (ranks, 2 * slots)
        replicas = real_by_slot[plan.experts_to_copy[rank].long()]
        padding = torch.cat((plan.zero_fill_ranges[:end - start, 1], plan.zero_fill_ranges[slots:, 1]))
        group_ids = torch.cat((local_ids, replicas))
        assert ends.numel() == padding.numel() == end - start + slots
        # K=1 and identical counts per sender leave exactly S real rows on every rank.
        sizes = ends.diff(prepend=ends.new_zeros(1)) - padding
        assert sizes.sum().item() == S
        assert ((group_ids[sizes > 0] >= 0) & (group_ids[sizes > 0] < experts)).all()
        for slot, expert in enumerate(replicas.tolist()):
            if expert >= 0:
                for name in ("gate", "up", "down"):
                    assert (prefetch[f"{name}_prefetch_buffer"].local[slot] == expert).all()
        reused, _, reuse_ends, _, done = buf.dispatch(x, plan=plan.clone(), async_finish=True)
        done.wait()
        assert reuse_ends is None
        used = ends[-1].item()
        torch.testing.assert_close(reused[:used], hidden[:used])
        begin = 0
        for stop, expert in zip(ends.tolist(), group_ids.tolist(), strict=True):
            reused[begin:stop].mul_(expert + 1)
            begin = stop
        combined, _, done = buf.combine(plan=plan, hidden_nvsh=reused, async_finish=True)
        done.wait()
        torch.testing.assert_close(combined, x * (ids + 1))
        for name in ("gate", "up", "down"):
            reduce[f"local_{name}_grad"].zero_()
            reduce[f"{name}_reduce_buffer"].local.fill_(1)
        copies = replicas.new_empty(ranks * slots)
        dist.all_gather_into_tensor(copies, replicas)
        done = buf.reduce_grad(plan=plan, async_finish=True, **reduce)
        done.wait()
        expected = (copies == local_ids[:, None]).sum(1).float()
        for name in ("gate", "up", "down"):
            torch.testing.assert_close(reduce[f"local_{name}_grad"], expected[:, None, None].expand(-1, H, H))
    buf.destroy()


def test_uneven_planning_graph(dist_env):
    rank, ranks = dist_env
    width = 34  # Make home and replica rows span warp and Phase-D CTA boundaries.
    experts = (width - 1) * ranks + 1
    S, H, K = 769, 128, 3  # More than one 2048-entry planning tile.
    slot_ids = [r * width + i for r in range(ranks)
                for i in range((r + 1) * experts // ranks - r * experts // ranks)]
    to_slots = torch.tensor(slot_ids, device="cuda", dtype=torch.int32)
    hidden = torch.arange(S, device="cuda", dtype=torch.bfloat16)[:, None].expand(-1, H).contiguous() + rank
    buffers, graphs, inputs, outputs = [], [], [], []
    try:
        for E in (experts, ranks * width):
            buf = Buffer(S, H, K, E, ranks, num_sms=4, token_padding=8,
                         weight=ExpertSpec.from_gate_shape(torch.bfloat16, (H, H)), grad=None)
            buffers.append(buf)
            # Non-contiguous top-k and a compact histogram with a four-byte storage offset.
            ids = torch.zeros((K, S + 1), device="cuda", dtype=torch.int32)[:, 1:].T
            counts = torch.zeros(E + 1, device="cuda", dtype=torch.int32)[1:]
            counts[0] = S * K
            inputs.append((ids, counts))
            args = dict(topk_experts_sk=ids, tokens_per_expert=counts, zero_copy=True, async_finish=True)
            buf.dispatch(hidden, **args)[-1].wait()
            graph = torch.cuda.CUDAGraph()
            graphs.append(graph)
            with torch.cuda.graph(graph):
                rows, _, ends, plan, done = buf.dispatch(hidden, **args)
                if E == experts:
                    done.wait()
                del done  # A dropped handle must also rejoin the capture stream.
            outputs.append((rows, ends, plan))
        local = (rank + 1) * experts // ranks - rank * experts // ranks
        for hot in (True, False):
            routes = torch.arange(S * K, device="cuda", dtype=torch.int32).view(S, K)
            routes = torch.full_like(routes, experts - 1) if hot else (routes + rank) % experts
            dist.barrier()
            for graph, (ids, counts), values in zip(graphs, inputs, (routes, to_slots[routes.long()]), strict=True):
                ids.copy_(values)
                counts.copy_(torch.bincount(values.flatten(), minlength=counts.numel()))
                graph.replay()
            torch.cuda.synchronize()
            rows, ends, plan = outputs[0]
            ref_rows, ref_ends, ref = outputs[1]
            for name in ("dst", "experts_to_copy", "zero_fill_ranges"):
                torch.testing.assert_close(getattr(plan, name), getattr(ref, name))
            torch.testing.assert_close(ends, torch.cat((ref_ends[:local], ref_ends[width:])))
            used = int(ends[-1])
            torch.testing.assert_close(rows[:used], ref_rows[:used])
    finally:
        for graph in graphs:
            graph.reset()
        for buf in buffers:
            buf.destroy()


def test_packed_expert_layout():
    weights = ExpertSpec.from_gate_shape("mxfp4", (192, 64))
    layout = ExpertLayout(128, weights, ExpertSpec("fp32"), None)
    assert weights.shapes == ((192, 64), (192, 64), (128, 96))
    assert layout.grad.shapes == ((192, 128), (192, 128), (128, 192))
    assert ExpertLayout(128, ExpertSpec("mxfp4"), layout.grad, None).weight == weights
    with pytest.raises(ValueError, match="gradient shapes"):
        ExpertLayout(128, weights, ExpertSpec.from_gate_shape("fp32", (128, 128)), None)
    assert prefetch_retile_nbytes(65) == 128
    assert prefetch_retile_nbytes(128) == 128
    assert prefetch_retile_nbytes(129) == 256
    scale = torch.empty(2, 8, 4, dtype=torch.float32)
    tiled = retile_for_prefetch(scale)
    assert tiled.shape == (2, 128, 1) and tiled.data_ptr() == scale.data_ptr()
    with pytest.raises(AssertionError, match="multiple of 128 bytes"):
        retile_for_prefetch(torch.empty(2, 5, 4, dtype=torch.float32))


def test_pools_and_compact_scales(dist_env):
    """Read exact remote bytes through local FP8 and compact scale aliases."""
    rank, world = dist_env
    group = dist.group.WORLD
    epn, H, I = 2, 128, 256
    weight = ExpertSpec.from_gate_shape("fp8", (I, H))
    scale = ExpertSpec(torch.float32, (8, 4), (16, 4), (24, 4))

    def inputs(spec):
        return tuple(torch.empty((epn, *shape), dtype=spec.dtype, device="cuda") for shape in spec.shapes)

    weights, scales = inputs(weight), inputs(scale)
    pools = [ExpertPool(t.shape, t.dtype, group) for t in (*weights, *scales)]
    buffer = Buffer(8, H, 1, world * epn, world, weight=weight, scale=scale, grad=None, group=group)
    try:
        buffer.prepare_expert_pools(pools)
        assert buffer.num_sms == min(8, torch.cuda.get_device_properties(weights[0].device).multi_processor_count)
        assert not buffer.rdma_enabled and buffer.num_contexts == buffer.allocated_gin_contexts == 0
        with pytest.raises(ValueError, match="grad"):
            buffer.reduce_grad()
        for tensor, pool in zip((*weights, *scales), pools, strict=True):
            assert pool.local.shape == tensor.shape and pool.allocation_nbytes >= tensor.nbytes
            if isinstance(pool.shareable_handle, int):
                os.fstat(pool.shareable_handle)

        plan, _ = allocate_planning_outputs(buffer._require_ctx())
        # Request both slots from the preceding rank, in reverse expert order.
        ranks = torch.arange(world, device="cuda").roll(1)
        plan.experts_to_copy.copy_(ranks[:, None] * epn + torch.arange(epn, device="cuda").flip(0))
        kwargs = {}
        for idx, name in enumerate(("gate", "up", "down")):
            kwargs[f"local_{name}_weight"] = weights[idx]
            kwargs[f"{name}_prefetch_buffer"] = pools[idx]
            kwargs[f"local_{name}_scale"] = scales[idx]
            kwargs[f"{name}_scale_prefetch_buffer"] = pools[idx + 3]
        with pytest.raises(ValueError, match="tensors and pools together"):
            buffer.prefetch_weight(plan, **{**kwargs, "down_scale_prefetch_buffer": None})

        owner = (rank - 1) % world
        for epoch in range(2):
            for i, local in enumerate((*weights, *scales)):
                for expert in range(epn):
                    local[expert].view(torch.uint8).fill_((epoch + i + rank * epn + expert) % 256)
            # Warm the launchers, then replay against the same mappings with new inputs.
            if epoch == 0:
                raw = {k: v._rank_view() if isinstance(v, ExpertPool) else v for k, v in kwargs.items()}
                buffer.prefetch_weight(plan, **raw)
            else:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    buffer.prefetch_weight(plan, **kwargs)
                dist.barrier(group=group)
                graph.replay()
                torch.cuda.synchronize()
                del graph
            correct = torch.ones((), dtype=torch.bool, device="cuda")
            for i, pool in enumerate(pools):
                for slot, row in enumerate(pool.local.unbind()):
                    expected = (epoch + i + owner * epn + (epn - 1 - slot)) % 256
                    correct &= (row.view(torch.uint8) == expected).all()
            # Report any mismatch on every rank.
            dist.all_reduce(correct, op=dist.ReduceOp.MIN, group=group)
            assert correct.item(), f"incorrect remote pool bytes in epoch {epoch}"
        buffer.release_expert_pools(pools)
        buffer.prepare_expert_pools(pools)
    finally:
        buffer.destroy()


@pytest.mark.parametrize(
    ("weight", "scale"),
    [
        pytest.param(
            # 896 B (512+256+128), fused 3-weight launch
            ExpertSpec.from_gate_shape("fp8", (7, 128)),
            # 128 B, 256 B, 384 B bulk tail branches
            ExpertSpec(torch.float32, (8, 4), (16, 4), (24, 4)),
            id="bulk-128-256-384",
        ),
        pytest.param(
            # 640 B (512+128), fused 3-weight launch
            ExpertSpec.from_gate_shape("fp8", (5, 128)),
            # 128 B, 512 B, and 768 B (512+256)
            ExpertSpec(torch.float32, (8, 4), (32, 4), (48, 4)),
            id="bulk-512-tails-and-mixed-128b-multiples",
        ),
    ],
)
def test_prefetch_tail_bytes(dist_env, weight, scale):
    """Verify 128/256/384 B bulk tails and mixed bulk+scalar rows with unique words and sentinels."""
    rank, world = dist_env
    group = dist.group.WORLD
    epn, H = 3, 128

    def inputs(spec):
        return tuple(torch.empty((epn, *shape), dtype=spec.dtype, device="cuda") for shape in spec.shapes)

    def as_words(tensor):
        return tensor.view(torch.uint8).reshape(-1).view(torch.int32)

    def expected_words(nwords, epoch, tensor_id, owner_rank, local_expert):
        base = ((((epoch + 1) * 8 + tensor_id) * world + owner_rank) * epn + local_expert) * 1024
        return torch.arange(nwords, dtype=torch.int32, device="cuda") + base

    weights, scales = inputs(weight), inputs(scale)
    pools = [ExpertPool(t.shape, t.dtype, group) for t in (*weights, *scales)]
    buffer = Buffer(8, H, 1, world * epn, world, weight=weight, scale=scale, grad=None, group=group)
    try:
        buffer.prepare_expert_pools(pools)
        plan, _ = allocate_planning_outputs(buffer._require_ctx())
        kwargs = {}
        for idx, name in enumerate(("gate", "up", "down")):
            kwargs[f"local_{name}_weight"] = weights[idx]
            kwargs[f"{name}_prefetch_buffer"] = pools[idx]
            kwargs[f"local_{name}_scale"] = scales[idx]
            kwargs[f"{name}_scale_prefetch_buffer"] = pools[idx + 3]

        ranks = torch.arange(world, device="cuda")
        plans = (
            # slot 0: remote (rank - 1) expert 1; slot 1: local rank expert 2; slot 2: idle sentinel
            torch.stack([ranks.roll(1) * epn + 1, ranks * epn + 2, torch.full_like(ranks, -1)], dim=1),
            # slot 0: remote (rank + 1) expert 0; slot 1: remote (rank - 1) expert 2; slot 2: idle sentinel
            torch.stack([ranks.roll(-1) * epn + 0, ranks.roll(1) * epn + 2, torch.full_like(ranks, -1)], dim=1),
        )
        sentinels = (0x5A5A5A5A, 0x2D2D2D2D)

        for epoch, (table, sentinel) in enumerate(zip(plans, sentinels, strict=True)):
            plan.experts_to_copy.copy_(table)
            for tensor_id, local in enumerate((*weights, *scales)):
                for local_expert in range(epn):
                    words = as_words(local[local_expert])
                    words.copy_(expected_words(words.numel(), epoch, tensor_id, rank, local_expert))
            for pool in pools:
                as_words(pool.local).fill_(sentinel)
            torch.cuda.synchronize()
            dist.barrier(group=group)

            buffer.prefetch_weight(plan, **kwargs)
            torch.cuda.synchronize()

            correct = torch.ones((), dtype=torch.bool, device="cuda")
            for tensor_id, pool in enumerate(pools):
                for slot in range(epn):
                    expert = int(table[rank, slot].item())
                    actual = as_words(pool.local[slot])
                    if expert < 0:
                        expected = torch.full_like(actual, sentinel)
                    else:
                        owner_rank, local_expert = divmod(expert, epn)
                        expected = expected_words(actual.numel(), epoch, tensor_id, owner_rank, local_expert)
                    correct &= (actual == expected).all()
            dist.all_reduce(correct, op=dist.ReduceOp.MIN, group=group)
            assert correct.item(), f"prefetch tail byte mismatch in epoch {epoch}"
    finally:
        buffer.destroy()


def test_prefetch_waits_for_previous_pool_readers(multi_rank_env, monkeypatch):
    """Delay a reader while the owner starts the next push, in eager mode and replay."""
    rank, world = multi_rank_env
    spec = ExpertSpec.from_gate_shape("bf16", (128, 128))
    buffer = Buffer(4, 128, 1, world, world, weight=spec, grad=None)
    graph = torch.cuda.CUDAGraph()
    try:
        plan, _ = allocate_planning_outputs(buffer._require_ctx())
        # Rank 1 owns all the transfers. Idle ranks still participate in both barriers.
        plan.experts_to_copy.fill_(1)
        args = make_prefetch_args(rank, 1, 128, 128)
        names = ("gate", "up", "down")
        pools = [args[f"{name}_prefetch_buffer"] for name in names]
        buffer.prepare_expert_pools(pools)
        if rank == 1:
            # Exercise the alias fallback on one sender without overlapping actual data.
            monkeypatch.setattr("moonep.prefetch._pair_disjoint", lambda pairs: False)

        def update(epoch):
            for i, name in enumerate(names):
                args[f"local_{name}_weight"].fill_(rank + 4 * epoch + i)

        update(0)
        buffer.prefetch_weight(plan, **args)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            buffer.prefetch_weight(plan, **args)

        for epoch in (1, 2):
            dist.barrier()
            if rank == 0:
                time.sleep(0.05)
            # No collective between reading the old slots and pushing the new ones.
            previous = [pool.local.clone() for pool in pools]
            update(epoch)
            if epoch == 1:
                buffer.prefetch_weight(plan, async_finish=True, **args).wait()
            else:
                graph.replay()
            correct = torch.ones((), dtype=torch.bool, device="cuda")
            for i, pool in enumerate(pools):
                correct &= (previous[i] == 1 + 4 * (epoch - 1) + i).all()
                correct &= (pool.local == 1 + 4 * epoch + i).all()
            dist.all_reduce(correct, op=dist.ReduceOp.MIN)
            assert correct.item(), f"prefetch overwrote a previous reader in epoch {epoch}"
    finally:
        graph.reset()
        buffer.destroy()


def test_expert_inputs_require_128b_alignment(dist_env):
    """Reject 16 B-shifted expert tensors/pools/strides, while allowing EP=1 compact scales."""
    rank, world = dist_env
    group = dist.group.WORLD
    epn, H, I = 2, 128, 128
    weight = ExpertSpec.from_gate_shape("bf16", (I, H))
    grad = ExpertSpec("fp32")
    buffer = Buffer(8, H, 1, world * epn, world, weight=weight, grad=grad, group=group)
    try:
        plan, _ = allocate_planning_outputs(buffer._require_ctx())
        w_shape = (epn, I, H)
        w_elems = epn * I * H
        w_backing = torch.empty(w_elems + 64, dtype=torch.bfloat16, device="cuda")
        w_aligned = w_backing[:w_elems].view(w_shape)
        w_shifted = w_backing[8 : 8 + w_elems].view(w_shape)  # +16 B offset
        w_pool = ExpertPool(w_shape, torch.bfloat16, group)
        buffer.prepare_expert_pools([w_pool])
        w_view = w_pool._rank_view()
        w_pool_bad = w_view.as_strided(w_view.shape, w_view.stride(), storage_offset=8)
        with pytest.raises(ValueError, match="128-byte aligned"):
            buffer.prefetch_weight(
                plan,
                local_gate_weight=w_shifted,
                local_up_weight=w_aligned,
                local_down_weight=w_aligned,
                gate_prefetch_buffer=w_pool,
                up_prefetch_buffer=w_pool,
                down_prefetch_buffer=w_pool,
            )
        with pytest.raises(ValueError, match="128-byte aligned"):
            buffer.prefetch_weight(
                plan,
                local_gate_weight=w_aligned,
                local_up_weight=w_aligned,
                local_down_weight=w_aligned,
                gate_prefetch_buffer=w_pool_bad,
                up_prefetch_buffer=w_view,
                down_prefetch_buffer=w_view,
            )
        if world > 1:
            w_bad_stride = (w_view.stride(0) - 8, *w_view.stride()[1:])
            w_pool_bad_stride = w_view.as_strided(w_view.shape, w_bad_stride, storage_offset=0)
            with pytest.raises(ValueError, match="128-byte aligned"):
                buffer.prefetch_weight(
                    plan,
                    local_gate_weight=w_aligned,
                    local_up_weight=w_aligned,
                    local_down_weight=w_aligned,
                    gate_prefetch_buffer=w_pool_bad_stride,
                    up_prefetch_buffer=w_view,
                    down_prefetch_buffer=w_view,
                )

        g_backing = torch.empty(w_elems + 32, dtype=torch.float32, device="cuda")
        g_aligned = g_backing[:w_elems].view(w_shape)
        g_shifted = g_backing[4 : 4 + w_elems].view(w_shape)  # +16 B offset
        g_pool = ExpertPool(w_shape, torch.float32, group)
        buffer.prepare_expert_pools([g_pool])
        g_view = g_pool._rank_view()
        g_pool_bad = g_view.as_strided(g_view.shape, g_view.stride(), storage_offset=4)
        with pytest.raises(ValueError, match="128-byte aligned"):
            buffer.reduce_grad(
                plan,
                local_gate_grad=g_shifted,
                local_up_grad=g_aligned,
                local_down_grad=g_aligned,
                gate_reduce_buffer=g_pool,
                up_reduce_buffer=g_pool,
                down_reduce_buffer=g_pool,
            )
        with pytest.raises(ValueError, match="128-byte aligned"):
            buffer.reduce_grad(
                plan,
                local_gate_grad=g_aligned,
                local_up_grad=g_aligned,
                local_down_grad=g_aligned,
                gate_reduce_buffer=g_pool_bad,
                up_reduce_buffer=g_view,
                down_reduce_buffer=g_view,
            )
        if world > 1:
            g_bad_stride = (g_view.stride(0) - 4, *g_view.stride()[1:])
            g_pool_bad_stride = g_view.as_strided(g_view.shape, g_bad_stride, storage_offset=0)
            with pytest.raises(ValueError, match="128-byte aligned"):
                buffer.reduce_grad(
                    plan,
                    local_gate_grad=g_aligned,
                    local_up_grad=g_aligned,
                    local_down_grad=g_aligned,
                    gate_reduce_buffer=g_pool_bad_stride,
                    up_reduce_buffer=g_view,
                    down_reduce_buffer=g_view,
                )
    finally:
        buffer.destroy()

    # Reject non-128B-multiple expert projections at Buffer construction.
    with pytest.raises(ValueError, match="multiple of 128 bytes"):
        Buffer(
            8, 128, 1, world * epn, world,
            weight=ExpertSpec.from_gate_shape("fp8", (256, 128)),
            scale=ExpertSpec(torch.float32, (3, 4), (5, 4), (7, 4)),
            grad=None, group=group,
        )
    with pytest.raises(ValueError, match="multiple of 128 bytes"):
        Buffer(
            8, 16, 1, world * epn, world,
            weight=ExpertSpec.from_gate_shape("bf16", (16, 3)),
            grad=ExpertSpec("fp32"), group=group,
        )

    # EP=1 singleton rank dimension with 128B-multiple compact scales must be accepted.
    ep1_group = dist.new_group(ranks=[0])
    try:
        if rank == 0:
            w_spec = ExpertSpec.from_gate_shape("fp8", (256, 128))
            s_spec = ExpertSpec(torch.float32, (8, 4), (16, 4), (24, 4))
            ep1_weights = tuple(
                (torch.arange(epn * s[0] * s[1], device="cuda") % 251)
                .to(torch.uint8)
                .view(epn, *s)
                .view(w_spec.dtype)
                for s in w_spec.shapes
            )
            ep1_scales = tuple(torch.arange(epn * s[0] * s[1], dtype=torch.float32, device="cuda").view(epn, *s) for s in s_spec.shapes)
            ep1_pools = [ExpertPool(t.shape, t.dtype, ep1_group) for t in (*ep1_weights, *ep1_scales)]
            ep1_buf = Buffer(8, 128, 1, epn, 1, weight=w_spec, scale=s_spec, grad=None, group=ep1_group)
            try:
                ep1_buf.prepare_expert_pools(ep1_pools)
                ep1_plan, _ = allocate_planning_outputs(ep1_buf._require_ctx())
                ep1_plan.experts_to_copy.copy_(torch.tensor([[1, 0]], dtype=torch.int32, device="cuda"))
                ep1_kwargs = {}
                for idx, name in enumerate(("gate", "up", "down")):
                    ep1_kwargs[f"local_{name}_weight"] = ep1_weights[idx]
                    ep1_kwargs[f"{name}_prefetch_buffer"] = ep1_pools[idx]
                    ep1_kwargs[f"local_{name}_scale"] = ep1_scales[idx]
                    ep1_kwargs[f"{name}_scale_prefetch_buffer"] = ep1_pools[idx + 3]
                ep1_buf.prefetch_weight(ep1_plan, **ep1_kwargs)
                torch.cuda.synchronize()
                for local, pool in zip((*ep1_weights, *ep1_scales), ep1_pools, strict=True):
                    assert torch.equal(pool.local[0].view(torch.uint8), local[1].view(torch.uint8))
                    assert torch.equal(pool.local[1].view(torch.uint8), local[0].view(torch.uint8))
            finally:
                ep1_buf.destroy()
    finally:
        if rank == 0:
            dist.destroy_process_group(ep1_group)
        dist.barrier(group=group)


def test_prefetch_launcher_validates_queues_and_layout(dist_env):
    rank, world = dist_env
    spec = ExpertSpec.from_gate_shape("bf16", (128, 128))
    buffer = Buffer(4, 128, 1, world, world, weight=spec, grad=None)
    try:
        ctx = buffer._require_ctx()
        plan = torch.full((world, 1), -1, dtype=torch.int32, device="cuda")
        weight = torch.empty((1, 128, 128), dtype=torch.bfloat16, device="cuda")
        pool = ExpertPool(weight.shape, weight.dtype)
        view = buffer._expert_pool_view(pool)
        args = ((weight,) * 3, (view,) * 3, plan)
        kwargs = dict(
            rank=rank, num_sms=ctx["num_sms"], meta_buf=ctx["meta_buf"],
            meta_stride=ctx["meta_chunk_padded"], barrier_off=ctx["BARRIER_OFF"],
            grid_sync_bar=ctx["grid_sync_bar"],
        )
        with pytest.raises(TypeError, match="oki_queues"):
            launch_prefetch(*args, **kwargs)
        for invalid in (0, -1, True):
            with pytest.raises(ValueError, match="oki_queues"):
                launch_prefetch(*args, **kwargs, oki_queues=invalid)

        kwargs["oki_queues"] = ctx["oki_queues"]
        with pytest.raises(RuntimeError, match="meta_buf"):
            launch_prefetch(*args, **{**kwargs, "meta_buf": ctx["meta_buf"][:-1]})
        with pytest.raises(RuntimeError, match="128-byte aligned"):
            launch_prefetch(*args, **{**kwargs, "meta_stride": ctx["meta_chunk_padded"] - 1})

        bad_w = torch.empty((1, 16, 3), dtype=torch.bfloat16, device="cuda")
        bad_w_pool = torch.empty((world, *bad_w.shape), dtype=bad_w.dtype, device="cuda")
        with pytest.raises(ValueError, match="multiple of 128 bytes"):
            launch_prefetch((bad_w,) * 3, (bad_w_pool,) * 3, plan, **kwargs)
        bad_s = torch.empty((1, 3, 4), dtype=torch.float32, device="cuda")
        bad_s_pool = torch.empty((world, *bad_s.shape), dtype=bad_s.dtype, device="cuda")
        with pytest.raises(ValueError, match="multiple of 128 bytes"):
            launch_prefetch(*args, scales=((bad_s, bad_s_pool),), **kwargs)
    finally:
        buffer.destroy()


def test_pool_mapping_retry(dist_env, monkeypatch):
    from moonep import buffer as pool_module

    rank, world = dist_env
    group = dist.group.WORLD
    weights = (torch.empty((2, 128, 128), dtype=torch.bfloat16, device="cuda"),) * 3
    pool = ExpertPool(weights[0].shape, weights[0].dtype, group)
    buffer = Buffer(8, 128, 1, 2 * world, world, weight=ExpertSpec.from_tensors(*weights), grad=None, group=group)
    map_pool = pool_module._map_dist_tensor

    def fail_one_rank(*args):
        view = map_pool(*args)
        if rank == world - 1:
            raise RuntimeError("injected mapping failure")
        return view

    try:
        with monkeypatch.context() as patch:
            patch.setattr(pool_module, "_map_dist_tensor", fail_one_rank)
            with pytest.raises(RuntimeError, match="injected mapping failure|failed on EP rank"):
                buffer.prepare_expert_pools([pool])
        buffer.prepare_expert_pools([pool])
        assert buffer._expert_pool_view(pool).shape == (world, *pool.local.shape)
    finally:
        buffer.destroy()


def test_plan_requires_matching_real_expert_count(multi_rank_env):
    _, world = multi_rank_env
    spec = ExpertSpec.from_gate_shape("bf16", (128, 128))
    # The two layouts have the same padded table dimensions.
    with_count = Buffer(8, 128, 1, world + 1, world, weight=spec, grad=ExpertSpec("fp32"))
    other = Buffer(8, 128, 1, world * 2, world, weight=spec, grad=ExpertSpec("fp32"))
    try:
        plan, _ = allocate_planning_outputs(with_count._require_ctx())
        x = torch.zeros((8, 128), dtype=torch.bfloat16, device="cuda")
        for call in (lambda: other.dispatch(x, plan=plan), lambda: other.combine(plan),
                     lambda: other.prefetch_weight(plan), lambda: other.reduce_grad(plan)):
            with pytest.raises(ValueError, match="plan expert layout"):
                call()
    finally:
        other.destroy()
        with_count.destroy()


def test_buffer_rejects_fewer_experts_than_ranks():
    with pytest.raises(AssertionError, match="E >= EP"):
        Buffer(8, 128, 1, 3, 4, weight=ExpertSpec.from_gate_shape("bf16", (128, 128)), grad=None)


@pytest.mark.parametrize(("budget", "error"), [(True, TypeError), (1.5, TypeError), (0, ValueError), (-1, ValueError)])
def test_invalid_sm_budget(budget, error):
    with pytest.raises(error, match="num_sms"):
        api._sm_budget(budget)


def test_sm_budget_uses_device_limit():
    limit = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    assert api._sm_budget(None) == (min(8, limit), limit)
    with pytest.raises(ValueError, match="device SM count"):
        api._sm_budget(limit + 1)


def test_expert_layout_uses_group_rank(dist_env):
    rank, world = dist_env
    if world != 4:
        pytest.skip("requires two simultaneous two-rank EP groups")
    groups = [dist.new_group(ranks=pair) for pair in ([0, 1], [2, 3])]
    group = groups[rank // 2]
    experts = 4 if rank < 2 else 7
    buf = Buffer(8, 128, 1, experts, 2, group=group, weight=ExpertSpec.from_gate_shape("bf16", (128, 128)), grad=None)
    try:
        plan, ends = api.allocate_planning_outputs(buf._require_ctx())
        slots = (experts + 1) // 2
        local = (group.rank() + 1) * experts // 2 - group.rank() * experts // 2
        assert (plan.E, plan.R) == (experts, 2)
        assert plan.experts_to_copy.shape == (2, slots) and ends.numel() == local + slots
    finally:
        buf.destroy()
        dist.destroy_process_group(group)


@pytest.mark.parametrize("external", [False, True])
def test_stream_ordered_peer_publication(multi_rank_env, icn_allocator, external):
    rank, world = multi_rank_env
    device = torch.cuda.current_device()
    other = (device + 1) % torch.cuda.device_count()
    peer = (rank + 1) % world
    allocator = icn_allocator if external else None
    buf = Buffer(8, 128, 1, world, world, weight=ExpertSpec.from_gate_shape("bf16", (128, 128)),
                 grad=None, allocator=allocator)
    try:
        pool = ExpertPool((1, 32), torch.int32, allocator=allocator)
        buf.prepare_expert_pools([pool])
        view = buf._expert_pool_view(pool)
        seen = torch.empty((9, 32), dtype=torch.int32, device="cuda")
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for epoch in range(len(seen)):
                pool.local.fill_(epoch * world + rank)
                # The launcher must find the stream for the tensor's device
                # and restore the calling device after the driver invocation.
                with torch.cuda.device(other):
                    api.launch_inter_rank_sync(buf._require_ctx())
                    assert torch.cuda.current_device() == other
                seen[epoch].copy_(view[peer, 0])
                api.launch_inter_rank_sync(buf._require_ctx())
        stream.synchronize()
        expected = (torch.arange(len(seen), device="cuda", dtype=torch.int32) * world + peer)[:, None]
        torch.testing.assert_close(seen, expected.expand_as(seen), rtol=0, atol=0)
    finally:
        buf.destroy()
