"""Exercise the public MoonEP calls used in an MoE training step."""

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from moonep import Buffer, ExpertPool, ExpertSpec, MoonEPCommPlan, MoonEPHandle, api
from moonep.prefetch import prefetch_retile_nbytes
from tests.kernel_test_utils import assert_tensor_equal_all_ranks


_PROJECTIONS = ("gate", "up", "down")


def _pools(group, slots, tensors, allocator=None):
    pools = []
    for tensor in tensors:
        shape = (slots, *tensor.shape[1:])
        pool = ExpertPool(shape, tensor.dtype, group=group, allocator=allocator)
        # Built-in pools expose a shareable handle. With a custom allocator
        # the caller can compose the local weight and replica regions.
        if allocator is None:
            assert pool.shareable_handle is not None
        assert pool.local.shape == shape and pool.local.dtype == tensor.dtype
        assert pool.allocation_nbytes >= pool.local.nbytes
        pool.local.zero_()
        pools.append(pool)
    return pools


def _prefetch(buffer, plan, weights, pools):
    args = {}
    for name, weight, pool in zip(_PROJECTIONS, weights, pools, strict=True):
        args[f"local_{name}_weight"] = weight
        args[f"{name}_prefetch_buffer"] = pool
    return buffer.prefetch_weight(plan=plan, async_finish=True, **args)


def _factors(weights, pools, row_group):
    # Each expert computes x times the sum of the three weighted matrix means.
    # cu_seqlens lists local experts, then replicas. The final zero covers slack.
    factors = []
    for i, (weight, pool) in enumerate(zip(weights, pools, strict=True), 1):
        tables = torch.cat((weight, pool.local))
        factors.append(i * tables.float().mean(dim=(1, 2)))
    values = sum(factors)
    return torch.cat((values, values.new_zeros(1)))[row_group]


@pytest.mark.parametrize("external", [False, True], ids=["builtin", "framework"])
def test_training_roundtrip(dist_env, icn_allocator, external):
    """Run an uneven expert shard through forward and backward with overlap."""
    rank, world = dist_env
    if world < 2:
        pytest.skip("training contract needs peer expert traffic")
    group = dist.group.WORLD
    tokens, hidden, intermediate, topk = 32, 256, 128, 2
    experts = 2 * world + 1
    slots = (experts + world - 1) // world
    start, end = rank * experts // world, (rank + 1) * experts // world
    shapes = ((intermediate, hidden), (intermediate, hidden), (hidden, intermediate))
    local_ids = torch.arange(start, end, device="cuda")
    weights = [
        (local_ids % 4 + i).bfloat16()[:, None, None].expand(-1, *shape).contiguous()
        for i, shape in enumerate(shapes, 1)
    ]
    grads = [torch.full_like(w, i, dtype=torch.float32) for i, w in enumerate(weights, 1)]
    assert prefetch_retile_nbytes(weights[0][0].nbytes) == weights[0][0].nbytes

    # Allocate pools before choosing a microbatch size, then prepare them
    # on the first Buffer. Overlap can add secondary weight slots later.
    allocator = icn_allocator if external else None
    forward = _pools(group, slots, weights, allocator)
    reduce = _pools(group, slots, grads, allocator)
    buffer = Buffer(
        tokens, hidden, topk, experts, world, group=group, num_sms=None, token_padding=128,
        weight=ExpertSpec.from_tensors(*weights), grad=ExpertSpec.from_tensors(*grads), scale=None,
        allocator=allocator,
    )
    try:
        buffer.prepare_expert_pools(iter(forward + reduce))
        backward = _pools(group, slots, weights, allocator)
        for pool in backward:
            buffer.prepare_expert_pools([pool])

        # Both hot experts live on the last rank. Alternating their order makes
        # the router gradient sensitive to a lost top-k permutation.
        token = torch.arange(tokens, device="cuda")[:, None]
        ids = experts - 2 + (token + torch.arange(topk, device="cuda")) % 2
        counts = torch.bincount(ids.flatten(), minlength=experts)
        router = torch.tensor([1, 2], device="cuda").expand(tokens, -1).contiguous()
        x = ((token + torch.arange(hidden, device="cuda") + rank) % 3 - 1).bfloat16()
        dy = 1 - x
        origin = torch.cuda.current_stream()
        rows, routed, ends, plan, dispatch = buffer.dispatch(
            x, router.float(), ids.int(), counts.int(), async_finish=True,
        )
        prefetch = _prefetch(buffer, plan, weights, forward)
        dispatch.wait(stream=origin)
        prefetch.wait(stream=origin)
        assert isinstance(plan, MoonEPCommPlan) and plan.E == experts
        assert ends.shape == (end - start + slots,)
        row_index = torch.arange(rows.shape[0], device="cuda")
        row_group = (row_index[:, None] >= ends).sum(dim=1)
        factor = _factors(weights, forward, row_group)
        outputs = (rows.float() * (routed * factor)[:, None]).bfloat16()
        y, unused, combine = buffer.combine(plan=plan, hidden_nvsh=outputs, async_finish=True)
        combine.wait(stream=origin)
        assert unused is None

        # Combine backward reuses the forward plan, fetching weights into a
        # different pool before waiting on either operation.
        drows, no_weights, no_ends, saved, redispatch = buffer.dispatch(
            dy, plan=plan, async_finish=True,
        )
        refetch = _prefetch(buffer, plan, weights, backward)
        redispatch.wait(stream=origin)
        refetch.wait(stream=origin)
        assert no_weights is None and no_ends is None and saved is plan
        back_factor = _factors(weights, backward, row_group)
        dots = (drows.float() * rows.float()).sum(dim=1)
        dx_rows = (drows.float() * (routed * back_factor)[:, None]).bfloat16()
        group_ids = torch.arange(ends.numel(), device="cuda")
        contribution = torch.where(row_group[:, None] == group_ids, (dots * routed)[:, None], 0).sum(dim=0)
        local_count = end - start
        grad_args = {}
        for i, (name, grad, pool) in enumerate(zip(_PROJECTIONS, grads, reduce, strict=True), 1):
            per_group = (contribution * i / grad[0].numel())[:, None, None]
            grad.add_(per_group[:local_count])
            pool.local.copy_(per_group[local_count:])
            grad_args[f"local_{name}_grad"] = grad
            grad_args[f"{name}_reduce_buffer"] = pool
        dx, dr, combine_grad = buffer.combine(
            plan=plan, hidden_nvsh=dx_rows, route_weights_nvs=dots * back_factor, async_finish=True,
        )
        reduction = buffer.reduce_grad(plan=plan, async_finish=True, **grad_args)
        combine_grad.wait(stream=origin)
        # The deferred gradient queue may drain on another stream. Its second
        # wait releases the arguments held for the original allocation stream.
        consumer = torch.cuda.Stream()
        with torch.cuda.stream(consumer):
            reduction.wait(stream=consumer)
            reduction.wait(stream=origin)
            observed = [grad.clone() for grad in grads]
        origin.wait_stream(consumer)

        # Independent reference in source-token order. No plan indices are used.
        expected_factor = 6 * (ids % 4) + 14
        multiplier = (router * expected_factor).sum(dim=1, keepdim=True).float()
        inner = (x.float() * dy.float()).sum(dim=1, keepdim=True)
        all_ids = torch.arange(experts, device="cuda")
        totals = torch.where(ids[..., None] == all_ids, (inner * router)[..., None], 0).sum(dim=(0, 1))
        dist.all_reduce(totals, group=group)
        assert all(isinstance(h, MoonEPHandle) for h in (
            dispatch, prefetch, combine, redispatch, refetch, combine_grad, reduction,
        ))
        torch.testing.assert_close(y.float(), x.float() * multiplier, rtol=0, atol=0)
        torch.testing.assert_close(dx.float(), dy.float() * multiplier, rtol=0, atol=0)
        torch.testing.assert_close(dr, inner * expected_factor, rtol=0, atol=0)
        for i, grad in enumerate(observed, 1):
            expected = i + totals[start:end] * i / grad[0].numel()
            torch.testing.assert_close(grad, expected[:, None, None].expand_as(grad), rtol=0, atol=0)
        buffer.release_expert_pools(backward)
        buffer.release_expert_pools(forward + reduce)
    finally:
        buffer.destroy()


def test_overlapping_gradient_views(multi_rank_env):
    """Locally overlapping projections still take one barrier on every rank."""
    rank, world = multi_rank_env
    h = 128
    spec = ExpertSpec.from_gate_shape("bf16", (h, h))
    buf = Buffer(4, h, 1, world, world, weight=spec, grad=ExpertSpec("fp32"))
    try:
        ids = torch.zeros((4, 1), dtype=torch.int32, device="cuda")
        counts = torch.zeros(world, dtype=torch.int32, device="cuda")
        counts[0] = 4
        x = torch.ones((4, h), dtype=torch.bfloat16, device="cuda")
        _, _, _, plan = buf.dispatch(x, topk_experts_sk=ids, tokens_per_expert=counts)
        # Offset the output by a full four-stripe transaction on rank zero.
        # Different CTAs own successive 512-element intervals.
        size = h * h
        offset = 512 if rank == 0 else size
        storage = torch.zeros(size + offset, dtype=torch.float32, device="cuda")
        down = torch.zeros((1, h, h), dtype=torch.float32, device="cuda")
        grads = [storage[:size].view_as(down), storage[offset:].view_as(down), down]
        pools = _pools(dist.group.WORLD, 1, grads)
        buf.prepare_expert_pools(pools)
        args = {}
        for i, (name, grad, pool) in enumerate(zip(_PROJECTIONS, grads, pools, strict=True), 1):
            args[f"local_{name}_grad"] = grad
            args[f"{name}_reduce_buffer"] = pool
            pool.local.fill_(i)
        torch.cuda.synchronize()
        dist.barrier()
        buf.reduce_grad(plan, **args)
        expected = torch.zeros_like(storage)
        copies = world - 1 if rank == 0 else 0
        expected[:size] += copies
        expected[offset:] += 2 * copies
        torch.testing.assert_close(storage, expected, rtol=0, atol=0)
        torch.testing.assert_close(down, torch.full_like(down, 3 * copies), rtol=0, atol=0)
    finally:
        buf.destroy()


def test_prefetch_rejects_overlapping_source_and_replica(multi_rank_env):
    rank, world = multi_rank_env
    spec = ExpertSpec.from_gate_shape("bf16", (128, 128))
    buf = Buffer(4, 128, 1, world, world, weight=spec, grad=None)
    try:
        ids = torch.full((4, 1), rank, dtype=torch.int32, device="cuda")
        counts = torch.zeros(world, dtype=torch.int32, device="cuda")
        counts[rank] = 4
        x = torch.ones((4, 128), dtype=torch.bfloat16, device="cuda")
        _, _, _, plan = buf.dispatch(x, topk_experts_sk=ids, tokens_per_expert=counts)
        pool = ExpertPool((1, 128, 128), torch.bfloat16)
        with pytest.raises(ValueError, match="must not overlap"):
            _prefetch(buf, plan, [pool.local] * 3, [pool] * 3)
    finally:
        buf.destroy()


def test_plan_requires_matching_topk(multi_rank_env):
    _, world = multi_rank_env
    spec = ExpertSpec.from_gate_shape("bf16", (128, 128))
    source = Buffer(4, 128, 2, world, world, weight=spec, grad=None)
    target = Buffer(8, 128, 1, world, world, weight=spec, grad=None)
    try:
        x = torch.ones((4, 128), dtype=torch.bfloat16, device="cuda")
        ids = torch.zeros((4, 2), dtype=torch.int32, device="cuda")
        counts = torch.zeros(world, dtype=torch.int32, device="cuda")
        counts[0] = 8
        rows, _, _, plan = source.dispatch(x, topk_experts_sk=ids, tokens_per_expert=counts)
        assert rows.shape == target.hidden_nvsh_buffer_view.shape
        with pytest.raises(ValueError, match="plan token layout"):
            target.combine(plan=plan, hidden_nvsh=rows)
    finally:
        target.destroy()
        source.destroy()


def _top1_buffer(world, num_sms=None):
    spec = ExpertSpec.from_gate_shape("bf16", (128, 128))
    return Buffer(4, 128, 1, world, world, num_sms=num_sms, weight=spec, grad=None)


def _top1_routes(world, dest):
    ids = torch.full((4, 1), dest, dtype=torch.int32, device="cuda")
    counts = torch.zeros(world, dtype=torch.int32, device="cuda")
    counts[dest] = 4
    return ids, counts


def test_buffer_rejects_different_num_sms(multi_rank_env):
    rank, world = multi_rank_env
    buf = None
    try:
        with pytest.raises(ValueError, match="num_sms"):
            buf = _top1_buffer(world, num_sms=1 + rank % 2)
    finally:
        if buf is not None:
            buf.destroy()


def test_top1_combine_mixed_zero_copy(multi_rank_env):
    """A rank staging its result must publish it before peers gather it."""
    rank, world = multi_rank_env
    peer = (rank + 1) % world
    buf = _top1_buffer(world)
    try:
        x = torch.full((4, 128), 2 * rank + 1, dtype=torch.bfloat16, device="cuda")
        ids, counts = _top1_routes(world, peer)
        # Run a uniform warmup first. Fail here instead of waiting for a missing
        # peer signal if the zero-copy branch starts skipping the first barrier.
        rows, _, _, plan = buf.dispatch(x, None, ids, counts, zero_copy=True)
        with patch.object(api, "launch_inter_rank_sync", wraps=api.launch_inter_rank_sync) as sync:
            buf.combine(plan, rows, zero_copy=True)
            sync.assert_called_once()

        for step in range(2):
            inplace = rank % 2 == step
            rows, _, _, plan = buf.dispatch(x, None, ids, counts, zero_copy=inplace)
            rows[:4].add_(rank + 1 + step)
            out, _, done = buf.combine(plan, rows, zero_copy=inplace, async_finish=True)
            done.wait()
            expected = x + (peer + 1 + step)
            assert_tensor_equal_all_ranks("mixed zero-copy combine", out, expected, rank, world)

        # Keep hidden rows in place on every rank and vary only router staging.
        weights = torch.arange(1, 5, device="cuda", dtype=torch.float32).view(4, 1)
        alias = rank % 2 == 0
        rows, gates, _, plan = buf.dispatch(
            x, weights, ids, counts, zero_copy=True, router_weights_zero_copy=alias,
        )
        if not alias:
            gates = gates._neg_view()
        _, gathered, _ = buf.combine(
            plan, rows, gates, zero_copy=True, router_weights_zero_copy=alias,
        )
        expected = weights if peer % 2 == 0 else -weights
        assert_tensor_equal_all_ranks("mixed router staging", gathered, expected, rank, world)
    finally:
        buf.destroy()


def test_dispatch_weights_after_rank_local_omission(multi_rank_env):
    """Skipping local weights on one call must preserve the next peer transfer."""
    rank, world = multi_rank_env
    buf = _top1_buffer(world)
    try:
        x = torch.ones((4, 128), dtype=torch.bfloat16, device="cuda")
        buf.router_weight_buffer_view.fill_(-1)
        weights = torch.arange(1, 5, dtype=torch.float32, device="cuda")
        first = -weights[:, None] if rank % 2 == 0 else None
        buf.dispatch(x, first, *_top1_routes(world, rank))

        # Four tokens go to one expert in source order (no 17-column wrap).
        sent = (weights + 4 * rank).view(4, 1)
        _, received, _, _ = buf.dispatch(x, sent, *_top1_routes(world, (rank + 1) % world))
        expected = weights + 4 * ((rank - 1) % world)
        assert_tensor_equal_all_ranks("peer router weights", received[:4], expected, rank, world)
    finally:
        buf.destroy()
