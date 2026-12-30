"""Torch CPU reference for single-domain MoonEP planning."""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from moonep.rail_plan import RailPlan
from tests import prefetch_heuristic


@dataclass(frozen=True)
class ReferenceDedupPlan:
    """Reference dup structures for the dispatch builder.

    The production builder allocates the compact prefixes with per-warp
    atomicAdds, so its ``dup_groups`` / ``dup_loffs`` ordering is not stable
    run-to-run; this reference uses a deterministic order and tests must
    compare group *sets* (see ``kernel_test_utils.dedup_plan_semantic_errors``),
    never element order.
    """

    dup_groups: torch.Tensor   # [NvS, 3] (primary_loff, dup_start, dup_n)
    dup_loffs: torch.Tensor    # [NvS]
    dup_counts: torch.Tensor   # [2] (n_groups, n_dup_loffs)


def validate_allocation(counts, allocation, domain_size, capacity, *, quotas=None):
    counts = torch.as_tensor(counts, dtype=torch.int64, device="cpu")
    raw = torch.as_tensor(allocation, device="cpu")
    if raw.ndim != 2 or not torch.equal(raw, raw.round()):
        raise ValueError("allocation must be an integer [R, E] matrix")
    allocation = raw.to(torch.int64)
    R, E = allocation.shape
    if quotas is not None:
        cap_vec = torch.as_tensor(quotas, dtype=torch.int64, device="cpu")
        if cap_vec.shape != (R,) or (cap_vec < 0).any() or (cap_vec > capacity).any():
            raise ValueError("invalid per-rank quotas")
        cap_exceeded = (allocation.sum(1) > cap_vec).any()
    else:
        cap_exceeded = (allocation.sum(1) > capacity).any()
    if (
        E != counts.numel()
        or R < 1
        or E % R
        or domain_size < 1
        or R % domain_size
        or capacity < 1
        or (counts < 0).any()
        or (allocation < 0).any()
        or not torch.equal(allocation.sum(0), counts)
        or cap_exceeded
    ):
        raise ValueError("invalid topology, token conservation or rank capacity")
    epn = E // R
    copies = torch.full((R, epn), -1, dtype=torch.int32, device=allocation.device)
    owners = torch.arange(E, device=allocation.device) // epn
    recipients, experts = torch.where(
        (allocation > 0) & (torch.arange(R, device=allocation.device)[:, None] != owners)
    )
    lengths = torch.bincount(recipients, minlength=R)
    if (lengths > epn).any():
        raise ValueError("extra expert slots exceeded")
    starts = lengths.cumsum(0) - lengths
    slots = torch.arange(len(experts), device=allocation.device) - starts[recipients]
    copies[recipients, slots] = experts.to(torch.int32)
    return copies


def plan_prefetch(counts, ranks, domain_size, capacity=None, *, quotas=None):
    """Build a CPU placement and local two-stage relay flags from global expert counts."""
    raw = torch.as_tensor(counts, device="cpu")
    if (
        type(ranks) is not int
        or type(domain_size) is not int
        or ranks < 1
        or domain_size < 1
        or ranks % domain_size
        or raw.ndim != 1
        or not raw.numel()
        or raw.numel() % ranks
    ):
        raise ValueError("expected equal-size expert groups and domains")
    if raw.is_complex() or raw.dtype == torch.bool:
        raise ValueError("counts must be nonnegative integers")
    counts = raw.long()
    if (counts < 0).any() or (
        raw.is_floating_point() and not torch.equal(raw, counts.to(raw.dtype))
    ):
        raise ValueError("counts must be nonnegative integers")
    total = int(counts.sum())
    quota_vec = None
    if quotas is not None:
        q_raw = torch.as_tensor(quotas, device="cpu")
        if (
            q_raw.is_complex()
            or q_raw.dtype == torch.bool
            or q_raw.ndim != 1
            or q_raw.numel() != ranks
        ):
            raise ValueError("quotas must be a 1D nonnegative integer vector of length ranks")
        quota_vec = q_raw.long()
        if (quota_vec < 0).any() or (
            q_raw.is_floating_point() and not torch.equal(q_raw, quota_vec.to(q_raw.dtype))
        ):
            raise ValueError("quotas must be nonnegative integers")
        if capacity is None:
            capacity = max(1, int(quota_vec.max()))
        if (
            type(capacity) is not int
            or capacity < 1
            or (quota_vec > capacity).any()
            or total > int(quota_vec.sum())
        ):
            raise ValueError("invalid per-rank quotas or capacity")
        if (ranks - 1) * int(quota_vec.max()) > int(quota_vec.sum()):
            raise ValueError(
                f"token quotas violate (R - 1) * max(quotas) <= sum(quotas): "
                f"{ranks - 1} * {int(quota_vec.max())} > {int(quota_vec.sum())}"
            )
    else:
        if capacity is None:
            capacity = max(1, (total + ranks - 1) // ranks)
        if type(capacity) is not int or capacity < 1 or total > capacity * ranks:
            raise ValueError("invalid rank capacity")

    with torch.device("cpu"):
        allocation = prefetch_heuristic.plan_allocation(
            counts.reshape(ranks, -1), domain_size, capacity, quotas=quota_vec,
        )
        copies = validate_allocation(
            counts, allocation, domain_size, capacity, quotas=quota_vec
        )
        two_stage = prefetch_heuristic.local_two_stage(copies, domain_size)
    return RailPlan(allocation, copies, two_stage, domain_size)


def planning_tables(allocation, copies, padding):
    R, E = allocation.shape
    epn = E // R
    offsets = torch.zeros((R, E), dtype=torch.int64)
    ends = torch.zeros((R, 2 * epn), dtype=torch.int32)
    zeros = torch.zeros((R, 2 * epn, 2), dtype=torch.int32)
    for r in range(R):
        start = 0
        for slot, e in enumerate(list(range(r * epn, (r + 1) * epn)) + copies[r].tolist()):
            count = int(allocation[r, e]) if e >= 0 else 0
            padded = (count + padding - 1) // padding * padding
            if e >= 0:
                offsets[r, e] = start
            if padded > count:
                zeros[r, slot] = torch.tensor([start + count, padded - count])
            start += padded
            ends[r, slot] = start
    return offsets, ends, zeros


def route_tokens(topk, counts_by_rank, allocation, offsets, rank, domain_size, slots):
    """Stable ordinal routing with a 17-column interleave."""
    flat = topk.cpu().flatten().long()
    R, E = allocation.shape
    if (flat < 0).any() or (flat >= E).any():
        raise ValueError("expert index out of range")
    local_counts = torch.bincount(flat, minlength=E)
    if not torch.equal(local_counts, counts_by_rank[rank]):
        raise ValueError("tokens_per_expert disagrees with routing")
    source_order = [
        d * domain_size + l
        for l in range(domain_size)
        for d in range(R // domain_size)
    ]
    prefix = counts_by_rank[source_order].cumsum(0)
    position = source_order.index(rank)
    previous = prefix[position - 1] if position else torch.zeros(E, dtype=torch.int64)
    totals = prefix[-1]
    order = torch.argsort(flat, stable=True)
    starts = local_counts.cumsum(0) - local_counts
    ordinal = torch.empty_like(flat)
    ordinal[order] = torch.arange(len(flat)) - torch.repeat_interleave(starts, local_counts)
    ordinal += previous[flat]
    rows, tail = totals[flat] // 17, totals[flat] % 17
    column = ordinal % 17
    ordinal = column * rows + torch.minimum(column, tail) + ordinal // 17
    cumulative = allocation.cumsum(0).T.contiguous()
    raw = torch.empty_like(flat)
    for e in torch.where(local_counts > 0)[0].tolist():
        ids = order[int(starts[e]):int(starts[e] + local_counts[e])]
        dest = torch.searchsorted(cumulative[e], ordinal[ids], right=True)
        before = torch.where(dest > 0, cumulative[e, (dest - 1).clamp_min(0)], 0)
        raw[ids] = dest * slots + offsets[dest, e] + ordinal[ids] - before
    values = raw.reshape(topk.shape).clone()
    ranks = raw.reshape(topk.shape) // slots
    for k in range(1, topk.shape[-1]):
        duplicate = (ranks[:, :k] == ranks[:, k, None]).any(1)
        values[duplicate, k] = -values[duplicate, k] - 1
    return values.flatten().to(torch.int32)


def build_reference_dedup_plan(gathered_dst, rank, S, K, NvS, device):
    """Build destination-side duplicate groups from canonical source routes."""
    groups, duplicates = [], []
    tail = 0
    for routes in gathered_dst:
        raw = torch.where(routes >= 0, routes, -routes - 1).reshape(S, K).long()
        hit = raw // NvS == rank
        count = hit.sum(1)
        first = hit.long().argmax(1)
        selected = count > 1
        n = count[selected] - 1
        primary = raw.gather(1, first[:, None])[:, 0][selected] % NvS
        starts = n.cumsum(0) - n + tail
        groups.append(torch.stack((primary, starts, n), dim=1))
        duplicate = hit & selected[:, None] & (torch.arange(K)[None] != first[:, None])
        duplicates.append(raw[duplicate] % NvS)
        tail += int(n.sum())
    g = torch.cat(groups).to(torch.int32)
    d = torch.cat(duplicates).to(torch.int32)
    dup_groups = torch.zeros((NvS, 3), dtype=torch.int32)
    dup_loffs = torch.zeros((NvS,), dtype=torch.int32)
    dup_groups[:len(g)].copy_(g)
    dup_loffs[:len(d)].copy_(d)
    dup_counts = torch.tensor([len(g), len(d)], dtype=torch.int32)
    return ReferenceDedupPlan(
        dup_groups=dup_groups.to(device),
        dup_loffs=dup_loffs.to(device),
        dup_counts=dup_counts.to(device),
    )


def launch_planning_torch_reference(ctx, topk_experts, tokens_per_expert):
    rank = int(ctx["rank"])
    R = int(ctx["R"])
    E = int(ctx["E"])
    real = int(ctx.get("num_experts", E))
    slots = (real + R - 1) // R
    if E != R * slots or tokens_per_expert.numel() != real:
        raise ValueError("expected one count per real expert and ceil(real/R) slots per rank")
    S = int(ctx["S"])
    K = int(ctx["K"])
    N = S * K
    CAP = int(ctx["NvS_capacity"])
    NvS = int(ctx.get("NvS", CAP))
    token_padding = int(ctx.get("token_padding", 1))
    group = ctx.get("group")
    dev = tokens_per_expert.device

    topk = topk_experts.reshape(S, K)
    tpe = tokens_per_expert.reshape(real)
    if R > 1:
        gathered = [torch.empty_like(tpe) for _ in range(R)]
        dist.all_gather(gathered, tpe, group=group)
        counts = torch.stack(gathered).cpu().long()
    else:
        counts = tpe.reshape(1, E).cpu().long()

    if not (counts.sum(1) == N).all():
        raise ValueError("each source rank must provide S*K routed entries")

    if real != E:
        # Invert the home intervals [r * real // R, (r + 1) * real // R)
        # independently of the device tables. Each short shard leaves a hole.
        ids = torch.arange(real, device="cpu")
        owners = ((ids + 1) * R - 1) // real
        to_slot = owners * slots + ids - owners * real // R
        topk = topk.cpu().long()
        if (topk < 0).any() or (topk >= real).any():
            raise ValueError("expert index out of range")
        topk = to_slot[topk]
        padded = counts.new_zeros((R, E))
        padded[:, to_slot] = counts
        counts = padded

    quotas = ctx.get("rank_token_quotas")
    quotas_cpu = quotas.cpu() if quotas is not None else None
    rail = plan_prefetch(counts.sum(0), R, R, CAP, quotas=quotas_cpu)

    offsets, ends, zeros = planning_tables(
        rail.allocation, rail.experts_to_copy, token_padding
    )
    # Only the local cumulative lengths omit unused home slots. Replica
    # slots, zero-fill ranges and rail metadata retain their full width.
    local = (rank + 1) * real // R - rank * real // R
    cu = torch.cat((ends[rank, :local], ends[rank, slots:]))
    dst = route_tokens(topk, counts, rail.allocation, offsets, rank, R, NvS)

    dst_dev = dst.to(dev)
    if R > 1:
        gathered_dst = [torch.empty_like(dst_dev) for _ in range(R)]
        dist.all_gather(gathered_dst, dst_dev, group=group)
        destinations = torch.stack(gathered_dst).cpu()
    else:
        destinations = dst.unsqueeze(0).cpu()

    ref_dedup_plan = build_reference_dedup_plan(destinations, rank, S, K, NvS, dev)
    rail_dev = RailPlan(
        rail.allocation.to(dev),
        rail.experts_to_copy.to(dev),
        rail.two_stage.to(dev),
        rail.domain_size,
    )
    return (
        dst_dev,
        cu.to(dev),
        rail.experts_to_copy.to(dev),
        zeros[rank].to(dev),
        rail_dev,
        ref_dedup_plan,
    )
