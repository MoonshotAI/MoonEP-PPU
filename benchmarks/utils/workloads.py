"""Build the inputs and callable for one PPU communication measurement."""

from collections.abc import Callable, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import partial

import torch
import torch.distributed as dist

from moonep import Buffer, ExpertPool, ExpertSpec, RailPlan, _C
from moonep.combine import launch_combine
from moonep.combine_prologue import launch_combine_prologue
from moonep.dispatch import launch_dispatch
from moonep.dispatch_epilogue import launch_dispatch_epilogue
from moonep.expert_layout import _expert_range
from moonep.grad_reduce import _supports_sb
from moonep.memory import SB_PREFETCH_FLAG_SLOTS, SB_REDUCE_FLAG_SLOTS
from moonep.planning import allocate_planning_outputs, launch_planning
from moonep.sync import launch_inter_rank_sync
from tests.generate_topk_routing import generate_topk_routing
from tests.prefetch_heuristic import local_two_stage


@dataclass(frozen=True)
class Operation:
    run: Callable[[], object]
    logical_bytes: float  # Per-rank means can be fractional.
    prepare: Callable[[], None] | None = None
    verify: Callable[[Callable, object], None] | None = None
    extra_metrics: dict[str, object] | None = None


def _expert_edges(copies):
    """Count every remote slot. Preserve rank order for relay stripe assignment."""
    ranks, slots = copies.shape
    experts = ranks * slots
    sends, receives = [0] * ranks, [0] * ranks
    targets = {}
    self_copies = set()
    for rank, row in enumerate(copies.tolist()):
        for expert in row:
            if not 0 <= expert < experts:
                continue
            owner = expert // slots
            if owner == rank:
                self_copies.add(expert)
                continue
            sends[owner] += 1
            receives[rank] += 1
            targets.setdefault(expert, []).append(rank)
    return sends, receives, targets, self_copies


def _prefetch_uses_relays(candidates, sends, max_recv, slots, row_bytes):
    """Mirror the OKI group decision in 1/256 expert units before counting actual bytes."""
    scores = [n * 256 for n in sends]
    for expert, peers in candidates.items():
        fan = len(peers)
        scores[expert // slots] -= (fan - 1) * 256
        relay_tx = (256 * (fan - 1) + fan // 2) // fan
        for peer in peers:
            scores[peer] += relay_tx
    direct_peak = max(max(sends), max_recv) * 256
    relay_peak = max(max(scores), max_recv * 256)
    saved = max(0, direct_peak - relay_peak) * sum(row_bytes) // 256
    return saved >= _C.oki_sb_min_saved_bytes(len(sends), len(row_bytes))


def estimate_expert_comm_bytes(
    experts_to_copy: torch.Tensor,
    two_stage: torch.Tensor | None,
    proj_row_bytes: Sequence[int],
    *,
    direction: str = "prefetch",
    stripe_align: int | None = None,
    num_sms: int = 8,
    single_batch: bool = True,
    sb_flag_slots: int | None = None,
) -> dict[str, int]:
    """Estimate max_r max(TX[r], RX[r]) under the selected kernel's schedule.

    The benchmark uses independent pools, so prefetch normally has a single
    batch on every rank. Pass single_batch=False for a split collective.
    """
    if direction not in ("prefetch", "grad_reduce"):
        raise ValueError(f"unknown direction {direction!r}")
    prefetch = direction == "prefetch"
    if stripe_align is None:
        stripe_align = 128 if prefetch else 512
    if sb_flag_slots is None:
        sb_flag_slots = SB_PREFETCH_FLAG_SLOTS if prefetch else SB_REDUCE_FLAG_SLOTS
    ranks, slots = experts_to_copy.shape
    sends, receives, targets, self_copies = _expert_edges(experts_to_copy)
    max_recv = max(receives, default=0)
    row_bytes = tuple(int(b) for b in proj_row_bytes)
    if prefetch:
        supported = (
            single_batch and 3 <= ranks <= _C.OKI_MAX_WORLD_SIZE
            and ranks * slots <= _C.OKI_SB_MAX_EXPERTS and slots <= _C.OKI_SB_MAX_TASKS
            and sb_flag_slots >= 2 * slots
        )
    else:
        supported = all(
            b % stripe_align == 0 and _supports_sb(ranks, slots, b // 4, num_sms, sb_flag_slots)
            for b in row_bytes
        )

    relays = {}
    if supported and two_stage is not None:
        flags = two_stage.reshape(-1).tolist()
        # Repeated remote peers force direct transfers. A local copy only
        # disqualifies gradient reduction, which updates relay slots in place.
        relays = {
            e: peers for e, peers in targets.items()
            if flags[e] and len(peers) >= 2 and len(set(peers)) == len(peers)
            and (prefetch or e not in self_copies)
        }
        if prefetch and relays and not _prefetch_uses_relays(relays, sends, max_recv, slots, row_bytes):
            relays.clear()

    # Each remote slot receives one expert. A two-stage owner sends one copy,
    # and each relay forwards its assigned bytes to the other fan - 1 peers.
    total = sum(row_bytes)
    tx = [n * total for n in sends]
    for expert, peers in relays.items():
        fan = len(peers)
        tx[expert // slots] -= (fan - 1) * total
        for p, size in enumerate(row_bytes):
            if prefetch and size <= _C.OKI_SMALL_PROJ_BYTES:
                tx[peers[p % fan]] += (fan - 1) * size
                continue
            units = size // stripe_align
            for j, peer in enumerate(peers):
                length = units * (j + 1) // fan - units * j // fan
                tx[peer] += (fan - 1) * length * stripe_align
    max_tx, max_rx = max(tx, default=0), max_recv * total
    if not prefetch:
        max_tx, max_rx = max_rx, max_tx
    return dict(
        logical_bytes=max(max_tx, max_rx),
        max_tx_bytes=max_tx,
        max_rx_bytes=max_rx,
        two_stage_experts=len(relays),
        max_recv=max_recv,
        max_send=max(sends, default=0),
    )


def _quantized_specs(h, hp, dtype):
    def scale(rows, cols):
        # One scale per 32 values, padded to whole 128 x 4 scale tiles.
        return ((rows + 127) // 128 * 128, (cols + 127) // 128 * 4)

    gate = scale(hp, h)
    return (ExpertSpec.from_gate_shape(dtype, (hp, h // 2 if dtype == "mxfp4" else h)),
            ExpertSpec(torch.uint8, gate, gate, scale(h, hp)))


@contextmanager
def workload(case, args, group):
    """Hold one routing plan per case. Release graphs before advancing to the next op."""
    buffer = Buffer(
        case.S, case.H, case.K, case.E, case.ep, num_sms=args.num_sms, group=group,
        token_padding=args.padding, weight=ExpertSpec.from_gate_shape("bf16", (case.Hp, case.H)),
        grad=ExpertSpec("fp32") if "grad_reduce" in args.operators else None,
    )
    try:
        with ExitStack() as resources:
            yield _Workload(case, args, group, buffer, resources)
    finally:
        buffer.destroy()


class _Workload:
    def __init__(self, case, args, group, buffer, resources):
        self.case, self.args, self.group = case, args, group
        self.buffer, self.resources = buffer, resources
        self.ctx = buffer._require_ctx()
        self.rank = dist.get_rank(group)
        self.slots = (case.E + case.ep - 1) // case.ep
        self.local = len(_expert_range(case.E, case.ep, self.rank))
        self.payload = case.S * case.K * case.H * 2
        device = torch.device("cuda", torch.cuda.current_device())
        self.routes, self.counts = generate_topk_routing(
            case.S, case.K, case.E, case.ep, case.bias, device, args.seed, rank=self.rank,
        )
        # Even after summing K <= 32 copies, these integers are exact in BF16.
        gen = torch.Generator(device=device).manual_seed(args.seed + self.rank)
        self.x = torch.randint(1, 8, (case.S, case.H), device=device,
                               dtype=torch.int32, generator=gen).bfloat16()
        self.weights = torch.rand((case.S, case.K), device=device, dtype=torch.float32, generator=gen)
        # Only retain full-size immutable references for dispatch checks or staging.
        keep_rows = any(op.startswith(("dispatch_", "combine_")) for op in args.operators)
        rows, gates, self.ends, self.plan = buffer.dispatch(
            self.x, self.weights, self.routes, self.counts,
            zero_copy=not keep_rows, router_weights_zero_copy=not keep_rows,
        )
        if keep_rows:
            self.rows, self.gates = rows, gates
        self.used_rows = int(self.ends[-1].item())
        self.expert_plan = self.plan if args.nremote is None else self._owner_plan()
        self.stats = self._stats()

    def _owner_plan(self):
        """Push every local expert of one owner to the next nremote ranks."""
        c, owner, n = self.case, self.args.owner_rank, self.args.nremote
        if not 0 <= owner < c.ep or not 0 <= n < c.ep:
            raise ValueError("--owner-rank and --nremote must be in [0, ep)")
        count = len(_expert_range(c.E, c.ep, owner))
        table = torch.full((c.ep, self.slots), -1, dtype=torch.int32)
        for i in range(1, n + 1):
            # The PPU transfer kernels address padded owner slots, even for uneven E.
            table[(owner + i) % c.ep, :count] = owner * self.slots + torch.arange(count)
        two_stage = local_two_stage(table, c.ep).to(self.x.device)
        table_dev = table.to(self.x.device)
        rail = RailPlan(None, table_dev, two_stage, c.ep, slot_counts=self.plan.rail.slot_counts)
        # Only expert transfers use this synthetic table. Token routing stays intact.
        return replace(self.plan, experts_to_copy=table_dev, rail=rail)

    def _stats(self):
        c = self.case
        loads = self.counts.long()
        dist.all_reduce(loads, group=self.group)
        sends, receives, _, _ = _expert_edges(self.plan.experts_to_copy)
        local = torch.stack(((self.plan.dst < 0).sum(), *self.plan.dup_counts.long(),
                             self.plan.zero_fill_ranges[:, 1].sum()))
        dist.all_reduce(local, group=self.group)
        dedup, groups, duplicates, padding = local.tolist()
        return dict(
            epn=self.slots, NvS=self.plan.NvS,
            max_recv=max(receives), max_send=max(sends),
            two_stage_experts=int(self.plan.rail.two_stage.sum().item()),
            max_tx_bytes=0, max_rx_bytes=0,
            load_max_mean=loads.max().item() * c.E / (c.ep * c.S * c.K),
            dedup_ratio=dedup / (c.ep * c.S * c.K),
            dup_group_count=groups / c.ep, dup_loff_count=duplicates / c.ep,
            zero_pad_rows=padding / c.ep,
        )

    def _check(self, valid, label):
        flag = torch.tensor(int(valid), device=self.x.device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.group)
        if not flag.item():
            raise AssertionError(f"{label} output mismatch")

    def operator(self, name, scope):
        # Release the previous operator's pools before allocating weights or gradients.
        self.resources.close()
        if name == "planning":
            scratch, ends = allocate_planning_outputs(self.ctx)
            run = partial(launch_planning, self.ctx, self.routes, self.counts, ends, scratch)

            def verify(replay, result):
                self._check(torch.equal(scratch.dst, self.plan.dst) and torch.equal(ends, self.ends), name)

            return Operation(run, 0, verify=verify)
        if name.startswith("prefetch") or name == "grad_reduce":
            return self._expert_op(name, scope)
        if name in ("dispatch_fwd", "dispatch_bwd"):
            return self._dispatch(name == "dispatch_fwd", scope)
        if name in ("dispatch_epilogue", "combine_prologue"):
            prologue = name == "combine_prologue"
            rows = (1 + int(prologue)) * self.stats["dup_group_count"] + self.stats["dup_loff_count"]
            fn = launch_combine_prologue if prologue else launch_dispatch_epilogue
            reset = partial(self.buffer.hidden_nvsh_buffer_view.copy_, self.rows)
            if not prologue:  # Only the prologue mutates its own source rows.
                reset()
            return Operation(partial(fn, self.ctx, self.plan), rows * self.case.H * 2,
                             prepare=reset if prologue else None)
        if name in ("combine_fwd", "combine_bwd"):
            return self._combine(name == "combine_bwd", scope)
        raise ValueError(f"Unknown operator {name!r}")

    def _dispatch(self, fresh, scope):
        if scope == "core":
            run = partial(launch_dispatch, self.ctx, self.x, self.weights if fresh else None,
                          self.plan, build_dedup_map=fresh)
        else:
            inputs = dict(route_weights_sk=self.weights, topk_experts_sk=self.routes,
                          tokens_per_expert=self.counts) if fresh else dict(plan=self.plan)
            run = partial(self.buffer.dispatch, self.x, **inputs, zero_copy=not self.args.copy,
                          router_weights_zero_copy=fresh and not self.args.copy)

        def verify(replay, result):
            # Even a saved-plan replay must overwrite the initial dispatch.
            with self._changed_inputs():
                updated = replay()
                if scope == "core":
                    launch_dispatch_epilogue(self.ctx, self.plan)
                    rows, gates = self.buffer.hidden_nvsh_buffer_view, self.buffer.router_weight_buffer_view
                else:
                    rows, gates = (result if updated is None else updated)[:2]
                n = self.used_rows
                ok = torch.equal(rows[:n], -self.rows[:n])
                self._check(ok and (not fresh or torch.equal(gates[:n], -self.gates[:n])), "dispatch")

        return Operation(run, self.payload, verify=verify)

    def _combine(self, backward, scope):
        rows = self.buffer.hidden_nvsh_buffer_view
        gates = self.buffer.router_weight_buffer_view if backward else None
        if backward and (scope == "core" or not self.args.copy):
            gates.copy_(self.gates)
        prepare = None
        if scope == "core":
            rows.copy_(self.rows)
            launch_combine_prologue(self.ctx, self.plan)
            out = torch.empty_like(self.x)
            weights = torch.empty_like(self.weights) if backward else None

            def run():
                launch_combine(self.ctx, out, self.plan.dst, output_sk=weights)
                return out, weights, None
        else:
            if self.args.copy:
                rows, gates = self.rows, self.gates if backward else None
            else:
                def prepare():
                    # Finish the previous gather on every peer before restoring primaries.
                    launch_inter_rank_sync(self.ctx)
                    rows.copy_(self.rows)

            run = partial(self.buffer.combine, self.plan, rows, gates, zero_copy=not self.args.copy,
                          router_weights_zero_copy=backward and not self.args.copy)

        def verify(replay, result):
            out, gates, _ = result
            ok = torch.equal(gates, self.weights) if backward else gates is None
            self._check(ok and torch.equal(out, self.x * self.case.K), "combine")

        return Operation(run, self.payload, prepare, verify)

    @contextmanager
    def _changed_inputs(self):
        self.x.neg_()
        self.weights.neg_()
        try:
            yield
        finally:
            self.x.neg_()
            self.weights.neg_()

    def _projections(self, buffer, spec, count=3):
        local = tuple(torch.empty((self.local, *shape), dtype=spec.dtype, device=self.x.device)
                      for shape in spec.shapes[:count])
        pools = tuple(ExpertPool((self.slots, *shape), spec.dtype, group=self.group)
                      for shape in spec.shapes[:count])
        buffer.prepare_expert_pools(pools)
        self.resources.callback(buffer.release_expert_pools, pools)
        gen = torch.Generator(device=self.x.device).manual_seed(self.args.seed + self.rank)
        for tensor in local:
            if spec.dtype == torch.float32:
                tensor.zero_()
            elif spec.dtype.itemsize == 1:
                tensor.view(torch.uint8).random_(256, generator=gen)
            else:
                tensor.normal_(generator=gen)
        return local, pools

    def _expert_op(self, name, scope):
        # ExpertPool uses VMM directly and cannot reuse cached PyTorch allocations.
        torch.cuda.empty_cache()
        c, buf, plan = self.case, self.buffer, self.expert_plan
        if name == "grad_reduce":
            count = self.args.grad_projs
            if scope == "api" and count != 3:
                raise ValueError("Buffer.reduce_grad requires --grad-projs 3")
            grads, pools = self._projections(buf, buf._expert_layout.grad, count)
            views = tuple(buf._expert_pool_view(pool) for pool in pools)
            occupied = int((plan.experts_to_copy[self.rank] >= 0).sum().item())
            # Use the same local mapping as the clear kernel after each reduction.
            targets = [view[self.rank, :occupied] for view in views] if occupied else []

            def prepare():
                # Reduction clears consumed replica slots. Refill them before publication.
                for i, target in enumerate(targets):
                    target.fill_(i + 1)

            if scope == "core":
                run = partial(buf._run_reduce_grad_on_current_stream, self.ctx, plan, (grads, views))
            else:
                run = partial(buf.reduce_grad, plan,
                              local_gate_grad=grads[0], local_up_grad=grads[1], local_down_grad=grads[2],
                              gate_reduce_buffer=pools[0], up_reduce_buffer=pools[1], down_reduce_buffer=pools[2])
            comm = estimate_expert_comm_bytes(
                plan.experts_to_copy, plan.rail.two_stage,
                tuple(g[0].nbytes for g in grads), direction="grad_reduce",
                num_sms=self.ctx["num_sms"], sb_flag_slots=self.ctx["SB_REDUCE_FLAG_SLOTS"],
            )
            return Operation(run, comm.pop("logical_bytes"), prepare, extra_metrics=comm)

        weight, scale = buf._expert_layout.weight, None
        if name != "prefetch":
            dtype = "mxfp4" if name == "prefetch_mxfp4" else "fp8"
            weight, scale = _quantized_specs(c.H, c.Hp, dtype)
            if scope == "api":
                # Weight layout is fixed at construction. Prefetch checks only the
                # expert layout, so a second token-sized workspace is unnecessary.
                buf = Buffer(1, c.H, 1, c.E, c.ep, num_sms=self.args.num_sms, group=self.group,
                             token_padding=1, weight=weight, scale=scale, grad=None)
                self.resources.callback(buf.destroy)
        weights, pools = self._projections(buf, weight)
        scales, scale_pools = self._projections(buf, scale) if scale else ((), ())
        if scope == "core":
            views = tuple(buf._expert_pool_view(pool) for pool in pools)
            pairs = tuple((t, buf._expert_pool_view(p)) for t, p in zip(scales, scale_pools, strict=True))
            run = partial(buf._run_prefetch_weight_on_current_stream, self.ctx, plan, (weights, views), pairs)
        else:
            kwargs = dict(
                local_gate_scale=scales[0], local_up_scale=scales[1], local_down_scale=scales[2],
                gate_scale_prefetch_buffer=scale_pools[0], up_scale_prefetch_buffer=scale_pools[1],
                down_scale_prefetch_buffer=scale_pools[2],
            ) if scale else {}
            run = partial(buf.prefetch_weight, plan,
                          local_gate_weight=weights[0], local_up_weight=weights[1], local_down_weight=weights[2],
                          gate_prefetch_buffer=pools[0], up_prefetch_buffer=pools[1], down_prefetch_buffer=pools[2],
                          **kwargs)
        comm = estimate_expert_comm_bytes(
            plan.experts_to_copy, plan.rail.two_stage,
            tuple(t[0].nbytes for t in (*weights, *scales)), direction="prefetch",
            sb_flag_slots=self.ctx["SB_PREFETCH_FLAG_SLOTS"],
        )
        return Operation(run, comm.pop("logical_bytes"), extra_metrics=comm)
