"""Public dispatch plan and its per-dispatch outputs for peer-mapped backends."""

from dataclasses import dataclass

import torch

from .expert_layout import _expert_range
from .rail_plan import RailPlan


def _quota_tuple(quotas, ranks, rows):
    # Low-level callers without explicit quotas use the original uniform layout.
    return (rows,) * ranks if quotas is None else tuple(quotas)


@dataclass(frozen=True, slots=True)
class MoonEPCommPlan:
    dst: torch.Tensor
    experts_to_copy: torch.Tensor
    zero_fill_ranges: torch.Tensor
    N: int
    R: int
    E: int
    NvS: int
    K: int

    # Dedup structures written by fresh dispatch and consumed by the
    # dispatch epilogue / combine prologue. dup_counts = [n_groups, n_dup_loffs];
    # only the compact prefix of dup_groups/dup_loffs is valid, and the ordering
    # is decided by the builder's atomicAdd — not guaranteed to be stable.
    dup_groups: torch.Tensor
    dup_loffs: torch.Tensor
    dup_counts: torch.Tensor

    # Expert placement and scatter-broadcast metadata.
    rail: RailPlan
    rdma: None = None
    token_quotas: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        N = int(self.N)
        R = int(self.R)
        E = int(self.E)
        epn = (E + R - 1) // R
        NvS = int(self.NvS)
        if not isinstance(self.token_quotas, tuple):
            object.__setattr__(self, "token_quotas", _quota_tuple(self.token_quotas, R, N))
        assert self.dst.dtype == torch.int32 and self.dst.is_contiguous()
        assert self.dst.numel() == N
        assert self.experts_to_copy.dtype == torch.int32 and self.experts_to_copy.is_contiguous()
        assert tuple(self.experts_to_copy.shape) == (R, epn)
        assert isinstance(self.rail, RailPlan)
        assert self.zero_fill_ranges.dtype == torch.int32 and self.zero_fill_ranges.is_contiguous()
        assert tuple(self.zero_fill_ranges.shape) == (2 * epn, 2)
        assert self.dup_groups.dtype == torch.int32 and self.dup_groups.is_contiguous()
        assert tuple(self.dup_groups.shape) == (NvS, 3)
        assert self.dup_loffs.dtype == torch.int32 and self.dup_loffs.is_contiguous()
        assert tuple(self.dup_loffs.shape) == (NvS,)
        assert self.dup_counts.dtype == torch.int32 and self.dup_counts.is_contiguous()
        assert tuple(self.dup_counts.shape) == (2,)
        assert self.rdma is None

    def _check_expert_layout(self, ctx):
        experts = ctx.get("num_experts", ctx["E"])
        if self.E != experts or self.R != ctx["R"]:
            raise ValueError(f"plan expert layout (E={self.E}, R={self.R}) does not match "
                             f"buffer (E={experts}, R={ctx['R']})")

    def _check_token_layout(self, ctx):
        self._check_expert_layout(ctx)
        if (self.N, self.K, self.NvS) != (ctx["N"], ctx["K"], ctx["NvS"]):
            raise ValueError("plan token layout does not match the Buffer")
        # NvS depends only on the largest quota, but dst depends on every rank.
        if self.token_quotas != _quota_tuple(ctx.get("token_quotas"), self.R, self.N):
            raise ValueError("plan token_quotas do not match the Buffer. Run dispatch without a saved plan.")

    def clone(self) -> "MoonEPCommPlan":
        copies = self.experts_to_copy.clone()
        # Preserve aliasing when the rail shares the plan's labels.
        rail_copies = copies if self.rail.experts_to_copy is self.experts_to_copy else None
        return type(self)(
            dst=self.dst.clone(),
            experts_to_copy=copies,
            zero_fill_ranges=self.zero_fill_ranges.clone(),
            dup_groups=self.dup_groups.clone(),
            dup_loffs=self.dup_loffs.clone(),
            dup_counts=self.dup_counts.clone(),
            rail=self.rail.clone(rail_copies),
            token_quotas=self.token_quotas,
            N=self.N,
            R=self.R,
            E=self.E,
            NvS=self.NvS,
            K=self.K,
        )


def _align4(n: int) -> int:
    return (n + 3) & ~3


def allocate_planning_outputs(ctx: dict):
    """Allocate a ``(MoonEPCommPlan, cu_seqlens)`` pair on the current stream.

    Fresh planning fills ``plan.dst``, ``plan.experts_to_copy``, ``cu_seqlens``,
    ``plan.zero_fill_ranges``, ``plan.rail.slot_counts`` and ``plan.rail.two_stage``.
    Fresh dispatch materializes the plan-owned dedup tables.
    """
    E = ctx['E']
    R = ctx['R']
    epn = E // R
    real = ctx.get('num_experts', E)
    local = len(_expert_range(real, R, ctx['rank']))
    S = ctx['S']
    K = ctx['K']
    N = S * K
    NvS = ctx['NvS']
    dev = ctx['meta_buf'].device

    def empty_words(n):
        # Reserve the full 16-byte tail for vector stores, expose only logical rows.
        return torch.empty(_align4(n), dtype=torch.int32, device=dev)[:n]

    dst = empty_words(N)
    cu_seqlens = empty_words(local + epn)
    experts_to_copy = empty_words(R * epn).view(R, epn)
    zero_fill_ranges = empty_words(4 * epn).view(2 * epn, 2)
    dup_groups = empty_words(NvS * 3).view(NvS, 3)
    dup_loffs = empty_words(NvS)
    dup_counts = empty_words(2)
    rail = RailPlan.device_plan(experts_to_copy, R)

    plan = MoonEPCommPlan(
        dst=dst,
        experts_to_copy=experts_to_copy,
        zero_fill_ranges=zero_fill_ranges,
        dup_groups=dup_groups,
        dup_loffs=dup_loffs,
        dup_counts=dup_counts,
        rail=rail,
        token_quotas=ctx.get('token_quotas'),
        N=N,
        R=R,
        E=real,
        NvS=NvS,
        K=K,
    )
    return plan, cu_seqlens
