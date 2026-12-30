"""Runtime rail placement metadata and frame-schedule role constants."""

import torch

# Role IDs used by the rail placement ABI.
HOME, FOREIGN, REPLICA, LOCAL_FORWARD, OWNER = range(5)


class RailPlan:
    """Placement in owned/replica slot order, or an explicit dense Torch reference.

    ``two_stage[e] == 1`` marks a multi-recipient expert as a candidate for
    scatter-broadcast and reverse reduction. Each transfer kernel can fall back
    to direct communication. Indices use the padded expert table.
    """

    __slots__ = ("_allocation", "experts_to_copy", "two_stage", "domain_size", "slot_counts")

    def __init__(
        self,
        allocation,
        experts_to_copy,
        two_stage,
        domain_size,
        *,
        slot_counts=None,
    ):
        self._allocation = allocation
        self.experts_to_copy = experts_to_copy
        self.two_stage = two_stage
        self.domain_size = domain_size
        self.slot_counts = slot_counts

    @classmethod
    def device_plan(cls, copies: torch.Tensor, domain_size: int) -> "RailPlan":
        ranks, slots = copies.shape
        counts = torch.zeros((ranks, 2 * slots), dtype=torch.int32, device=copies.device)
        two_stage = torch.zeros(ranks * slots, dtype=torch.int32, device=copies.device)
        return cls(None, copies, two_stage, domain_size, slot_counts=counts)

    @property
    def allocation(self) -> torch.Tensor:
        """Materialize the int64 [R, R * slots] view only on explicit inspection."""
        if self._allocation is not None:
            return self._allocation
        ranks, slots = self.experts_to_copy.shape
        device = self.experts_to_copy.device
        out = torch.zeros((ranks, ranks * slots), dtype=torch.int64, device=device)
        owned = torch.arange(ranks * slots, device=device).view(ranks, slots)
        out.scatter_(1, owned, self.slot_counts[:, :slots].long())
        out.scatter_add_(
            1,
            self.experts_to_copy.clamp_min(0).long(),
            self.slot_counts[:, slots:].long(),
        )
        return out

    def clone(self, copies: torch.Tensor | None = None) -> "RailPlan":
        if copies is None:
            copies = self.experts_to_copy.clone()
        return type(self)(
            self._allocation.clone() if self._allocation is not None else None,
            copies,
            self.two_stage.clone(),
            self.domain_size,
            slot_counts=self.slot_counts.clone() if self.slot_counts is not None else None,
        )

    def cpu(self) -> "RailPlan":
        """Snapshot active slot counts, labels and local two-stage flags for the Torch oracle."""
        if self.experts_to_copy.device.type == "cpu":
            return self
        return type(self)(
            self._allocation.cpu() if self._allocation is not None else None,
            self.experts_to_copy.cpu(),
            self.two_stage.cpu(),
            self.domain_size,
            slot_counts=self.slot_counts.cpu() if self.slot_counts is not None else None,
        )
