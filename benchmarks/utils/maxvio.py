"""Calibrate the benchmark's seeded routing against global expert loads."""

from math import lcm


def supports_round_robin(case):
    # The generator cycles rank and local expert together. An incomplete last
    # group omits experts, and a top-k longer than the cycle repeats experts.
    return case.E % case.ep == 0 and case.K <= lcm(case.ep, case.E // case.ep)


def select_bias(case, sample_peak, *, max_bias=64.0) -> float:
    """Bisect sigma, keeping the closest observed peak even across discrete jumps."""
    limit = case.E / case.K - 1
    if not 0 <= case.target <= limit:
        raise ValueError(f"target Max VIO must be in [0, {limit:g}]")
    hits = case.S * case.K * case.ep
    target_peak = (1 + case.target) * hits / case.E
    nearest = max(round(target_peak), (hits + case.E - 1) // case.E)
    observed = []

    def sample(bias):
        peak = sample_peak(bias)
        observed.append((abs(peak - target_peak), bias))
        return peak

    # Zero selects round robin. Keep all positive targets on the same
    # multinomial path, including the uniform limit at the bottom of the search.
    lo = 0.0 if case.target == 0 and supports_round_robin(case) else 1e-12
    if sample(lo) == nearest:
        return lo
    hi = min(1.0, max_bias)
    while (peak := sample(hi)) < nearest:
        if hi == max_bias:
            return min(observed)[1]
        lo, hi = hi, min(2 * hi, max_bias)

    for _ in range(32):
        if peak == nearest:
            break
        mid = (lo + hi) / 2
        peak = sample(mid)
        if peak < nearest:
            lo = mid
        else:
            hi = mid
    return min(observed)[1]


def calibrate(case, group, seed) -> float:
    import torch.distributed as dist

    from tests.generate_topk_routing import expert_logits, generate_topk_routing

    rank = dist.get_rank(group)

    def sample_peak(bias):
        _, counts = generate_topk_routing(case.S, case.K, case.E, case.ep, bias, "cuda", seed, rank)
        total = counts.long()
        dist.all_reduce(total, group=group)
        return total.max().item()

    # The generator exponentiates these seeded normal draws in FP32. Keep
    # log weights in [-64, 64] with headroom for multinomial sampling.
    # Every rank must stop expanding at the same sigma.
    magnitude = expert_logits(case.E, 1.0, "cuda", seed).abs().max()
    dist.all_reduce(magnitude, op=dist.ReduceOp.MAX, group=group)
    return select_bias(case, sample_peak, max_bias=64.0 / max(1.0, magnitude.item()))
