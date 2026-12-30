from dataclasses import replace

import pytest

from benchmarks.bench_comm import parse_args
from benchmarks.utils.maxvio import select_bias
from tests.generate_topk_routing import generate_topk_routing


@pytest.fixture
def case():
    _, (case,) = parse_args([
        "launch", "--local-size", "2", "--ep", "2", "--tokens", "8192", "--experts", "2",
        "--topk", "1", "--seed", "0", "--max-vio", "1",
    ])
    return case


def test_max_vio_extends_search(case):
    # Synthetic peaks stay just below the target until the last doubling.
    peaks = {1e-12: 8192, 1: 10240, 2: 12288, 4: 14336, 8: 15360, 16: 16383, 32: 16384}
    assert select_bias(case, peaks.__getitem__) == 32


def test_max_vio_keeps_closest_peak_at_search_limit(case):
    # Peaks need not increase monotonically, so the last draw can be worse.
    peaks = {1e-12: 8, 1: 11, 2: 13, 4: 15, 8: 14, 12.5: 14}
    assert select_bias(replace(case, S=8), peaks.__getitem__, max_bias=12.5) == 4


def test_max_vio_rejects_impossible_target(case):
    with pytest.raises(ValueError, match="target Max VIO"):
        select_bias(replace(case, target=1.1), lambda _: pytest.fail("sampled an invalid target"))


@pytest.mark.parametrize("target,closest", [(0.01, 109), (0.2, 123)])
def test_positive_target_uses_closest_observed_peak(case, target, closest):
    case = replace(case, S=100, target=target)
    observed = {}

    def sample(sigma):
        assert sigma > 0
        # Sampling noise can put even the least biased draw above the target.
        observed[sigma] = 109 if sigma < 0.25 else 123 if sigma < 0.75 else 140
        return observed[sigma]

    sigma = select_bias(case, sample)
    # The targets are 101 and 120 hits, neither of which can be sampled.
    assert observed[sigma] == closest


def test_small_target_keeps_the_seeded_draw(case, monkeypatch):
    import torch

    case = replace(case, S=32, K=2, E=8, target=0.01)
    original = torch.multinomial
    draws = []

    def capture(*args, **kwargs):
        sampled = original(*args, **kwargs)
        draws.append(sampled.clone())
        return sampled

    monkeypatch.setattr(torch, "multinomial", capture)
    samples = {}

    def sample(sigma):
        totals = torch.zeros(case.E, dtype=torch.long)
        for rank in range(case.ep):
            _, counts = generate_topk_routing(case.S, case.K, case.E, case.ep, sigma, "cpu", 1234, rank)
            totals += counts
        samples[sigma] = draws[-case.ep:]
        return totals.max().item()

    sigma = select_bias(case, sample)
    assert sigma > 0
    for rank in range(case.ep):
        routes, counts = generate_topk_routing(case.S, case.K, case.E, case.ep, sigma, "cpu", 1234, rank)
        assert torch.equal(routes, samples[sigma][rank])
        assert torch.equal(counts, torch.bincount(routes.flatten(), minlength=case.E))
        assert (routes.sort(dim=1).values.diff(dim=1) > 0).all()


@pytest.mark.parametrize("option", ["--bias", "--max-vio"])
def test_zero_uses_round_robin(option):
    _, (case,) = parse_args([
        "launch", "--local-size", "2", "--ep", "2", "--tokens", "8", "--experts", "2",
        "--topk", "1", option, "0",
    ])
    sigma = case.bias if option == "--bias" else select_bias(case, lambda _: 8)
    assert sigma == 0
    routes, counts = generate_topk_routing(case.S, case.K, case.E, case.ep, sigma, "cpu", 1234)
    assert routes.flatten().tolist() == [0, 1] * 4
    assert counts.tolist() == [4, 4]
