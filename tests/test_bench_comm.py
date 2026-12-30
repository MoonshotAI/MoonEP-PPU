from contextlib import ExitStack, nullcontext
from itertools import product
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from benchmarks import bench_comm
from benchmarks.utils import workloads
from benchmarks.utils.workloads import estimate_expert_comm_bytes
from tests.prefetch_heuristic import local_two_stage


def test_dedup_fractional_bytes(monkeypatch, capsys):
    args, (case,) = bench_comm.parse_args([
        "launch", "--local-size", "9", "--ep", "9", "--tokens", "1", "--topk", "2",
        "--experts", "9", "--hidden", "1", "--hp", "64", "--bias", "0", "--operators", "dedup",
    ])
    # One primary and one duplicate across all nine ranks. Reduction also writes the primary.
    work = workloads._Workload.__new__(workloads._Workload)
    work.case, work.resources, work.buffer = case, ExitStack(), Mock()
    work.ctx, work.plan, work.rows = {}, None, None
    work.stats = dict(dup_group_count=1 / 9, dup_loff_count=1 / 9, load_max_mean=4.5)
    monkeypatch.setattr(workloads, "workload", lambda *_: nullcontext(work))
    monkeypatch.setattr(dist, "get_rank", lambda _: 0)
    monkeypatch.setattr(bench_comm, "measure", lambda *_: ([2.0], []))

    rows = []
    bench_comm.run_case(case, args, None, None, profile=False, rows=rows, raw=[])

    expected = dict(dispatch_epilogue=4 / 9, combine_prologue=6 / 9)
    assert len(rows) == len(expected)
    assert all("model" not in row for row in rows)
    assert {row["operator"]: row["logical_bytes"] for row in rows} == pytest.approx(expected)
    for row, line in zip(rows, capsys.readouterr().out.splitlines(), strict=True):
        assert row["gbps"] == pytest.approx(expected[row["operator"]] / 2000)
        assert float(line.split()[-1]) == pytest.approx(row["gbps"], rel=0.005)


def test_estimate_expert_comm_bytes_direct_vs_two_stage():
    # R = 8, slots = 2, expert 0 owned by rank 0 replicated to all 7 peers.
    copies = torch.full((8, 2), -1, dtype=torch.int32)
    for r in range(1, 8):
        copies[r, 0] = 0
    # Add a self-copy on rank 0 that must be excluded from remote TX/RX.
    copies[0, 0] = 1
    # Each projection splits evenly among seven relays and clears the OKI gate.
    proj_bytes = (7 * 128 * 1024,) * 3
    B = sum(proj_bytes)

    # Direct (two_stage == 0): owner sends 7*B, each peer receives B.
    direct_ts = torch.zeros(16, dtype=torch.int32)
    pf_dir = estimate_expert_comm_bytes(copies, direct_ts, proj_bytes, direction="prefetch")
    assert pf_dir["max_tx_bytes"] == 7 * B
    assert pf_dir["max_rx_bytes"] == B
    assert pf_dir["logical_bytes"] == 7 * B
    assert pf_dir["two_stage_experts"] == 0

    gr_dir = estimate_expert_comm_bytes(copies, direct_ts, proj_bytes, direction="grad_reduce")
    assert gr_dir["max_tx_bytes"] == B
    assert gr_dir["max_rx_bytes"] == 7 * B
    assert gr_dir["logical_bytes"] == 7 * B

    # Two-stage (two_stage[0] == 1): owner sends B, each relay sends 6*(B/7) and receives B.
    sb_ts = torch.zeros(16, dtype=torch.int32)
    sb_ts[0] = 1
    pf_sb = estimate_expert_comm_bytes(copies, sb_ts, proj_bytes, direction="prefetch")
    assert pf_sb["max_tx_bytes"] == B
    assert pf_sb["max_rx_bytes"] == B
    assert pf_sb["logical_bytes"] == B
    assert pf_sb["two_stage_experts"] == 1

    gr_sb = estimate_expert_comm_bytes(copies, sb_ts, proj_bytes, direction="grad_reduce")
    assert gr_sb["max_tx_bytes"] == B
    assert gr_sb["max_rx_bytes"] == B
    assert gr_sb["logical_bytes"] == B
    assert gr_sb["two_stage_experts"] == 1


def test_estimate_expert_comm_bytes_asymmetric_multi_expert():
    # R = 4, slots = 4:
    # - Expert 0 (owner 0, two_stage=1) -> peers {1, 2, 3} (k=3):
    #     prefetch: TX[0]+=B, TX[1,2,3]+=2*(B/3), RX[1,2,3]+=B
    # - Expert 1 (owner 0, two_stage=0) -> peer {1} (k=1):
    #     prefetch: TX[0]+=B, RX[1]+=B
    # Total prefetch: TX = [2B, 2B/3, 2B/3, 2B/3], RX = [0, 2B, B, B] -> max = 2B.
    # Now also add Expert 4 (owner 1, two_stage=1) -> peers {0, 2, 3} (k=3):
    #     prefetch: TX[1]+=B, TX[0,2,3]+=2B/3, RX[0,2,3]+=B
    # Total prefetch: TX[0] = 8B/3, TX[1] = 5B/3, TX[2,3] = 4B/3;
    #                 RX[0] = B,    RX[1] = 2B,   RX[2,3] = 2B -> max = 8B/3!
    copies = torch.full((4, 4), -1, dtype=torch.int32)
    for r in (1, 2, 3):
        copies[r, 0] = 0
    copies[1, 1] = 1
    for r in (0, 2, 3):
        copies[r, 2] = 4
    ts = torch.zeros(16, dtype=torch.int32)
    ts[0] = 1
    ts[4] = 1
    proj_bytes = (3 << 20,) * 3
    B = sum(proj_bytes)
    pf = estimate_expert_comm_bytes(copies, ts, proj_bytes, direction="prefetch")
    assert pf["max_tx_bytes"] == 2 * B + 2 * (B // 3)
    assert pf["max_rx_bytes"] == 2 * B
    assert pf["logical_bytes"] == pf["max_tx_bytes"]
    assert pf["two_stage_experts"] == 2

    # Both operators use the same relay topology for this shape.
    gr = estimate_expert_comm_bytes(copies, ts, proj_bytes, direction="grad_reduce")
    assert gr["max_rx_bytes"] == pf["max_tx_bytes"]
    assert gr["max_tx_bytes"] == pf["max_rx_bytes"]
    assert gr["logical_bytes"] == pf["logical_bytes"]

    # At 6.75 MiB/expert the unrounded saving would be exactly 9 MiB.
    # OKI rounds 2/3 to 171/256, leaving 341/256 experts saved, below the gate.
    rows = (9 * 256 * 1024,) * 3
    pf = estimate_expert_comm_bytes(copies, ts, rows)
    assert pf["two_stage_experts"] == 0
    assert pf["logical_bytes"] == 4 * sum(rows)


def _owner_plan(ranks, slots, nremote):
    copies = torch.full((ranks, slots), -1, dtype=torch.int32)
    copies[1:nremote + 1] = torch.arange(slots, dtype=torch.int32)
    return copies, local_two_stage(copies, ranks)


@pytest.mark.parametrize("hidden,slots,flag_slots,expected_bytes", [
    pytest.param(1024, 4, 8, 6 << 20, id="relay"),
    pytest.param(1024, 4, 6, 42 << 20, id="insufficient-flags"),
    pytest.param(256, 64, 128, 7 * (384 << 10), id="direct-fallback"),
])
def test_prefetch_relay_fallback(hidden, slots, flag_slots, expected_bytes):
    # The same seven replicas need direct copies when there are too few
    # flag slots or the projected saving falls below the OKI threshold.
    copies = torch.full((8, slots), -1, dtype=torch.int32)
    copies[1:, 0] = 0
    stats = estimate_expert_comm_bytes(
        copies, local_two_stage(copies, 8), (hidden * hidden * 2,) * 3,
        direction="prefetch", sb_flag_slots=flag_slots,
    )
    assert (stats["max_send"], stats["max_recv"]) == (7, 1)
    assert stats["logical_bytes"] == expected_bytes


def test_prefetch_falls_back_for_tiny_savings():
    # EP4, --nremote 2, H=Hp=128. Gradient reduction has no savings threshold.
    copies, ts = _owner_plan(4, 1, 2)
    assert ts[0] == 1
    pf = estimate_expert_comm_bytes(copies, ts, (128 * 128 * 2,) * 3)
    assert pf == dict(logical_bytes=192 << 10, max_tx_bytes=192 << 10, max_rx_bytes=96 << 10,
                      two_stage_experts=0, max_send=2, max_recv=1)
    gr = estimate_expert_comm_bytes(copies, ts, (128 * 128 * 4,) * 3, direction="grad_reduce")
    assert gr["two_stage_experts"] == 1
    assert gr["logical_bytes"] == 192 << 10


def test_grad_reduce_uses_launch_geometry():
    copies, ts = _owner_plan(4, 1, 2)
    # The same 36-word flag region fits three CTAs but not eight SMs at four CTAs/SM.
    for size, sms, relays in [(512, 3, 1), (512, 8, 0), (768, 3, 0), ((1 << 32) + 512, 3, 0)]:
        stats = estimate_expert_comm_bytes(
            copies, ts, (size,), direction="grad_reduce", num_sms=sms, sb_flag_slots=36,
        )
        assert stats["two_stage_experts"] == relays
        assert stats["logical_bytes"] == (2 - relays) * size


@pytest.mark.parametrize("ranks,projs,threshold_mib", [
    (4, 3, 9), (4, 6, 14), (8, 3, 6), (8, 6, 11), (16, 3, 15), (16, 6, 15),
])
def test_prefetch_group_threshold(ranks, projs, threshold_mib):
    copies, ts = _owner_plan(ranks, 1, 2)
    # The whole group saves exactly one expert for this topology.
    threshold = threshold_mib << 20
    rows = [128] * (projs - 1) + [threshold - (projs - 1) * 128]
    assert estimate_expert_comm_bytes(copies, ts, rows)["two_stage_experts"] == 1
    assert estimate_expert_comm_bytes(copies, ts, rows, single_batch=False)["two_stage_experts"] == 0
    rows[-1] -= 128
    assert estimate_expert_comm_bytes(copies, ts, rows)["two_stage_experts"] == 0


def test_prefetch_whole_small_projections_and_scales():
    copies, ts = _owner_plan(8, 4, 7)
    # EP8, --nremote 7, H=Hp=256. Only three relays receive a projection.
    rows = (128 << 10,) * 3
    pf = estimate_expert_comm_bytes(copies, ts, rows)
    assert pf["two_stage_experts"] == 4
    assert pf["max_rx_bytes"] == 4 * sum(rows)
    assert pf["max_tx_bytes"] == pf["logical_bytes"] == 4 * 6 * (128 << 10)

    # Projections 3..5 stay intact at 384 KiB and go to ranks 4..6.
    # Rank 4 also sends an expert directly, making its load distinguishable.
    copies[0, 0] = 4 * 4
    rows = (7 * 128 * 1024,) * 3 + (384 << 10,) * 3
    pf = estimate_expert_comm_bytes(copies, ts, rows)
    assert pf["two_stage_experts"] == 4
    assert pf["max_rx_bytes"] == 4 * sum(rows)
    forwarded = 4 * 6 * ((3 * 128 + 384) << 10)
    assert pf["max_tx_bytes"] == pf["logical_bytes"] == sum(rows) + forwarded


@pytest.mark.parametrize("ranks,slots", [(3, 1025), (8, 513), (4, 1536)])
def test_expert_comm_large_plans_use_direct(ranks, slots):
    copies, ts = _owner_plan(ranks, slots, 2)
    assert ts.sum().item() == slots
    for direction, size in (("prefetch", 2), ("grad_reduce", 4)):
        rows = (128 * 128 * size,) * 3
        stats = estimate_expert_comm_bytes(copies, ts, rows, direction=direction)
        assert stats["two_stage_experts"] == 0
        assert stats["logical_bytes"] == 2 * slots * sum(rows)


def test_expert_comm_self_and_duplicate_slots():
    copies = torch.tensor([[0, -1], [0, -1], [0, -1], [-1, -1]], dtype=torch.int32)
    ts = torch.zeros(8, dtype=torch.int32)
    ts[0] = 1
    rows = (3 << 20,) * 3
    pf = estimate_expert_comm_bytes(copies, ts, rows)
    assert pf["two_stage_experts"] == 1
    assert pf["logical_bytes"] == sum(rows)
    gr = estimate_expert_comm_bytes(copies, ts, rows, direction="grad_reduce")
    assert gr["two_stage_experts"] == 0
    assert gr["logical_bytes"] == 2 * sum(rows)

    copies[1, 1] = 0
    for direction in ("prefetch", "grad_reduce"):
        stats = estimate_expert_comm_bytes(copies, ts, rows, direction=direction)
        assert stats["two_stage_experts"] == 0
        assert stats["logical_bytes"] == 3 * sum(rows)
        assert (stats["max_send"], stats["max_recv"]) == (3, 2)


def test_default_sweep_and_core_operators():
    args, cases = bench_comm.parse_args([
        "launch", "--nnodes", "8", "--local-size", "8", "--ep", "8,16,32,64",
    ])
    assert [(c.ep, c.H, c.K, c.target) for c in cases] == list(
        product((8, 16, 32, 64), (3584, 7168), (8, 16), (0.01, 0.2, 5, 10, 30))
    )
    assert {(c.S, c.E, c.Hp) for c in cases} == {(8192, 896, 3072)}
    assert len({c.name for c in cases}) == len(cases)
    expected = {
        "planning", "dispatch_fwd", "dispatch_bwd", "dispatch_epilogue", "combine_prologue",
        "combine_fwd", "combine_bwd", "prefetch", "prefetch_mxfp8", "grad_reduce",
    }
    assert tuple(args.operators) == bench_comm.operators("all")
    assert sorted(bench_comm.measurements(args, cases[0])) == sorted((op, "core") for op in expected)


@pytest.mark.parametrize("option,value", [("--max-vio", "5"), ("--bias", "0.1")])
def test_single_point_defaults(option, value):
    _, (case,) = bench_comm.parse_args(["launch", "--local-size", "8", option, value])
    assert (case.S, case.H, case.K, case.E, case.Hp) == (8192, 3584, 16, 896, 3072)
    assert (case.target, case.bias) == ((5, None) if option == "--max-vio" else (None, 0.1))


def test_dedup_runs_each_local_kernel_once_and_skips_top1():
    base = ["launch", "--local-size", "8", "--scope", "both", "--max-vio", "5"]
    ops = ["--operators", "dedup,dispatch_epilogue,combine_prologue,dispatch_fwd"]
    args, (case,) = bench_comm.parse_args(base + ops)
    dispatch = [("dispatch_fwd", "core"), ("dispatch_fwd", "api")]
    assert list(bench_comm.measurements(args, case)) == [
        ("dispatch_epilogue", "core"), ("combine_prologue", "core"), *dispatch,
    ]
    args, (case,) = bench_comm.parse_args(base + ops + ["--topk", "1"])
    assert list(bench_comm.measurements(args, case)) == dispatch
    with pytest.raises(SystemExit):
        bench_comm.parse_args(base + ["--operators", "dedup", "--topk", "1"])
