"""One simultaneous HGPTI counter capture per operator, on all EP ranks."""

import math
import os
import socket
import time
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from statistics import median
from uuid import uuid4

DEFAULT_METRICS = ("rx", "tx", "dram_read", "dram_write")
METRICS = {
    "tx": "icnltx__bytes.sum",
    "rx": "icnlrx__bytes.sum",
    "dram_read": "dram__bytes_read.sum",
    "dram_write": "dram__bytes_write.sum",
    "tx_user": "icnltx__bytes_data_user.sum",
    "rx_user": "icnlrx__bytes_data_user.sum",
    "pcie_tx": "chub__bytes_write_pipe_pcie.sum",
    "pcie_rx": "chub__bytes_read_pipe_pcie.sum",
}


@cache
def _backend():
    from torch.utils.cpp_extension import load

    sdk = Path(os.getenv("PPU_SDK", "/usr/local/PPU_SDK"))
    return load(
        "_bench_hgpti", [str(Path(__file__).with_name("hgpti.cpp"))], with_cuda=False,
        extra_include_paths=[str(sdk / "include")], extra_ldflags=[f"-L{sdk / 'lib'}", "-lhgpti", "-lhggc"],
    )


class InvalidCapture(RuntimeError):
    """A completed measurement whose samples cannot be trusted."""


def _cycles(ns, clock_khz):
    """Round up so a representable request is never programmed too fast."""
    if ns <= 0 or clock_khz <= 0:
        raise ValueError("PM period and device clock must be positive")
    return (ns * clock_khz + 999_999) // 1_000_000


@cache
def _probe_period_ns(device, clock_khz, names):
    """Measure the counter readout floor once, outside the operator replay.

    HGPTI skips triggers while it drains counters. A 1 us trigger resolves
    that floor to a microsecond, without guessing it from the board type.
    """
    sampler = _backend().Sampler()
    sampler.configure(device, _cycles(1000, clock_khz), list(names))
    sampler.start()
    time.sleep(0.003)
    _, samples, _, _ = sampler.stop()
    widths = [end - start for start, end, _ in samples[1:-1]]
    if len(widths) < 8 or min(widths) <= 0:
        raise RuntimeError("Too few valid HGPTI samples to measure the native period")
    return round(median(widths) / 1000) * 1000


@contextmanager
def collective_step(group, action, error_type=RuntimeError):
    """Propagate local failures before any peer enters the next device barrier."""
    import torch.distributed as dist

    error = None
    try:
        yield
    except Exception as exc:
        error = f"rank {dist.get_rank(group)}: {exc}"
    errors = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, error, group=group)
    if any(errors):
        details = "\n".join(filter(None, errors))
        raise error_type(f"{action}\n{details}")


def _decode(records, samples, before, after, interval_ns, token, metrics, *, target_ns=None):
    """Move Activity into the PM clock domain. Never rescale or resample bytes."""
    if abs(after - before) > min(2500, max(1000, interval_ns // 4)):
        raise ValueError(f"unstable HGPTI clock calibration: {before} -> {after} ns")
    offset = (before + after) // 2
    if len(records) <= 4 or any("inter_rank_sync_impl" not in name
                                for _, _, name in records[:2] + records[-2:]):
        raise ValueError(f"missing HGPTI calibration barriers: {records!r}")
    activity = []
    for start, end, name in records:
        if end <= start or start <= offset:
            raise ValueError(f"invalid HGPTI Activity for {name}")
        activity.append([start - offset, end - offset, name])
    markers = [r[:2] for r in activity[:2] + activity[-2:]]
    body = activity[2:-2]
    start, end = body[0][0], max(r[1] for r in body)
    clock = dict(capture_id=token, before=markers[:2], after=markers[2:])
    selected = []
    for left, right, values in samples:
        if right <= start or left >= end:
            continue
        if right <= left or (selected and left != selected[-1]["end_ns"]):
            raise ValueError(f"non-contiguous PM samples near {left} ns")
        # Keep raw hardware timestamps. A missed trigger can silently span
        # two periods even when HGPTI reports no buffer overflow.
        if target_ns is not None and abs(right - left - target_ns) > max(100, target_ns // 100):
            raise ValueError(f"HGPTI interval {right-left} ns differs from the {target_ns} ns target")
        row = dict(zip(metrics, values, strict=True))
        for key, value in row.items():
            # SDK 2.2 can report periodic counter discontinuities under
            # torchrun. Reject the entire capture; never clamp or smooth.
            limit = 8192 if key.startswith("dram") else 1024  # GB/s sanity bounds
            if not math.isfinite(value) or not 0 <= value <= limit * (right - left):
                raise ValueError(f"implausible {key}: {value} bytes in {right-left} ns. Use bench_comm launch.")
        selected.append(dict(start_ns=left, end_ns=right, **row))
    if not selected or selected[0]["start_ns"] > start or selected[-1]["end_ns"] < end:
        raise ValueError(f"PM samples do not cover operator window [{start}, {end})")
    return dict(version=1, source="HGPTI PM Sampling", interval_ns=interval_ns, metrics=metrics,
                window_ns=[start, end], clock=clock, activity=body, samples=selected,
                activity_minus_device_ns=[before, after])


def capture(op, ctx, group, interval_ns, keys):
    import torch.distributed as dist

    metrics = {key: METRICS[key] for key in keys}
    # All ranks must replay the same collective. A fresh session also
    # re-calibrates both clocks after transient scheduling delays.
    for attempt in range(3):
        try:
            return _capture(op, ctx, group, interval_ns, metrics)
        except InvalidCapture as exc:
            if attempt == 2:
                raise
            if dist.get_rank(group) == 0:
                print(f"Discarding invalid PM capture and retrying ({attempt + 1}/2): {exc}", flush=True)


def _capture(op, ctx, group, interval_ns, metrics):
    """Use two GPU rendezvous on either side of a single, warmed graph.

    Only CPU (Gloo) collectives run between the graphs. Waiting for everyone
    before the trailing graph keeps its ICN traffic out of slow ranks' work.
    """
    import torch
    import torch.distributed as dist

    from moonep.sync import launch_inter_rank_sync

    device = torch.cuda.current_device()
    rank = dist.get_rank(group)
    token = [uuid4().hex if rank == 0 else None]
    dist.broadcast_object_list(token, src=0, group=group)
    sampler = None
    graph, tail = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    try:
        with collective_step(group, "HGPTI setup failed. Check SDK 2.2 and counter availability ('ppu-smi gpm -g')."):
            clock_khz = torch.cuda.get_device_properties(device).clock_rate
            floor_ns = _probe_period_ns(device, clock_khz, tuple(metrics.values()))
        # Choose a common sustainable period, including slower peers. A
        # smaller request can otherwise result in a *larger* sample period.
        floor = torch.tensor(floor_ns, dtype=torch.int64, device="cpu")
        dist.all_reduce(floor, op=dist.ReduceOp.MAX, group=group)
        target_ns = max(interval_ns, floor.item())
        cycles = _cycles(target_ns, clock_khz)
        with collective_step(group, "Failed to program HGPTI sampling"):
            sampler = _backend().Sampler()
            passes = sampler.configure(device, cycles, list(metrics.values()))

        def markers():
            launch_inter_rank_sync(ctx)
            launch_inter_rank_sync(ctx)

        with torch.cuda.graph(graph):
            markers()
            _result = op.run()  # Keep graph outputs alive until reset.
        with torch.cuda.graph(tail):
            markers()
        for _ in range(2):
            if op.prepare:
                op.prepare()
            graph.replay()
        tail.replay()
        if op.prepare:
            op.prepare()
        torch.cuda.synchronize()
        with collective_step(group, "HGPTI sampling failed to start"):
            sampler.start()
        # The SDK returns only complete samples. Reserve idle intervals at
        # both ends, especially for work shorter than a single hardware tick.
        guard_s = max(0.00025, 3 * target_ns / 1e9)
        time.sleep(guard_s)
        graph.replay()
        torch.cuda.synchronize()
        dist.barrier(group=group)
        tail.replay()
        torch.cuda.synchronize()
        time.sleep(guard_s)
        with collective_step(group, "Invalid HGPTI capture", InvalidCapture):
            record = _decode(*sampler.stop(), interval_ns, token[0], metrics, target_ns=target_ns)
        record.update(rank=rank, world_size=dist.get_world_size(group), hostname=socket.gethostname(),
                      passes=passes, sampling_mode="simultaneous",
                      device=torch.cuda.get_device_name(device), clock_khz=clock_khz, trigger_cycles=cycles,
                      probe_interval_ns=floor_ns, target_interval_ns=target_ns,
                      observed_interval_ns=median(s["end_ns"] - s["start_ns"] for s in record["samples"]))
        return record
    finally:
        # Graphs and their captured tensors outlive the final stream work.
        graph.reset()
        tail.reset()
        del sampler
