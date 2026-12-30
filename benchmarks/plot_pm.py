"""Plot device bandwidth during each kernel in a bench_comm PM capture.

Run `python -m benchmarks.plot_pm INPUT --output DIR` on a sweep, case, operator
or pm directory. Use --view operator for the entire replay. Rendering PNG and
PDF requires Matplotlib.
"""

import argparse
import csv
import gzip
import json
import math
import re
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import median

LABELS = {
    "rx": "ICN RX", "tx": "ICN TX", "dram_read": "HBM read", "dram_write": "HBM write",
    "tx_user": "ICN user TX", "rx_user": "ICN user RX", "pcie_tx": "PCIe TX", "pcie_rx": "PCIe RX",
}
# Match the more specific kernels first, e.g. grad_reduce_clear before grad_reduce.
STAGES = ("epilogue", "prologue", "clear", "grad_reduce", "planning", "dispatch", "combine", "prefetch",
          "sync", "memcpy", "memset")
COMMON = ("version", "case", "operator", "scope", "world_size", "source", "interval_ns", "metrics")


def _kernel_name(symbol):
    """Use the stable entry name across specializations and OKI builds."""
    match = re.search(r"(?:_ZN6moonep\d+|moonep::)([a-z][a-z0-9_]*_impl)(?=I|E|<|\(|$)", symbol)
    if "oki_prefetch_kernel" in symbol:
        return "oki_prefetch_kernel"
    return match.group(1) if match else symbol


def _interval(start, end):
    if type(start) is not int or type(end) is not int or end <= start:
        raise ValueError(f"invalid interval [{start}, {end})")
    return end - start


def _clock(record):
    clock = record.get("clock")
    if clock is None or record["world_size"] == 1:
        return None
    token = clock["capture_id"]
    before, after = clock["before"], clock["after"]
    if not isinstance(token, str) or not token or len(before) != 2 or len(after) != 2:
        raise ValueError("expected a capture ID and two clock barriers on each side")
    for pair in before + after:
        _interval(*pair)
    # Adjacent activity timestamps may overlap slightly on the same stream.
    sequence = [*before, record["window_ns"], *after]
    if any(a[0] >= b[0] or a[1] >= b[1] for a, b in zip(sequence, sequence[1:])):
        raise ValueError("clock barriers do not bracket the operator window")
    return token, before + after


def _align_clocks(clocks, summaries):
    """Estimate rank 0 clock minus local clock over one short replay."""
    if not any(clocks.values()):
        return dict(method="rank-start")
    if not all(clocks.values()):
        raise ValueError("mixed calibrated and uncalibrated PM captures")
    token, reference = clocks[0]
    origin = summaries[0]["window_ns"][0]
    uncertainty = 0
    for rank, (capture_id, local) in clocks.items():
        if capture_id != token:
            raise ValueError(f"rank {rank} belongs to a different capture")
        # On a common clock all participants overlap in each collective
        # barrier. Intersect the four resulting bounds on the clock offset.
        low = max(ref[0] - obs[1] for ref, obs in zip(reference, local))
        high = min(ref[1] - obs[0] for ref, obs in zip(reference, local))
        if low > high:
            raise ValueError(f"rank {rank} barriers have no common clock offset")
        if rank == 0:
            low = high = 0
        uncertainty = max(uncertainty, (high - low + 1) // 2)
        summary = summaries[rank]
        summary["clock_offset_bounds_ns"] = [low, high]
        summary["aligned_window_start_ns"] = summary["window_ns"][0] + (low + high) // 2 - origin
    return dict(method="rank0-clock", capture_id=token, reference_ns=origin, max_uncertainty_ns=uncertainty)


def _read_rank(path, metadata):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as stream:
        record = json.load(stream)
    rank, world = record["rank"], record["world_size"]
    if type(rank) is not int or type(world) is not int or not 0 <= rank < world:
        raise ValueError(f"invalid rank/world_size {rank}/{world}")
    if path.name.split(".")[0] not in (f"rank{rank}", f"rank{rank:03d}"):
        raise ValueError(f"rank {rank} does not match filename")
    if type(record["version"]) is not int or record["version"] != 1:
        raise ValueError("expected PM record version 1")
    if type(record["interval_ns"]) is not int or record["interval_ns"] <= 0:
        raise ValueError("expected a positive interval_ns")
    # Captures from the first version already enforced one pass in C++,
    # but did not persist HGPTI's pass count in the JSON.
    if "passes" in record or "sampling_mode" in record:
        passes = record.get("passes")
        if type(passes) is not int or passes != 1 or record.get("sampling_mode") != "simultaneous":
            raise ValueError("expected simultaneous single-pass PM samples")
    for key in ("case", "operator", "scope", "device", "source"):
        if not isinstance(record[key], str) or not record[key]:
            raise ValueError(f"invalid {key}")
    metrics = record["metrics"]
    if not isinstance(metrics, dict) or not metrics or not all(
        k and k not in ("start_ns", "end_ns") and isinstance(v, str) and v for k, v in metrics.items()
    ):
        raise ValueError("invalid metric names")
    if not metadata:
        metadata.update({k: record[k] for k in COMMON})
        metadata["config"] = record.get("config")
        metadata["passes"] = record.get("passes")
        metadata["target_interval_ns"] = record.get("target_interval_ns")
        # Show ICN RX/TX followed by memory reads and writes.
        order = list(metrics)
        if set(order) == {"rx", "tx", "dram_read", "dram_write"}:
            order = ["rx", "tx", "dram_read", "dram_write"]
        metadata["metric_order"] = order
        metadata["metrics_meta"] = {
            k: dict(hgpti_name=metrics[k], label=LABELS.get(k, k), unit="byte") for k in order
        }
    if record.get("config") != metadata["config"]:
        raise ValueError("inconsistent benchmark config across ranks")
    if record.get("passes") != metadata["passes"]:
        raise ValueError("inconsistent PM pass metadata across ranks")
    target_ns = record.get("target_interval_ns")
    if target_ns != metadata["target_interval_ns"]:
        raise ValueError("inconsistent PM target period across ranks")
    if target_ns is not None and (type(target_ns) is not int or target_ns < record["interval_ns"]):
        raise ValueError("invalid calibrated PM target period")
    for key in COMMON:
        if record[key] != metadata[key]:
            raise ValueError(f"inconsistent {key} across ranks")

    start, end = record["window_ns"]
    _interval(start, end)
    previous = start
    activity_edges = set()
    for left, right, symbol in record.get("activity", []):
        _interval(left, right)
        if left < previous or right > end or not isinstance(symbol, str) or not symbol:
            raise ValueError("invalid activity in operator window")
        activity_edges.update((left, right))
        previous = left
    record["activity_edges"] = sorted(activity_edges)
    # Validate the entire replay once, including samples in skipped barriers.
    intervals = []
    previous = None
    covered = 0
    for sample in record["samples"]:
        left, right = sample["start_ns"], sample["end_ns"]
        _interval(left, right)
        if previous is not None and left < previous:
            raise ValueError("overlapping or unordered samples")
        previous = right
        values = [sample[k] for k in metadata["metric_order"]]
        if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("invalid byte count")
        if right <= start or left >= end:
            continue
        if target_ns is not None and abs(right - left - target_ns) > max(100, target_ns // 100):
            raise ValueError(f"observed interval differs from {target_ns} ns target")
        covered += min(right, end) - max(left, start)
        intervals.append([left, right, *values])
    if not covered:
        raise ValueError("no samples overlap the operator window")
    if record["source"] == "HGPTI PM Sampling" and covered != end - start:
        raise ValueError("incomplete HGPTI sample coverage")
    record["samples"] = intervals
    return record


def _summarize(record, metadata, launch_index):
    """Classify original intervals against this rank's own Activity window."""
    rank = record["rank"]
    activity = record.get("activity", [])
    start, end = record["window_ns"]
    edges = (start, end)
    if launch_index is not None:
        start, end, _ = activity[launch_index]
        edges = record["activity_edges"]
        activity = [activity[launch_index]]
    duration = end - start
    bins, boundary = [], []
    covered = 0
    for sample in record["samples"]:
        left, right = sample[:2]
        if right <= start or left >= end:
            continue
        covered += min(right, end) - max(left, start)
        # Overlapping launches can put another Activity's start or end inside
        # this kernel. Only edges strictly inside a sample count as crossings.
        crosses = bisect_right(edges, left) < bisect_left(edges, right)
        target = boundary if crosses else bins
        target.append(sample)
    if not covered:
        raise ValueError("no samples overlap the selected window")
    stages = []
    for left, right, name in activity:
        label = next((key for key in STAGES if key in name), "kernel")
        stages.append([left - start, right - start, label])

    # Boundary byte counts include adjacent work. Do not clip their widths or
    # include them in the per-rank totals, even for very short operations.
    widths = [b[1] - b[0] for b in bins]
    sampled = sum(widths)
    dt = dict(dt_min_ns=min(widths), dt_max_ns=max(widths), dt_mean_ns=sampled / len(widths),
              dt_median_ns=median(widths)) if widths else {}
    per_metric = {}
    for index, (key, info) in enumerate(metadata["metrics_meta"].items(), 2):
        values = [b[index] for b in bins]
        total = sum(values) if bins else None
        per_metric[key] = dict(
            **info, **dt, samples=len(bins), nonzero_samples=sum(v > 0 for v in values),
            sum=total, max=max(values, default=None), mean_gbps=total / sampled if bins else None,
            peak_gbps=max((v / w for v, w in zip(values, widths)), default=None),
            kernel_complete_interval_ns=sampled, boundary_bytes=sum(b[index] for b in boundary),
        )
    observed = widths + [b[1] - b[0] for b in boundary]
    summary = dict(
        rank=rank, device=record["device"], window_ns=[start, end], stages=stages,
        clock_khz=record.get("clock_khz"), trigger_cycles=record.get("trigger_cycles"),
        probe_interval_ns=record.get("probe_interval_ns"),
        workload_start_ns=start, workload_end_ns=end, workload_duration_us=duration / 1000,
        interval_range_ns=[min(observed), max(observed)], interval_median_ns=median(observed),
        complete_intervals=len(bins), boundary_intervals=len(boundary),
        covered_window_ns=covered, sampled_ns=sampled, metrics=per_metric,
    )
    trace = dict(start_ns=start, end_ns=end, bins=bins, boundary=boundary)
    if launch_index is not None:
        summary["kernel_symbol"] = activity[0][2]
    return summary, trace


def _select_ranks(value, world):
    if value == "all":
        return list(range(world))
    if value == "rep":
        return sorted({0, max(0, world // 2 - 1), world // 2, world - 1})
    ranks = [int(r) for r in value.split(",") if r.strip()]
    if not ranks or len(set(ranks)) != len(ranks) or any(r < 0 or r >= world for r in ranks):
        raise ValueError(f"choose distinct ranks in [0, {world}), all or rep")
    return ranks


def _write_tables(output, metadata, summaries, traces):
    order = metadata["metric_order"]
    aligned = metadata["alignment"]["method"] == "rank0-clock"
    with (output / "timeline.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        fields = ["rank", "start_ns", "end_ns", "boundary", *(f"{k}_GBps" for k in order)]
        if aligned:
            fields += ["aligned_start_ns", "aligned_end_ns"]
        writer.writerow(fields)
        for rank in sorted(traces):
            trace = traces[rank]
            start, origin = trace["start_ns"], trace["origin_ns"]
            boundary_starts = {sample[0] for sample in trace["boundary"]}
            for left, right, *values in sorted(trace["bins"] + trace["boundary"]):
                times = [left - origin, right - origin] if aligned else []
                writer.writerow([rank, left - start, right - start, left in boundary_starts,
                                 *(v / (right - left) for v in values), *times])
    with (output / "counters.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rank", "duration_us", *(f"{k}_MB" for k in order), *(f"{k}_avg_GBps" for k in order)])
        for rank in sorted(summaries):
            summary = summaries[rank]
            metrics = summary["metrics"]
            values = [""] * (2 * len(order))
            if summary["complete_intervals"]:
                values = [metrics[k]["sum"] / 1e6 for k in order]
                values.extend(metrics[k]["mean_gbps"] for k in order)
            writer.writerow([rank, summary["workload_duration_us"], *values])


def _period_note(traces, ranks):
    """Report actual PM widths, including differing hardware periods across ranks."""
    observed = []
    medians = []
    for rank in ranks:
        trace = traces[rank]
        widths = [b[1] - b[0] for b in trace["bins"] + trace["boundary"]]
        observed.extend(widths)
        medians.append((median(widths), rank))
    typical = median(observed)
    if max(observed) - min(observed) <= max(100, typical * 0.02):
        return f"raw {typical / 1000:g} us median"
    note = f"raw median {typical / 1000:g} us, range {min(observed) / 1000:g}–{max(observed) / 1000:g} us"
    groups = []
    for period, rank in sorted(medians):
        if not groups or period > groups[-1][0][0] * 1.05:
            groups.append([])
        groups[-1].append((period, rank))
    if len(groups) > 1:
        def group_label(group):
            periods, members = zip(*group)
            who = "R" + ", R".join(map(str, sorted(members))) if len(ranks) <= 16 else f"{len(members)} ranks"
            return f"{who} ~{median(periods) / 1000:g} us"

        note += "\n" + " · ".join(map(group_label, groups))
    return note


def _plot(output, metadata, traces, ranks, dpi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator

    order = metadata["metric_order"]
    labels = metadata["metrics_meta"]
    world = metadata["world"]
    all_ranks = list(range(world))
    dense = len(ranks) > 16
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(0, max(1, world - 1))
    alignment = metadata["alignment"]
    if alignment["method"] == "rank0-clock":
        xlabel = "Time from rank 0 workload start (us)"
        clock_note = f"rank 0 GPU clock, offset uncertainty <= {alignment['max_uncertainty_ns'] / 1000:.3f} us"
    else:
        xlabel = "Time from this rank Activity window start (us)"
        clock_note = "independent rank-local origins"

    cfg = metadata["config"] or {}
    case = metadata["case"]
    if "H" in cfg and "K" in cfg:
        case = f"H{cfg['H']} K{cfg['K']}"
        if cfg.get("target") is not None:
            case += f" VIO{cfg['target']:g}"
        elif cfg.get("bias") is not None:
            case += f" bias{cfg['bias']:g}"
    title = (f"EP{world} {case} {metadata['operator']} ({metadata['scope']})"
             f"  [{metadata['hardware']['gpu_name']}]")
    if metadata["kernel"]:
        title += f"  /  #{metadata['launch_index']} {metadata['kernel']}"
    else:
        title += "  /  full operator"
    period = _period_note(traces, ranks)
    requested = metadata["requested_interval_ns"] / 1000
    step = (metadata["target_interval_ns"] or metadata["interval_ns"]) / 1000
    name = "all_rank_timelines_aligned" if len(ranks) == world else "selected_rank_timelines_aligned"
    left, right = 0, step
    missing = [r for r in ranks if not traces[r]["bins"]]
    # A boundary bin can span several kernels. Never draw it on a kernel
    # plot. It remains available in the CSV and the full-operator view.
    short = [] if metadata["kernel"] else [
        r for r in ranks if len(traces[r]["bins"]) < 2 and traces[r]["boundary"]
    ]
    with matplotlib.rc_context({"path.simplify": False}):
        fig, axes = plt.subplots(len(order), 1, figsize=(14, 3.0 * len(order)),
                                 constrained_layout=True, sharex=True, squeeze=False)
        for index, rank in enumerate(ranks):
            trace = traces[rank]
            origin = trace["origin_ns"]
            left = min(left, (trace["start_ns"] - origin) / 1000)
            right = max(right, (trace["end_ns"] - origin) / 1000)
            style = dict(color=cmap(norm(rank)), alpha=0.42, linewidth=0.65) if dense else dict(linewidth=1.0)
            if not dense:
                style["color"] = plt.get_cmap("tab20" if len(ranks) > 10 else "tab10")(index)
            if metadata["kernel"] and rank in missing:
                if not dense:
                    for ax in axes[:, 0]:
                        ax.plot([], [], label=f"Rank {rank} (N/A)", **style)
                continue
            for kind in (("bins", "boundary") if rank in short else ("bins",)):
                bins = trace[kind]
                if not bins:
                    continue
                # Subtract integer GPU timestamps before conversion to float.
                x = [((b[0] - origin) + (b[1] - origin)) / 2000 for b in bins]
                left, right = min(left, x[0]), max(right, x[-1])
                if kind == "boundary":
                    style.update(marker="o", markerfacecolor="none", linestyle="none")
                elif len(bins) == 1:
                    style.update(marker="o", markersize=4)
                for idx, ax in enumerate(axes[:, 0], 2):
                    rates = [b[idx] / (b[1] - b[0]) for b in bins]
                    peak = max(rates)
                    peak_text = f"{peak:.3g}" if 0 < peak < 0.05 else f"{peak:.1f}"
                    label = f"Rank {rank} (max {peak_text})"
                    if kind == "boundary":
                        label = f"Rank {rank} (boundary only)" if rank in missing else None
                    ax.plot(x, rates, label=label, **style)

        left, right = step * math.floor(left / step), step * math.ceil(right / step)
        for ax, key in zip(axes[:, 0], order):
            ax.axvline(0, color="#777777", linestyle="--", linewidth=0.6)
            ax.set_xlim(left, right)
            ax.set_ylim(bottom=0)
            ax.set_ylabel(f"{labels[key]['label']}\n(GB/s)")
            ax.set_xlabel(xlabel)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=16, steps=[1, 2, 5, 10]))
            ax.xaxis.set_minor_locator(AutoMinorLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=12, steps=[1, 2, 5, 10]))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.tick_params(axis="both", which="major", labelsize=8)
            ax.tick_params(axis="x", which="both", labelbottom=True)
            ax.grid(which="major", alpha=0.3, linewidth=0.6)
            ax.grid(which="minor", alpha=0.15, linewidth=0.4, linestyle=":")
            if metadata["kernel"] and len(missing) == len(ranks):
                ax.set_yticks([])
                ax.text(0.5, 0.5, "No complete sample inside this kernel", transform=ax.transAxes, ha="center")
            elif not dense:
                ax.legend(loc="upper right", ncol=2, fontsize=8)
        if dense:
            cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[:, 0].tolist(),
                                fraction=0.025, pad=0.015)
            cbar.set_label("Global rank (one curve per rank)")
            cbar.set_ticks([0, world - 1])
        warning = ""
        if metadata["kernel"] and missing:
            noun = "rank" if len(missing) == 1 else "ranks"
            warning = f"\n{len(missing)} {noun} without a complete interval (N/A). Boundary samples excluded."
        elif short:
            warning = "\nOpen circles include adjacent activity and are excluded from peaks and totals."
        fig.suptitle(f"{title}\n{len(ranks)} ranks · {period} ({requested:g} us requested) · "
                     f"{clock_note} · no smoothing{warning}", fontsize=12)
        fig.savefig(output / f"{name}.png", dpi=dpi)
        fig.savefig(output / f"{name}.pdf")
        plt.close(fig)

    fig, axes = plt.subplots(len(order), 1, figsize=(14, max(3.0, 2.2 * len(order))),
                             sharex=True, constrained_layout=True, squeeze=False)
    for ax, key in zip(axes[:, 0], order):
        totals = [metadata["ranks"][r]["metrics"][key]["sum"] for r in all_ranks]
        ax.bar(all_ranks, [v / 1e6 if v is not None else math.nan for v in totals], width=0.9, color="#177f99")
        ax.set_xlim(-0.6, world - 0.4)
        if all(v is None for v in totals):
            ax.set_yticks([])
        for rank, value in enumerate(totals):
            if value is None:
                ax.text(rank, 0.1, "N/A", ha="center", transform=ax.get_xaxis_transform(), fontsize=8)
        ax.set_ylabel(f"{labels[key]['label']}\n(Total MB)")
        ax.grid(axis="y", alpha=0.25)
    axes[-1, 0].set_xlabel(f"Global rank (1 domain x {world} PPUs)")
    fig.suptitle(f"{title} — per-rank PM totals\n"
                 "Complete intervals inside Activity window only. Boundary bytes reported in summary.json",
                 fontsize=12)
    fig.savefig(output / "all_rank_counters.png", dpi=dpi)
    fig.savefig(output / "all_rank_counters.pdf")
    plt.close(fig)

    sources = {k: metadata[k] for k in ("raw_root", "metric_order", "metrics_meta", "hardware", "kernel",
                                        "launch_index", "passes", "sampling_mode",
                                        "requested_interval_ns", "interval_ns", "target_interval_ns",
                                        "observed_interval_ns", "alignment")}
    sources.update(samples=str((output / "pm_samples.json.gz").resolve()), ranks=ranks,
                   xlim_us=[left, right], timestamp_semantics="interval midpoint",
                   smoothing=False, resampling=False, boundary_only_ranks=missing, boundary_marker_ranks=short)
    (output / "plot_sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    return output / f"{name}.png"


def _rank_files(directory):
    return sorted([*directory.glob("rank*.json.gz"), *directory.glob("rank*.json")])


def _windows(records, view, include_sync):
    """Select corresponding launches by ordinal, without merging repeated calls."""
    if view == "operator":
        return [(None, None)]
    reference = [_kernel_name(a[2]) for a in records[0].get("activity", [])]
    for rank, record in records.items():
        names = [_kernel_name(a[2]) for a in record.get("activity", [])]
        if names != reference:
            raise ValueError(f"rank {rank}: Activity sequence differs from rank 0. Use --view operator.")
    if not reference:
        return [(None, None)]  # Legacy captures without kernel boundaries.
    skip = {"memcpy", "memset"}
    if not include_sync:
        skip.add("inter_rank_sync_impl")
    windows = [(index, name) for index, name in enumerate(reference) if name not in skip]
    if not windows:
        raise ValueError("no compute kernels in capture. Use --include-sync or --view operator.")
    if view == "both" and (len(reference) != 1 or any(
        rec["activity"][0][:2] != rec["window_ns"] for rec in records.values()
    )):
        windows.insert(0, (None, None))
    return windows


def export_pm(directory, output, *, ranks="all", plot=True, world=None, dpi=160, view="kernel", include_sync=False):
    """Validate the full capture. Rank selection only affects the timeline."""
    metadata, records, clocks = {}, {}, {}
    for path in _rank_files(directory):
        try:
            record = _read_rank(path, metadata)
            rank = record["rank"]
            if rank in records:
                raise ValueError(f"duplicate capture for rank {rank}")
            records[rank] = record
            clocks[rank] = _clock(record)
        except (KeyError, TypeError, ValueError, OSError, EOFError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if not records or len(records) != metadata["world_size"]:
        raise ValueError(f"{directory}: incomplete capture, found ranks {sorted(records)}")
    if world is not None and world != len(records):
        raise ValueError(f"{directory}: expected world size {world}, found {len(records)} ranks")
    selected = _select_ranks(ranks, len(records))
    windows = _windows(records, view, include_sync)
    outputs = []
    for index, name in windows:
        destination = output
        if index is not None and len(windows) > 1:
            slug = re.sub(r"[^a-zA-Z0-9_]+", "_", name)[:80]
            destination = output / "kernels" / f"{index+1:02d}_{slug}"
        info = dict(metadata, kernel=name, launch_index=None if index is None else index + 1)
        summaries, traces = {}, {}
        for rank, record in records.items():
            try:
                summaries[rank], traces[rank] = _summarize(record, info, index)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{directory}/rank{rank} ({name or 'operator'}): {exc}") from exc
        outputs.append(_export_window(directory, destination, info, summaries, traces, clocks, selected, plot, dpi))
    return outputs


def _export_window(directory, output, metadata, summaries, traces, clocks, selected, plot, dpi):
    # The same four barriers bound the offsets for every launch. Changing
    # the reference to rank 0's kernel start preserves each peer's lag.
    alignment = _align_clocks(clocks, summaries)
    warnings = []
    for rank, summary in summaries.items():
        origin = summary["window_ns"][0] - summary.get("aligned_window_start_ns", 0)
        summary["timeline_origin_ns"] = traces[rank]["origin_ns"] = origin
        if not summary["complete_intervals"]:
            warnings.append(f"rank {rank}: no complete PM intervals")
        else:
            for key, metric in summary["metrics"].items():
                if metric["sum"] == 0:
                    warnings.append(f"rank {rank}: {key} has zero measured activity")
    aligned = alignment["method"] == "rank0-clock"
    measured = [s["interval_median_ns"] for s in summaries.values()]
    metadata["requested_interval_ns"] = metadata["interval_ns"]
    if metadata["target_interval_ns"] is not None:
        metadata["interval_ns"] = metadata["target_interval_ns"]
    metadata.update(verified=True, world=len(traces), ranks_per_domain=len(traces), warnings=warnings,
                    observed_interval_ns=dict(min_rank_median=min(measured), max_rank_median=max(measured)),
                    hardware=dict(gpu_name=summaries[0]["device"]), timestamp_domain="gpu",
                    sampling_mode="simultaneous", window="kernel" if metadata["kernel"] else "operator",
                    raw_root=str(directory.resolve()), alignment=alignment,
                    time_origin="rank 0 window start" if aligned else "per-rank window start")
    output.mkdir(parents=True, exist_ok=True)
    _write_tables(output, metadata, summaries, traces)
    (output / "verification.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with gzip.open(output / "pm_samples.json.gz", "wt", compresslevel=3) as stream:
        json.dump(dict(**metadata, ranks=traces), stream, separators=(",", ":"))
    report = dict(**metadata, ranks=summaries, plotted_ranks=selected if plot else [])
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    path = _plot(output, report, traces, selected, dpi) if plot else None
    return dict(pm_dir=str(directory), output=str(output), operator=metadata["operator"],
                scope=metadata["scope"], kernel=metadata["kernel"], launch_index=metadata["launch_index"],
                world=len(traces), plot=str(path) if path else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world", type=int, help="Expected world size (default: inferred from rank 0)")
    parser.add_argument("--ranks", default="all", help="Plot all ranks, rep (four representative ranks), or 0,3,7")
    parser.add_argument("--view", choices=("kernel", "operator", "both"), default="kernel",
                        help="One plot per kernel launch (default), the full operator or both")
    parser.add_argument("--include-sync", action="store_true", help="Also export individual rank barriers")
    parser.add_argument("--no-plot", action="store_true", help="Only validate and export CSV and JSON")
    parser.add_argument("--dpi", type=int, default=160, help="PNG resolution (default: 160)")
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    root = args.root.resolve()
    directories = [root] if _rank_files(root) else sorted(p for p in root.rglob("pm") if p.is_dir() and _rank_files(p))
    if not directories:
        parser.error(f"no PM captures under {root}")
    outputs = []
    for directory in directories:
        output = args.output if len(directories) == 1 else args.output / directory.parent.relative_to(root)
        try:
            outputs.extend(export_pm(directory, output, ranks=args.ranks, plot=not args.no_plot,
                                     world=args.world, dpi=args.dpi, view=args.view, include_sync=args.include_sync))
        except ValueError as exc:
            parser.error(str(exc))
    print(json.dumps(dict(verified=True, captures=len(directories), outputs=outputs), indent=2))


if __name__ == "__main__":
    main()
