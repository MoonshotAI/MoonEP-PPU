"""Generate BENCH_M890P.md from three bench_comm runs."""

import argparse
import json
import math
from itertools import product
from pathlib import Path
from statistics import median


GROUPS = (8, 16, 32, 64)
LEVELS = (0.01, 0.2, 5, 10, 30)
SHAPE = dict(S=8192, H=3584, K=16, E=896, Hp=3072)
KERNELS = (
    "planning", "prefetch", "grad_reduce", "dispatch_fwd", "dispatch_bwd",
    "combine_fwd", "combine_bwd", "dispatch_epilogue", "combine_prologue",
)
REPEATS = 3


def expected_keys():
    return product(GROUPS, LEVELS, KERNELS)


def index_rows(rows):
    """Match by workload and operation even when the runs have different row orders."""
    result = {}
    realized = {}
    for row in rows:
        if row["scope"] != "core" or row["operator"] not in KERNELS:
            continue
        if row["target_max_vio"] in ("", None):
            raise ValueError("Missing target Max VIO")
        level = float(row["target_max_vio"])
        key = int(row["ep"]), level, row["operator"]
        if any(int(row[field]) != value for field, value in SHAPE.items()):
            raise ValueError(f"Unexpected shape for {key}, expected {SHAPE}")
        if key in result:
            raise ValueError(f"Duplicate measurement {key}")
        actual = float(row["realized_max_vio"])
        if not 0 <= actual <= SHAPE["E"] / SHAPE["K"] - 1:
            raise ValueError(f"Invalid realized Max VIO for {key}")
        if realized.setdefault(key[:2], actual) != actual:
            raise ValueError(f"Inconsistent realized Max VIO for {key[:2]}")
        if not 0 < float(row["p50_us"]) < math.inf:
            raise ValueError(f"Invalid P50 for {key}")
        result[key] = row
    expected = set(expected_keys())
    missing = expected - result.keys()
    extra = result.keys() - expected
    if missing or extra:
        raise ValueError(f"Missing {len(missing)} measurements, unexpected {len(extra)}. "
                         f"Example: {next(iter(missing or extra))}")
    return result


def load_run(directory, run):
    path = directory / f"skew-{run}" / "summary.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    required = dict(world=64, samples=25, inner=8, warmup_replays=16, cudagraph=True)
    if any(report[k] != v for k, v in required.items()):
        raise ValueError(f"Unexpected timing settings in {path}")
    settings = dict(num_sms=8, padding=128, seed=1234, copy=False, grad_projs=3, nremote=None)
    for row in report["rows"]:
        if any(row[k] != v for k, v in settings.items()):
            raise ValueError(f"Unexpected operator settings in {path}")
        target = row["target_max_vio"]
        if target is not None and target > 0 and not 0 < row["bias"] < math.inf:
            raise ValueError(f"Expected sampled routes for positive Max VIO in {path}")
        if not 0 <= row["iqr_pct"] < math.inf:
            raise ValueError(f"Invalid dispersion in {path}")
        if not 0 < row["p10_us"] <= row["p50_us"] <= row["p90_us"] < math.inf:
            raise ValueError(f"Invalid latency distribution in {path}")
    return index_rows(report["rows"])


def summarize(directory):
    runs = [load_run(directory, n) for n in range(1, REPEATS + 1)]
    for key in expected_keys():
        ep, level, op = key
        samples = [run[key] for run in runs]
        yield dict(
            ep=ep, **SHAPE, target_max_vio=level,
            realized_max_vio=round(median(s["realized_max_vio"] for s in samples), 6),
            operator=op, scope="core", p50_us=round(median(s["p50_us"] for s in samples), 3),
        )


def render(timings):
    data = index_rows(timings)
    headers = ["EP", "Max VIO (target / actual)", *(f"{op} (µs)" for op in KERNELS)]

    def line(cells):
        return "| " + " | ".join(cells) + " |"

    lines = [line(headers), line(["---:"] * len(headers))]
    for ep, level in product(GROUPS, LEVELS):
        actual = float(data[ep, level, KERNELS[0]]["realized_max_vio"])
        values = [float(data[ep, level, op]["p50_us"]) for op in KERNELS]
        lines.append(line([str(ep), f"{level:g} / {actual:.4f}", *(f"{v:.1f}" for v in values)]))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Directory containing skew-{1,2,3}/summary.json")
    parser.add_argument("--output-dir", type=Path, help="Destination for BENCH_M890P.md (default: --runs)")
    parser.add_argument("--check", action="store_true", help="Check the existing table without writing files")
    args = parser.parse_args()
    target = (args.output_dir or args.runs) / "BENCH_M890P.md"
    try:
        content = render(summarize(args.runs))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if args.check:
        if not target.is_file() or target.read_text(encoding="utf-8") != content:
            parser.error(f"{target} is missing or out of date")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
