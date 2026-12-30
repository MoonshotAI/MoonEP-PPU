"""Check the published kernel table and aggregation of shuffled benchmark runs."""

import json
import os
import sys
from itertools import product
from pathlib import Path

import pytest

from benchmarks import generate_report as report


CASES = list(product((8, 16, 32, 64), (0.01, 0.2, 5, 10, 30)))
NAMES = ["planning", "prefetch", "grad_reduce", "dispatch_fwd", "dispatch_bwd",
         "combine_fwd", "combine_bwd", "dispatch_epilogue", "combine_prologue"]


def test_published_table_structure():
    lines = Path(report.__file__).with_name("BENCH_M890P.md").read_text(encoding="utf-8").splitlines()
    assert all(line.startswith("|") and line.endswith("|") for line in lines)
    header, separator, *rows = [line.strip("| ").split(" | ") for line in lines]
    assert header == ["EP", "Max VIO (target / actual)", *(f"{name} (µs)" for name in NAMES)]
    assert separator == ["---:"] * len(header)
    for (ep, target), cells in zip(CASES, rows, strict=True):
        assert len(cells) == len(header)
        level, actual = cells[1].split(" / ")
        assert (cells[0], level) == (str(ep), f"{target:g}")
        assert 0 <= float(actual) < float("inf")
        assert all(0 < float(value) < float("inf") for value in cells[2:])


def timing_rows(offset=0):
    rows = []
    for i, (ep, level, op) in enumerate(report.expected_keys(), 1):
        t = 10 * i + offset
        rows.append(dict(
            **report.SHAPE, ep=ep, target_max_vio=level, bias=0.1,
            realized_max_vio=0.037 if level == 0.01 else level,
            operator=op, scope="core", p10_us=t - 1, p50_us=t, p90_us=t + 1, iqr_pct=1,
            num_sms=8, padding=128, seed=1234, copy=False, grad_projs=3, nremote=None,
        ))
    return rows


@pytest.fixture
def runs(tmp_path):
    settings = dict(world=64, samples=25, inner=8, warmup_replays=16, cudagraph=True)
    for run, offset in enumerate((2, 7, 1), 1):
        rows = timing_rows(offset)
        path = tmp_path / f"skew-{run}"
        path.mkdir()
        shuffled = rows[run:] + rows[:run]
        shuffled.append(dict(rows[1], scope="api", p10_us=1, p50_us=2, p90_us=3))
        shuffled.append(dict(rows[1], operator="prefetch_mxfp8"))
        (path / "summary.json").write_text(json.dumps(dict(settings, rows=shuffled)))

    return tmp_path


def test_only_core_timings_are_aggregated(runs):
    results = list(report.summarize(runs))
    assert [(r["ep"], r["target_max_vio"], r["operator"]) for r in results] == [
        (ep, level, op) for ep, level in CASES for op in NAMES
    ]
    for i, row in enumerate(results, 1):
        assert row["scope"] == "core"
        assert row["p50_us"] == 10 * i + 2
        assert set(row) == {
            "ep", *report.SHAPE, "target_max_vio", "realized_max_vio", "operator", "scope", "p50_us",
        }


def test_cli_requires_runs(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["generate_report.py", "--check"])
    with pytest.raises(SystemExit) as error:
        report.main()
    assert error.value.code == 2


@pytest.mark.parametrize("redirect", [False, True])
def test_cli_only_writes_markdown_and_check_is_read_only(runs, monkeypatch, redirect):
    out = runs / "report" if redirect else runs
    argv = ["generate_report.py", "--runs", str(runs)]
    if redirect:
        argv.extend(["--output-dir", str(out)])
    before = {p for p in runs.rglob("*") if p.is_file()}
    monkeypatch.setattr(sys, "argv", argv)
    report.main()
    table = out / "BENCH_M890P.md"
    assert {p for p in runs.rglob("*") if p.is_file()} == before | {table}
    assert table.read_text(encoding="utf-8") == report.render(timing_rows(offset=2))

    monkeypatch.setattr(sys, "argv", [*argv, "--check"])
    os.utime(table, (1, 1))
    stamp = table.stat().st_mtime_ns
    report.main()
    assert table.stat().st_mtime_ns == stamp
    table.write_text("stale")
    with pytest.raises(SystemExit) as error:
        report.main()
    assert error.value.code != 0
    assert table.read_text() == "stale"


def test_one_table_in_kernel_order():
    lines = report.render(timing_rows()).splitlines()
    assert lines[0].strip("| ").split(" | ")[2:] == [f"{name} (µs)" for name in NAMES]
    for i, ((ep, target), line) in enumerate(zip(CASES, lines[2:], strict=True)):
        cells = [cell.strip() for cell in line[1:-1].split("|")]
        actual = 0.037 if target == 0.01 else target
        assert cells[:2] == [str(ep), f"{target:g} / {actual:.4f}"]
        assert list(map(float, cells[2:])) == [10 * (9 * i + j) for j in range(1, 10)]


def test_rejects_zero_bias_for_positive_targets(runs):
    path = runs / "skew-1" / "summary.json"
    data = json.loads(path.read_text())
    data["rows"][0]["bias"] = 0.0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Expected sampled routes"):
        report.load_run(runs, 1)


def test_rejects_incomplete_duplicate_and_mismatched_timings():
    rows = timing_rows()
    with pytest.raises(ValueError, match="Missing"):
        report.index_rows(rows[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        report.index_rows(rows + [rows[0]])
    with pytest.raises(ValueError, match="shape"):
        report.index_rows([*rows[:-1], dict(rows[-1], H=rows[-1]["H"] * 2)])
    with pytest.raises(ValueError, match="Inconsistent"):
        report.index_rows([dict(rows[0], realized_max_vio=0.05), *rows[1:]])
    with pytest.raises(ValueError, match="Invalid realized"):
        report.index_rows([dict(rows[0], realized_max_vio=float("nan")), *rows[1:]])
