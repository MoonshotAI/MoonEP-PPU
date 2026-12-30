import csv
import gzip
import json

from benchmarks import plot_pm


def test_counter_csv_preserves_small_transfers(tmp_path):
    output = tmp_path / "export"
    # Rank 0 has one complete interval. Rank 1 sees only a boundary interval.
    for rank, end in enumerate((25_000, 1)):
        record = dict(
            version=1, source="HGPTI PM Sampling", device="test", case="small",
            operator="dispatch_fwd", scope="core", rank=rank, world_size=2,
            metrics={"rx": "icnlrx__bytes.sum", "tx": "icnltx__bytes.sum"}, interval_ns=25_000,
            window_ns=[0, end], activity=[[0, end, "dispatch_impl"]],
            samples=[dict(start_ns=0, end_ns=25_000, rx=64, tx=0)],
        )
        (tmp_path / f"rank{rank}.json").write_text(json.dumps(record))

    plot_pm.main([str(tmp_path), "--output", str(output), "--no-plot"])
    with (output / "counters.csv").open(newline="") as stream:
        measured, boundary = csv.DictReader(stream)
    assert float(measured["rx_MB"]) == 64 / 1e6
    assert float(measured["rx_avg_GBps"]) == 64 / 25_000
    assert float(measured["tx_MB"]) == float(measured["tx_avg_GBps"]) == 0
    assert float(boundary["duration_us"]) == 0.001
    assert boundary["rx_MB"] == boundary["rx_avg_GBps"] == ""


def test_overlapping_activity_excludes_crossing_samples_from_both_kernels(tmp_path):
    output = tmp_path / "export"
    counts = [1, 64, 128, 2]
    # Rank 0's 64 B sample crosses B's start. Rank 1's 128 B sample crosses A's end.
    for rank, (a_end, b_start) in enumerate(((50_000, 49_500), (50_500, 50_000))):
        record = dict(
            version=1, source="HGPTI PM Sampling", device="test", case="overlap",
            operator="dispatch_fwd", scope="core", rank=rank, world_size=2,
            metrics={"rx": "icnlrx__bytes.sum"}, interval_ns=25_000,
            window_ns=[0, 100_000], activity=[[0, a_end, "A"], [b_start, 100_000, "B"]],
            samples=[dict(start_ns=i * 25_000, end_ns=(i + 1) * 25_000, rx=n) for i, n in enumerate(counts)],
        )
        (tmp_path / f"rank{rank}.json").write_text(json.dumps(record))

    plot_pm.main([str(tmp_path), "--output", str(output), "--view", "both", "--no-plot"])
    for directory, expected, boundaries in (
        (output, (counts, counts), []),
        (output / "kernels/01_A", ([1], [1, 64]), [64, 128]),
        (output / "kernels/02_B", ([128, 2], [2]), [64, 128]),
    ):
        summaries = json.loads((directory / "summary.json").read_text())["ranks"]
        with gzip.open(directory / "pm_samples.json.gz", "rt") as stream:
            traces = json.load(stream)["ranks"]
        for rank, values in enumerate(expected):
            metric = summaries[str(rank)]["metrics"]["rx"]
            assert metric["sum"] == sum(values)
            assert metric["mean_gbps"] == sum(values) / (len(values) * 25_000)
            assert metric["peak_gbps"] == max(values) / 25_000
            assert metric["boundary_bytes"] == (boundaries[rank] if boundaries else 0)
            assert [sample[2] for sample in traces[str(rank)]["bins"]] == values
        with (directory / "timeline.csv").open(newline="") as stream:
            flagged = [(row["rank"], float(row["rx_GBps"])) for row in csv.DictReader(stream)
                       if row["boundary"] == "True"]
        assert flagged == [(str(rank), n / 25_000) for rank, n in enumerate(boundaries)]
