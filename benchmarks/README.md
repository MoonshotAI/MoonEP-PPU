# PPU communication benchmarks

[Results](BENCH_M890P.md) · [Generate the report](#generate-the-benchmark-report)

Run [bench_comm](bench_comm.py) from the repository root after following the
[MoonEP build instructions](../README.md#build-and-test). It measures token
routing, token communication and expert transfers. Hardware counter collection
is optional.

## Quick start

Time one workload on four PPUs. Set `--local-size` to the number of devices
you want to use and choose a fresh output directory for each run.

```bash
python -m benchmarks.bench_comm launch --local-size 4 \
    --tokens 1024 --hidden 1024 --hp 512 --experts 128 --topk 4 --max-vio 5 \
    --operators dispatch,combine,dedup --scope both --output runs/tokens
```

Open `runs/tokens/summary.csv` or inspect `rows` in `summary.json`. Each row
identifies a workload, operator and scope. Compare `p50_us` for typical latency
and `p90_us` for slower samples. Check `realized_max_vio` to see how closely the
generated routing matched your target.

## Operators and scopes

`--operators` accepts a comma-separated list of names and groups. Repeated
operators run once. The default `--operators all` runs every option below
except `prefetch_mxfp4`.

| Selection | Measurement |
| --- | --- |
| `planning` | Routing and replica placement, core only |
| `dispatch` | `dispatch_fwd` sends BF16 hidden rows and FP32 route weights and builds the duplicate map. `dispatch_bwd` reuses the map and sends hidden rows alone. |
| `dedup` | `dispatch_epilogue` expands duplicate rows locally. `combine_prologue` sums them into the primary rows. Both are core only and skipped at K = 1. |
| `combine` | `combine_fwd` gathers BF16 rows. `combine_bwd` also gathers FP32 route weights. |
| `prefetch`, `prefetch_mxfp8` | Three BF16 or MXFP8 weight projections, including block scales for MXFP8 |
| `grad_reduce` | FP32 gradient reduction and clearing of consumed slots. Use `--grad-projs 1` for a single projection in core scope. |
| `prefetch_mxfp4` | Packed MXFP4 projections with block scales. `prefetch_all` selects all three weight formats. |

The default `--scope core` times each low-level operation, including any
synchronization inside it. Dispatch and combine exclude planning and local
duplicate handling. Both combine variants include a rank barrier before the
gather. Gradient reduction includes scheduling, reduction and slot clearing.

`--scope api` times the public `Buffer` call. Forward dispatch includes
planning, and both dispatch and combine include local duplicate handling.
The benchmark uses zero-copy views by default. Add `--copy` to include API
boundary copies. `--scope both` reports each available scope separately.

Expert transfers normally follow the planner's replica table. To replicate
every expert owned by rank 1 to the next two ranks and measure weight
prefetch and gradient reduction, run

```bash
python -m benchmarks.bench_comm launch --local-size 4 \
    --tokens 1024 --hidden 1024 --hp 512 --experts 128 --topk 4 --max-vio 5 \
    --operators prefetch_all,grad_reduce --owner-rank 1 --nremote 2 --output runs/owner
```

## Workloads

The default sweep runs 20 cases per EP size, combining two hidden widths,
two top-k values and five levels of routing imbalance. Expert buffers can
be large at small EP sizes. Start with the smaller dimensions above if
memory is limited.

| Dimension | Option | Default sweep |
| --- | --- | --- |
| Tokens per rank (S) | `--tokens` | 8192 |
| Hidden width (H) | `--hidden` | 3584, 7168 |
| Expert intermediate width (Hp) | `--hp` | 3072 |
| Experts (E) | `--experts` | 896 |
| Routes per token (K) | `--topk` | 8, 16 |
| Target Max VIO | `--max-vios` | 0.01, 0.2, 5, 10, 30 |

Max VIO is the largest global expert token count divided by the mean, minus
one. Choose targets between 0 and E/K − 1. Use `--max-vio` for a single
target or `--bias` to set the standard deviation of the log routing weights.
Both default to H = 3584 and K = 16. A bias of zero requests round-robin
routing, which requires complete expert shards and distinct routes.

By default, `--ep` uses every rank. This example previews two targets on
ranks 0–1 and then ranks 0–3 without loading PyTorch. With multiple EP
sizes, case names start with the group size, such as `ep2_h1024_k4_vio5`.

```bash
python -m benchmarks.bench_comm launch --local-size 4 --ep 2,4 \
    --tokens 1024 --hidden 1024 --hp 512 --experts 128 --topk 4 \
    --max-vios 0.2,5 --dry-run
```

- **Explicit shapes.** Supply space-separated `S,H,K,E` tuples with a shared
  `--hp`. For example, `--shapes 1024,1024,4,128 2048,2048,8,256 --hp 1024`
  runs two cases. Use a single `--max-vio` or `--bias` to change the default
  target of zero for explicit shapes.
- **Alignment.** H × Hp must be divisible by 64 for BF16, 128 for MXFP8 and
  256 for packed MXFP4. MXFP4 also requires both dimensions to be even.

For multi-node runs, launch once per node with shared output storage, matching
`--nnodes`, `--local-size`, `--master-addr` and `--master-port`, and a unique
`--node-rank`. Cross-node groups require fabric memory handles on every rank.
Under torchrun, use `-m benchmarks.bench_comm rank` in place of the launcher.

## Reading timings

The benchmark warms up each operator before graph capture. Each graph replay
contains `--inner` invocations (default 8). Stream events bracket only the
operator, excluding input preparation and the benchmark barrier. Use
`--no-cudagraph` for eager calls, which can include host submission gaps.

After `--warmup-replays` (default 16), each replay contributes one sample.
The benchmark takes the slowest rank in the EP group for each invocation,
then averages those times within the replay. Rank 0 summarizes the measured
replays (`--samples`, default 25).
An interquartile range above 5% of P50 triggers the `UNSTABLE` flag. Use
`--save-per-rank` for local event times in `ranks/rankNNN.json.gz`.

`gbps` reports logical payload divided by P50 latency in decimal GB/s.

- Dispatch and combine count S × K × H × 2 bytes, including repeated routes.
  Planning has no payload bandwidth.
- Local duplicate kernels count the mean BF16 bytes read and written per rank.
- Expert transfers count the larger of peak remote send and receive bytes
  across ranks, including projections and scales. `two_stage_experts` records
  how many experts actually use relays for these transfers. Other operators
  report the planner's candidate count. `max_send` and `max_recv` count
  remote replica slots before relay selection.

## Generate the benchmark report

Run [generate_report.py](generate_report.py) with Python 3.10 or later.
It reads three `summary.json` files from `runs/skew-1`, `runs/skew-2` and
`runs/skew-3` and writes `runs/BENCH_M890P.md`. Use `--check` to compare the
table with the same runs without writing any files.

```bash
python benchmarks/generate_report.py --runs runs
python benchmarks/generate_report.py --runs runs --check
```

The [published table](BENCH_M890P.md) reports the median of three P50s in
microseconds. Each rank starts with 8,192 BF16 tokens of width 3,584. Each
token selects 16 of 896 experts with intermediate width 3,072. The five
target Max VIO levels are 0.01, 0.2, 5, 10 and 30.

All five targets use the same seeded multinomial sampling without replacement.
The benchmark tunes the lognormal bias by bisection and keeps the closest
observed draw. Even near-uniform probabilities can produce a Max VIO above
0.01. The table shows both the target and the measured imbalance.

The table covers nine core operations, including BF16 prefetch and both
local duplicate operations. It omits the MXFP8 prefetch measurement from
the default sweep.

### Collect a new run

On eight nodes with eight PPUs each in one ICN fabric, export a common
`MASTER_ADDR` and a distinct `NODE_RANK` from 0 to 7. Run this block on
every node from the repository root with a shared `runs` directory. Each EP
size uses the first ranks of the same job.

```bash
set -e
export MOONEP_MEM_HANDLE_TYPE=fabric
common=(--nnodes 8 --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR"
        --local-size 8 --ep 8,16,32,64 --max-vios 0.01,0.2,5,10,30
        --tokens 8192 --hidden 3584 --topk 16 --experts 896 --hp 3072)
for i in 1 2 3; do
    python -m benchmarks.bench_comm launch "${common[@]}" \
        --operators planning,prefetch,grad_reduce,dispatch,combine,dedup \
        --scope core --samples 25 --warmup-replays 16 --inner 8 \
        --output "runs/skew-$i"
done
```

To update the published table, run the generator on rank 0's node after
all three runs finish. It checks all 20 cases before writing
`benchmarks/BENCH_M890P.md`.

```bash
python benchmarks/generate_report.py --runs runs --output-dir benchmarks
```

## Hardware counters

To profile ICN and HBM traffic, use a PPU SDK with HGPTI, a C++ compiler,
Ninja and exclusive access to the device counters. The benchmark builds the
HGPTI adapter on demand in the PyTorch extension cache. If setup fails, check
whether another profiler or monitoring service has reserved the counters.

```bash
python -m benchmarks.bench_comm launch --local-size 4 \
    --tokens 1024 --hidden 1024 --hp 512 --experts 128 --topk 4 --max-vio 5 \
    --operators dispatch,combine --scope core --pm --output runs/pm
python -m benchmarks.plot_pm runs/pm --output runs/plots
```

Timing finishes and the summary is saved before profiling starts. For each
selected case, operator and scope, HGPTI samples a separate warmed graph replay.
All metrics must fit in one counter pass. Before sharing captures or exported
summaries, check for local hostnames, device names and absolute paths.
The following options enable profiling and require `--output`.

- `--pm-ops dispatch` profiles a subset of the timed operators.
- `--pm-cases h1024_k4_vio5` selects cases by name. Find names with `--dry-run`.
- `--metrics rx,tx` records ICN traffic alone. The default set also includes
  `dram_read,dram_write`. Select `rx_user,tx_user` for ICN user data or
  `pcie_rx,pcie_tx` for PCIe traffic.

`--pm-interval-ns` requests a sampling period (default 25000 ns). The sampler
raises the target to the slowest rank's measured minimum when necessary.
Use the recorded timestamps for analysis. Each rank writes its capture to
`cases/<case>/<operator>_<scope>/pm/rankN.json.gz`. An invalid capture triggers
up to two collective retries.

### Plotting and export

[plot_pm](plot_pm.py) accepts a run, case, operator or `pm` directory. It
validates all ranks even when `--ranks` selects a subset. Plotting requires
Matplotlib. Use `--no-plot` for CSV and JSON export with the standard library.

```bash
python -m benchmarks.plot_pm runs/pm/cases/h1024_k4_vio5/dispatch_fwd_core \
    --view both --ranks 0,3 --output runs/dispatch
python -m benchmarks.plot_pm runs/pm --no-plot --output runs/tables
```

The default `--view kernel` matches launches by name and order across ranks.
It skips copies, memsets and rank barriers. Add `--include-sync` to include
barriers. Use `--view operator` to see the full replay, including copies and
synchronization, or `--view both` to export both views when their windows differ.

Each timeline shows device-wide traffic during a launch, including peer
accesses. The plotter aligns ranks to rank 0 and reports clock uncertainty.
Only complete intervals contribute to bandwidth curves, peaks and totals.
Short kernels may have no complete intervals, leaving their summary fields
empty. Boundary samples can overlap adjacent windows, so avoid summing their
raw counts across kernels.

| Output | Contents |
| --- | --- |
| `all_rank_timelines_aligned.png` or `selected_rank_timelines_aligned.png` | Per-rank bandwidth over time |
| `all_rank_counters.png`, `counters.csv` | Total MB and mean bandwidth per rank |
| `timeline.csv`, `pm_samples.json.gz` | Timestamps, byte counts and boundary flags |
| `summary.json`, `verification.json` | Interval statistics, clock bounds and validation warnings |
