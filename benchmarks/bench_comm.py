"""Benchmark MoonEP on PPU, optionally sampling ICN and HBM in a second pass.

Use 'launch' once per node, or 'rank' (the default) under torchrun. Run
'python -m benchmarks.plot_pm RUN --output PLOTS' to plot the recorded counters.
"""

import argparse
import csv
import gc
import gzip
import json
import math
import os
import shlex
import signal
import statistics
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from itertools import product
from pathlib import Path

# Retain the original torchrun benchmarks/bench_comm.py entry point.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.utils.maxvio import calibrate, supports_round_robin
from benchmarks.utils.pm import DEFAULT_METRICS, METRICS, capture, collective_step

DISPATCH = ("dispatch_fwd", "dispatch_bwd")
COMBINE = ("combine_fwd", "combine_bwd")
LOCAL = ("dispatch_epilogue", "combine_prologue")
PREFETCH = ("prefetch", "prefetch_mxfp8", "prefetch_mxfp4")
DEFAULT = ("planning", *DISPATCH, *LOCAL, *COMBINE, "prefetch", "prefetch_mxfp8", "grad_reduce")
ALIASES = dict(all=DEFAULT, dispatch=DISPATCH, combine=COMBINE, dedup=LOCAL, prefetch_all=PREFETCH)

DEFAULT_TOKENS = 8192
DEFAULT_EXPERTS = 896
DEFAULT_INTERMEDIATE = 3072
HIDDEN_SIZES = (3584, 7168)
TOPKS = (8, 16)
DEFAULT_MAX_VIOS = (0.01, 0.2, 5, 10, 30)


def operators(value):
    result = []
    for token in value.split(","):
        token = token.strip()
        for name in ALIASES.get(token, (token,)):
            if name not in (*DEFAULT, *PREFETCH):
                raise argparse.ArgumentTypeError(f"unknown operator {name!r}")
            if name not in result:
                result.append(name)
    return tuple(result)


@dataclass(frozen=True)
class Case:
    name: str
    ep: int
    S: int
    H: int
    K: int
    E: int
    Hp: int
    bias: float | None
    target: float | None


def measurements(args, case):
    """Yield each meaningful operator/scope pair exactly once."""
    for name in args.operators:
        if name in LOCAL and case.K == 1:
            continue
        if name == "planning" or name in LOCAL:
            yield name, "core"
        else:
            for scope in (("core", "api") if args.scope == "both" else (args.scope,)):
                yield name, scope


def make_cases(args, world):
    eps = [int(ep) for ep in args.ep.split(",")] if args.ep is not None else [world]
    if any(not 1 <= ep <= min(world, 64) for ep in eps):
        raise ValueError(f"--ep must be in [1, {min(world, 64)}]")
    if args.nremote is not None and not (0 <= args.owner_rank < min(eps) and 0 <= args.nremote < min(eps)):
        raise ValueError("--nremote and --owner-rank must be in [0, ep)")
    single = args.bias is not None or args.max_vio is not None
    hp = DEFAULT_INTERMEDIATE if args.hp is None else args.hp
    if args.shapes:
        if any(x is not None for x in (args.hidden, args.topk, args.tokens, args.experts, args.max_vios)) or args.sweep:
            raise ValueError("use --shapes or a dimension sweep")
        shapes = [tuple(map(int, shape.split(","))) for shape in args.shapes]
        if any(len(shape) != 4 for shape in shapes):
            raise ValueError("each --shapes entry must contain S,H,K,E")
    else:
        hidden = HIDDEN_SIZES[:1] if single else HIDDEN_SIZES
        topk = TOPKS[-1:] if single else TOPKS
        if args.hidden is not None:
            hidden = (args.hidden,)
        if args.topk is not None:
            topk = (args.topk,)
        tokens = DEFAULT_TOKENS if args.tokens is None else args.tokens
        experts = DEFAULT_EXPERTS if args.experts is None else args.experts
        shapes = [(tokens, h, k, experts) for h, k in product(hidden, topk)]
    if single:
        targets = [args.max_vio]
    elif args.max_vios is not None:
        targets = list(map(float, args.max_vios.split(",")))
    else:
        targets = (0.0,) if args.shapes else DEFAULT_MAX_VIOS
    cases = []
    for ep, (s, h, k, e), target in product(eps, shapes, targets):
        if min(s, h, hp) < 1 or e < ep or not 1 <= k <= min(32, e):
            raise ValueError("require S, H, Hp > 0, E >= ep and 1 <= K <= min(32, E)")
        # Buffer and OKI require 128-byte projections. The base Buffer always
        # has a BF16 weight spec, even when only token kernels are selected.
        if (h * hp) % 64:
            raise ValueError("BF16 expert size H * Hp must be a multiple of 64")
        if "prefetch_mxfp8" in args.operators and (h * hp) % 128:
            raise ValueError("MXFP8 expert size H * Hp must be a multiple of 128")
        if "prefetch_mxfp4" in args.operators and (h % 2 or hp % 2 or (h * hp) % 256):
            raise ValueError("packed MXFP4 requires even H and Hp with H * Hp a multiple of 256")
        if target is not None and not 0 <= target <= e / k - 1:
            raise ValueError(f"Max VIO must be in [0, {e/k - 1:g}] for E={e}, K={k}")
        prefix = f"ep{ep}_" if len(eps) > 1 else ""
        dims = f"s{s}_h{h}_k{k}_e{e}" if args.shapes else f"h{h}_k{k}"
        suffix = f"vio{target:g}" if target is not None else f"bias{args.bias:g}"
        case = Case(f"{prefix}{dims}_{suffix}", ep, s, h, k, e, hp, args.bias, target)
        if case.bias == 0 and not supports_round_robin(case):
            raise ValueError("round-robin --bias 0 needs complete expert shards and distinct routes; use --max-vio 0")
        if not list(measurements(args, case)):
            raise ValueError("no selected operators run at K=1")
        cases.append(case)
    if len(set(c.name for c in cases)) != len(cases):
        raise ValueError("duplicate case names")
    return cases


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", nargs="?", default="rank", choices=("rank", "launch"))
    ap.add_argument("--operators", type=operators, default=DEFAULT,
                    help="Comma-separated operators or aliases: " +
                    ", ".join((*ALIASES, *DEFAULT, "prefetch_mxfp4")))
    ap.add_argument("--scope", choices=("core", "api", "both"), default="core",
                    help="Planning and dedup are core only. Dedup is skipped for K=1.")
    ap.add_argument("--output", type=Path, help="Directory for summary.csv, summary.json and optional PM traces")
    ap.add_argument("--out", type=Path, help="Additional summary CSV path")
    ap.add_argument("--save-per-rank", action="store_true")
    ap.add_argument("--ep", help="EP size or comma-separated prefix subgroups (default: world size)")
    ap.add_argument("--tokens", type=int, help=f"Tokens per rank (default: {DEFAULT_TOKENS})")
    ap.add_argument("--hidden", type=int,
                    help=f"Hidden width (sweep: {HIDDEN_SIZES}, single point: {HIDDEN_SIZES[0]})")
    ap.add_argument("--topk", type=int,
                    help=f"Routes per token (sweep: {TOPKS}, single point: {TOPKS[-1]})")
    ap.add_argument("--experts", type=int, help=f"Number of experts (default: {DEFAULT_EXPERTS})")
    ap.add_argument("--hp", type=int, help=f"Expert FFN intermediate size (default: {DEFAULT_INTERMEDIATE})")
    ap.add_argument("--shapes", nargs="+", metavar="S,H,K,E")
    routes = ap.add_mutually_exclusive_group()
    routes.add_argument("--bias", "--unbalance-ratio", type=float, help="Lognormal sigma, zero for round-robin")
    routes.add_argument("--max-vio", type=float, help="Target global max/mean expert load minus one")
    routes.add_argument("--max-vios",
                        help="Comma-separated sweep targets (default: " + ",".join(map(str, DEFAULT_MAX_VIOS)) + ")")
    ap.add_argument("--sweep", action="store_true", help="Run the Max VIO matrix (default without a single point)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--num-sms", "--sms", type=int, default=8)
    ap.add_argument("--padding", type=int, default=128)
    ap.add_argument("--copy", action="store_true", help="Include API boundary copies")
    ap.add_argument("--grad-projs", "--projs", type=int, choices=(1, 3), default=3)
    ap.add_argument("--nremote", type=int, help="Replicate every expert of one owner to N peers instead of using planner slots")
    ap.add_argument("--owner-rank", type=int, default=0)
    ap.add_argument("--samples", type=int, default=25)
    ap.add_argument("--inner", "--iters", type=int, default=8)
    ap.add_argument("--warmup-replays", "--warmup", type=int, default=16)
    ap.add_argument("--no-cudagraph", "--no-graph", action="store_true", help="Time eager calls with stream events")
    ap.add_argument("--pm", action="store_true", help="Collect ICN and HBM hardware counters after timing")
    ap.add_argument("--pm-ops", type=operators, help="Subset of --operators to profile (implies --pm)")
    ap.add_argument("--pm-cases", help="Comma-separated case names to profile (implies --pm)")
    ap.add_argument("--pm-interval-ns", type=int, default=25_000,
                    help="Requested period in ns (default: %(default)s), subject to the measured device minimum")
    ap.add_argument("--metrics", help="Comma-separated PM byte counters: " + ", ".join(METRICS))
    ap.add_argument("--nnodes", type=int, default=int(os.getenv("NNODES", 1)))
    ap.add_argument("--node-rank", type=int, default=int(os.getenv("NODE_RANK", 0)))
    ap.add_argument("--local-size", type=int, default=int(os.getenv("LOCAL_SIZE", 8)))
    ap.add_argument("--master-addr", default=os.getenv("MASTER_ADDR", "127.0.0.1"))
    ap.add_argument("--master-port", type=int, default=int(os.getenv("MASTER_PORT", 29500)))
    ap.add_argument("--dry-run", action="store_true", help="Print cases and launch command without loading torch")
    args = ap.parse_args(argv)
    if args.mode == "launch" and argv[0] != "launch":
        ap.error("put the launch subcommand before any options")
    if min(args.samples, args.inner, args.num_sms, args.padding, args.pm_interval_ns,
           args.local_size, args.nnodes) < 1 or args.warmup_replays < 0:
        ap.error("sizes and sample counts must be positive and warmup must be nonnegative")
    if not 0 <= args.node_rank < args.nnodes:
        ap.error("node rank outside --nnodes")
    if args.sweep and (args.max_vio is not None or args.bias is not None):
        ap.error("choose --sweep or a single --max-vio/--bias")
    if args.bias is not None and (not math.isfinite(args.bias) or args.bias < 0):
        ap.error("--bias must be finite and nonnegative")
    if args.grad_projs == 1 and "grad_reduce" in args.operators and args.scope != "core":
        ap.error("Buffer.reduce_grad requires --grad-projs 3")
    if args.pm_ops is not None and not set(args.pm_ops) <= set(args.operators):
        ap.error("--pm-ops must be a subset of --operators")
    args.pm = args.pm or args.pm_ops is not None or args.pm_cases is not None or args.metrics is not None
    args.metrics = DEFAULT_METRICS if args.metrics is None else tuple(k.strip() for k in args.metrics.split(","))
    if len(set(args.metrics)) != len(args.metrics) or not set(args.metrics) <= METRICS.keys():
        ap.error("choose distinct --metrics from " + ", ".join(METRICS))
    if (args.pm or args.save_per_rank) and not args.output:
        ap.error("--pm and --save-per-rank require --output DIR")
    world = args.nnodes * args.local_size
    if args.mode == "rank":
        world = int(os.environ.get("WORLD_SIZE", world))
    try:
        cases = make_cases(args, world)
    except ValueError as exc:
        ap.error(str(exc))
    args.pm_ops = args.pm_ops or args.operators
    names = {c.name for c in cases}
    args.pm_cases = {c.strip() for c in args.pm_cases.split(",")} if args.pm_cases is not None else names
    if not args.pm_cases <= names:
        ap.error(f"unknown PM cases {sorted(args.pm_cases - names)}; use --dry-run to list cases")
    if args.pm and not any(op in args.pm_ops for c in cases if c.name in args.pm_cases
                           for op, _ in measurements(args, c)):
        ap.error("no selected PM operators run in these cases")
    return args, cases


def summarize(samples):
    """Report latency percentiles and the IQR/P50 stability flag."""
    if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError(f"invalid event durations in microseconds: {samples}")
    ordered = sorted(samples)
    median = statistics.median(ordered)

    def percentile(q):
        # Interpolate between adjacent order statistics, including two-sample smoke runs.
        index = q * (len(ordered) - 1)
        lo, hi = math.floor(index), math.ceil(index)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)

    p10, p25, p75, p90 = (percentile(q) for q in (0.10, 0.25, 0.75, 0.90))
    iqr = 100 * (p75 - p25) / median
    return dict(p50_us=median, p10_us=p10, p90_us=p90, mean_us=statistics.mean(ordered),
                p25_us=p25, p75_us=p75, iqr_pct=iqr, unstable=iqr > 5)


def measure(op, ctx, group, args):
    import torch
    import torch.distributed as dist

    from moonep.sync import launch_inter_rank_sync

    events = [(torch.cuda.Event(enable_timing=True, external=True),
               torch.cuda.Event(enable_timing=True, external=True)) for _ in range(args.inner)]

    def invoke(pair=None):
        if op.prepare:
            op.prepare()
        launch_inter_rank_sync(ctx)
        if pair:
            pair[0].record()
        result = op.run()
        if pair:
            pair[1].record()
        return result

    def batch():
        for pair in events:
            result = invoke(pair)
        return result

    # Trigger JIT and materialize lazy resources outside capture and measurement.
    invoke()
    invoke()
    torch.cuda.synchronize()
    dist.barrier(group=group)
    graph = None
    if not args.no_cudagraph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = batch()
    replay = graph.replay if graph else batch
    rows = []
    try:
        for _ in range(args.warmup_replays):
            replay()
        torch.cuda.synchronize()
        dist.barrier(group=group)
        enabled = gc.isenabled()
        gc.disable()
        try:
            for _ in range(args.samples):
                updated = replay()
                if not graph:
                    result = updated
                torch.cuda.synchronize()
                durations = [begin.elapsed_time(end) * 1e3 for begin, end in events]
                # Preserve invalid per-rank readings through MAX and the inner mean.
                rows.append([v if math.isfinite(v) and v > 0 else math.inf for v in durations])
        finally:
            if enabled:
                gc.enable()

        # Wait for every peer reader before validation touches the communication shard.
        times = torch.tensor(rows, device="cuda", dtype=torch.float64)
        dist.all_reduce(times, op=dist.ReduceOp.MAX, group=group)
        critical = times.mean(dim=1).tolist()
        if not all(map(math.isfinite, critical)):
            raise ValueError("invalid event duration on at least one rank")
        if op.verify:
            op.verify(replay, result)
        torch.cuda.synchronize()
        dist.barrier(group=group)
        return critical, rows
    finally:
        if graph:
            graph.reset()


def write_gzip(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as stream:
        json.dump(data, stream, allow_nan=False)
    tmp.replace(path)


def write_summary(args, rows, *, world, seconds):
    paths = [args.out] if args.out else []
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        report = dict(world=world, sweep_seconds=seconds, samples=args.samples, inner=args.inner,
                      warmup_replays=args.warmup_replays, cudagraph=not args.no_cudagraph, rows=rows)
        (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        paths.append(args.output / "summary.csv")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def run_case(case, args, group, cpu_group, *, profile, rows, raw):
    import torch.distributed as dist

    from benchmarks.utils.workloads import workload

    rank = dist.get_rank(group)
    with workload(case, args, group) as work:
        for name, scope in measurements(args, case):
            if profile:
                if name not in args.pm_ops:
                    continue
                record = capture(work.operator(name, scope), work.ctx, cpu_group, args.pm_interval_ns, args.metrics)
                config = dict(asdict(case), seed=args.seed, num_sms=args.num_sms, padding=args.padding,
                              copy=args.copy, grad_projs=args.grad_projs, nremote=args.nremote, owner_rank=args.owner_rank)
                record.update(case=case.name, operator=name, scope=scope, config=config)
                path = args.output / "cases" / case.name / f"{name}_{scope}" / "pm" / f"rank{rank}.json.gz"
                with collective_step(cpu_group, "Failed to write PM samples"):
                    write_gzip(path, record)
                if rank == 0:
                    print(f"PM  {path.parent}   passes={record['passes']} metrics={','.join(args.metrics)} "
                          f"requested {args.pm_interval_ns / 1000:g} us, "
                          f"target {record['target_interval_ns'] / 1000:g} us, "
                          f"rank 0 median {record['observed_interval_ns'] / 1000:g} us "
                          f"({len(record['samples'])} intervals)", flush=True)
                continue

            op = work.operator(name, scope)
            critical, local = measure(op, work.ctx, group, args)
            logical_bytes = op.logical_bytes
            extra_metrics = op.extra_metrics
            del op
            if args.save_per_rank:
                raw.append(dict(case=case.name, operator=name, scope=scope, critical_us=critical,
                                local_invocations_us=local))
            if rank == 0:
                stats = summarize(critical)
                gbps = logical_bytes / (1000 * stats["p50_us"])
                vio = work.stats["load_max_mean"] - 1
                traffic = work.stats.copy()
                if extra_metrics:
                    traffic.update(extra_metrics)
                rows.append(dict(case=case.name, ep=case.ep, S=case.S, H=case.H, K=case.K, E=case.E, Hp=case.Hp,
                                 target_max_vio=case.target, realized_max_vio=vio, bias=case.bias, seed=args.seed,
                                 operator=name, scope=scope, num_sms=args.num_sms, padding=args.padding, copy=args.copy,
                                 grad_projs=args.grad_projs, nremote=args.nremote, owner_rank=args.owner_rank,
                                 logical_bytes=logical_bytes, gbps=gbps, **stats, **traffic))
                gbps_text = f"{gbps:9.2e}" if 0 < gbps < 0.005 else f"{gbps:9.2f}"
                print(f"{case.name:<25} {name:<22} {scope:<5} {vio:6.2f} {stats['p50_us']:9.2f} "
                      f"{stats['p10_us']:9.2f} {stats['p90_us']:9.2f} {stats['iqr_pct']:6.1f} {gbps_text}"
                      f"{'   UNSTABLE' if stats['unstable'] else ''}", flush=True)


def run_rank(args, cases):
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    timeout = timedelta(minutes=30)
    # Keep non-participants on the CPU. Eager PCCL communicator splitting
    # can block ranks outside a smaller EP group on PPU SDK 2.2.
    dist.init_process_group("gloo", timeout=timeout)
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        with collective_step(dist.group.WORLD, "Cannot prepare output directory"):
            if args.output:
                args.output.mkdir(parents=True, exist_ok=True)
                if any((args.output / name).exists() for name in ("cases", "ranks")):
                    raise FileExistsError(f"Existing traces in {args.output}. Choose a fresh --output directory.")
        groups = {}
        for ep in dict.fromkeys(c.ep for c in cases):
            ranks = list(range(ep))
            gpu = dist.new_group(ranks, backend="nccl", timeout=timeout)
            cpu = dist.group.WORLD
            if args.pm and ep != world:
                cpu = dist.new_group(ranks, backend="gloo", timeout=timeout)
            groups[ep] = gpu, cpu

        if rank == 0:
            print(f"{'Case':<25} {'Operator':<22} Scope    VIO    P50 µs    P10 µs    P90 µs   IQR%      GB/s")
        rows, raw, biases = [], [], {}
        started = time.monotonic()
        for profile in ([False, True] if args.pm else [False]):
            for case in cases:
                if profile and case.name not in args.pm_cases:
                    continue
                # Idle ranks must receive subgroup failures too, before
                # teardown or moving to a larger EP group.
                rendezvous = (collective_step(dist.group.WORLD, f"Failed case {case.name}")
                              if case.ep != world else nullcontext())
                with rendezvous:
                    if rank >= case.ep:
                        continue
                    gpu, cpu = groups[case.ep]
                    if case.target is not None:
                        key = (case.ep, case.S, case.K, case.E, case.target)
                        if key not in biases:
                            biases[key] = calibrate(case, gpu, args.seed)
                        case = replace(case, bias=biases[key])
                    run_case(case, args, gpu, cpu, profile=profile, rows=rows, raw=raw)
                    gc.collect()
                    torch.cuda.empty_cache()
            if not profile:
                with collective_step(dist.group.WORLD, "Failed to write benchmark results"):
                    if rank == 0:
                        write_summary(args, rows, world=world, seconds=time.monotonic() - started)
                    if raw:
                        write_gzip(args.output / "ranks" / f"rank{rank:03d}.json.gz",
                                   dict(rank=rank, world=world, records=raw))
    finally:
        dist.destroy_process_group()


def launch(args, worker_args):
    """Keep the launcher free of device contexts. Abort sibling ranks on failure."""
    command = [sys.executable, "-u", "-m", "benchmarks.bench_comm", "rank", *worker_args]
    processes = []

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        for local in range(args.local_size):
            env = dict(MASTER_ADDR=args.master_addr, MASTER_PORT=str(args.master_port),
                       WORLD_SIZE=str(args.nnodes * args.local_size), LOCAL_WORLD_SIZE=str(args.local_size),
                       RANK=str(args.node_rank * args.local_size + local), LOCAL_RANK=str(local))
            if args.dry_run:
                print(shlex.join([*(f"{k}={v}" for k, v in env.items()), *command]))
            else:
                processes.append(subprocess.Popen(command, env={**os.environ, **env}))
        while processes:
            for process in processes:
                if process.poll() not in (None, 0):
                    raise subprocess.CalledProcessError(process.returncode, command)
            if all(process.returncode is not None for process in processes):
                break
            time.sleep(0.1)
    finally:
        signal.signal(signal.SIGTERM, previous)
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args, cases = parse_args(argv)
    if args.dry_run:
        print(json.dumps([dict(**asdict(c), measurements=list(measurements(args, c))) for c in cases], indent=2))
    if args.mode == "launch":
        launch(args, argv[1:])
    elif not args.dry_run:
        run_rank(args, cases)


if __name__ == "__main__":
    main()
