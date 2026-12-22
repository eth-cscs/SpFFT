#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause

"""Compare whole transforms of two builds of bench_spfft_v2 with their default GPU policies.

Use it after a change to a tuning profile to check the effect end to end:

  benchmark/tune_ab.py build_base/bin/bench_spfft_v2 build/bin/bench_spfft_v2 \\
      --gpus 0,1,2,3 --lengths 16-128 --radius 0.914

Two processes that run the same code can differ by several percent, because each has its own
memory placement. Every GPU therefore runs two processes of each build, started in the order base,
new, new, base, and the rounds alternate between the four. The time ratio of a transform is the
mean of the two pairs. Two controls show the noise of the measurement:

  - transforms with equal plans in both builds, whose ratio should be 1,
  - the ratio between the two processes of the same build.

The report lists transforms with changed plans that are slower by more than --threshold in both
pairs, with the stages that changed, transforms that lose accuracy, and passes that lost their
precompiled kernel.
"""

import argparse
import collections
import itertools
import json
import math
import queue
import statistics
import sys
import threading
import time

import tune_sweep
from tune_sweep import AXES, JobError

DIRECTIONS = {"fwd": 1, "bwd": 0}


def mean(ratios):
    return math.exp(sum(map(math.log, ratios)) / len(ratios))


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def grid_of(shape, n, wide):
    return [n if shape in ("cube", axis) else wide for axis in AXES]


def plan(stage):
    text = f"{stage['threads']}x{stage['batch']} {stage['order']}"
    if stage["length"] != stage["fft"]:
        text += f" length {stage['length']}/{stage['split']}"
    return text if stage["multi"] is False else text + f" stage {stage['stage']}"


def compare(servers, case, args):
    """Time one problem in the processes base, new, new, base. Returns a record per direction."""
    n, shape, kind, precision = case
    grid = ",".join(map(str, grid_of(shape, n, args.wide)))
    job = argparse.Namespace(direction="both", warmup=args.warmup, iters=args.iters, bench_args=[
        "-d", grid, "-r", str(args.radius), "-t", kind, "-P", precision])
    for server in servers:
        server.start_job(job)
    runs = [[] for _ in servers]
    for i in range(args.rounds):
        order = range(len(servers)) if i % 2 == 0 else reversed(range(len(servers)))
        for k in order:
            record = servers[k].run([""], 1)[0]
            if not record["ok"]:
                raise JobError(f"{' '.join(job.bench_args)}: {record.get('error')}")
            runs[k].append(record)
    base, new = runs[0][0], runs[1][0]
    errors = [max(r["roundtrip_err"] for k in pair for r in runs[k]) for pair in ((0, 3), (1, 2))]
    results = []
    for direction, forward in DIRECTIONS.items():
        times = [statistics.median(t for r in run for t in r[f"{direction}_median_ms"])
                 for run in runs]
        plans = []
        for record in (base, new):
            stages = [s for s in record["stages"] if s["forward"] == forward]
            passes = collections.Counter(s["axis"] for s in stages)
            plans.append([(AXES[s["axis"]], plan(dict(s, multi=passes[s["axis"]] > 1)), s["aot"])
                          for s in stages])
        results.append({
            "n": n, "shape": shape, "type": kind, "precision": precision, "direction": direction,
            "times_ms": times, "pairs": [times[1] / times[0], times[2] / times[3]],
            "same_build": [times[3] / times[0], times[2] / times[1]],
            "ratio": mean([times[1] / times[0], times[2] / times[3]]),
            "roundtrip_err": errors, "plans": plans,
            "inaccurate": errors[1] > tune_sweep.accuracy_limit(base, errors[0])})
    return results


def changes(result):
    """Text for every pass that differs between the plans."""
    out = []
    for axis in AXES:
        old, new = ([(p, aot) for a, p, aot in plan if a == axis] for plan in result["plans"])
        if old != new:
            show = lambda ps: " + ".join(p + (" (AOT)" if aot else "") for p, aot in ps)
            out.append(f"{axis}: {show(old)} -> {show(new)}")
    return out


def describe(r):
    shape = "" if r["shape"] == "cube" else f" along {r['shape']}"
    return f"n={r['n']}{shape} {r['type']} {r['precision']} {r['direction']}"


def report(results, args):
    def line(name, ratios):
        if ratios:
            print(f"  {name:24} {mean(ratios):.4f}   {quantile(ratios, .05):.3f} "
                  f"{quantile(ratios, .5):.3f} {quantile(ratios, .95):.3f}   {len(ratios)}")

    equal = [r for r in results if not changes(r)]
    changed = [r for r in results if changes(r)]
    print("Time ratios new/base        mean     5%    50%   95%     transforms")
    line("all", [r["ratio"] for r in results])
    line("changed plans", [r["ratio"] for r in changed])
    line("equal plans (control)", [r["ratio"] for r in equal])
    line("same build (control)", [x for r in results for x in r["same_build"]])
    for field in ("type", "precision", "shape"):
        values = dict.fromkeys(r[field] for r in results)
        for value in values if len(values) > 1 else ():
            line(f"all {value}", [r["ratio"] for r in results if r[field] == value])

    slower = sorted((r for r in changed if min(r["pairs"]) > 1 + args.threshold),
                    key=lambda r: -r["ratio"])
    print(f"\n{len(slower)} transforms with changed plans are more than {args.threshold:.0%} slower "
          "in both pairs")
    for r in slower:
        print(f"  {r['ratio']:.3f} ({', '.join(f'{p:.3f}' for p in r['pairs'])}) {describe(r)}; "
              + "; ".join(changes(r)))
    inaccurate = [r for r in results if r["inaccurate"]]
    print(f"{len(inaccurate)} transforms lose accuracy")
    for r in inaccurate:
        print(f"  {describe(r)}: roundtrip error {r['roundtrip_err'][0]:.2g} -> "
              f"{r['roundtrip_err'][1]:.2g}")
    lost = [r for r in results
            if any(sum(aot for a, _, aot in r["plans"][0] if a == axis) >
                   sum(aot for a, _, aot in r["plans"][1] if a == axis) for axis in AXES)]
    print(f"{len(lost)} transforms lose a precompiled kernel")
    for r in lost:
        print(f"  {describe(r)}; " + "; ".join(changes(r)))
    lengths = collections.defaultdict(list)
    for r in results:
        lengths[r["n"]].append(r["ratio"])
    best = sorted((mean(v), n) for n, v in lengths.items())[:10]
    print("Fastest lengths: " + ", ".join(f"{n} ({r - 1:+.0%})" for r, n in best))
    return bool(inaccurate)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", help="bench_spfft_v2 of the reference build")
    parser.add_argument("new", help="bench_spfft_v2 of the changed build")
    parser.add_argument("--lengths", type=tune_sweep.parse_lengths, required=True, metavar="LIST",
                        help="grid lengths, e.g. 16-128,135")
    parser.add_argument("--shapes", default="cube", metavar="LIST",
                        help="cube for n^3 grids, or x, y, z for grids with length n along that "
                             "axis and --wide along the others (default: %(default)s)")
    parser.add_argument("--wide", type=int, default=160, metavar="N",
                        help="other sides of the shapes x, y and z (default: %(default)s)")
    parser.add_argument("--radius", type=float, default=0.5,
                        help="sphere radius, as for bench_spfft_v2 -r (default: %(default)s)")
    parser.add_argument("--types", default="c2c,r2c", metavar="LIST")
    parser.add_argument("--precisions", default="double,float", metavar="LIST")
    parser.add_argument("--gpus", default=tune_sweep.default_device(),
                        help="comma-separated GPU ids (default: the first visible GPU)")
    parser.add_argument("--rounds", type=int, default=4, help="rounds of each process")
    parser.add_argument("-w", "--warmup", type=int, default=10)
    parser.add_argument("-n", "--iters", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.03,
                        help="slowdown to report (default: %(default)s)")
    parser.add_argument("--output", help="write all results as JSON to this file")
    args = parser.parse_args()
    shapes = args.shapes.split(",")
    if bad := [s for s in shapes if s not in ("cube", *AXES)]:
        parser.error(f"unknown shape {bad[0]!r}")
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    threads = tune_sweep.default_compile_threads(len(gpus))
    todo = queue.Queue()
    # Long transforms first, so that the GPUs finish together.
    for case in itertools.product(sorted(args.lengths, reverse=True), shapes,
                                  args.types.split(","), args.precisions.split(",")):
        todo.put(case)
    total, start = todo.qsize(), time.perf_counter()
    results, errors, lock = [], [], threading.Lock()

    def work(device):
        servers = []
        try:
            while True:
                try:
                    case = todo.get_nowait()
                except queue.Empty:
                    return
                if not servers or not all(s.alive() for s in servers):
                    for s in servers:
                        s.close()
                    servers = [tune_sweep.BenchServer(
                        argparse.Namespace(binary=b, compile_threads=threads), device)
                        for b in (args.base, args.new, args.new, args.base)]
                try:
                    found = compare(servers, case, args)
                    with lock:
                        results.extend(found)
                except JobError as e:
                    with lock:
                        errors.append(str(e))
                    # Restart all processes: some may still have unread results.
                    for s in servers:
                        s.close()
                    servers = []
        finally:
            for s in servers:
                s.close()

    tune_sweep.run_workers(work, gpus)
    print(f"{total} problems in {time.perf_counter() - start:.0f} s, {len(errors)} failed")
    for e in errors:
        print(f"Error: {e}", file=sys.stderr)
    results.sort(key=lambda r: (r["n"], r["shape"], r["type"], r["precision"], r["direction"]))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=1)
    inaccurate = report(results, args) if results else False
    sys.exit(1 if errors or inaccurate else 0)


if __name__ == "__main__":
    main()
