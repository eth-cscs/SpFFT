#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause

"""Search GPU FFT tuning overrides for one pass of bench_spfft_v2 and print a profile entry.

The script times the benchmark with SPFFT_BENCH_TUNE overrides for one axis and direction
(see docs/concepts/gpu-tuning.md). It reads the baseline configuration from the benchmark
trace and sweeps in up to three phases, each starting from the winner of the previous one:

  1. algorithm:  Rader and Bluestein lengths and splits, for passes that are not direct FFTs
  2. order:      permutations and regroupings of the radix order
  3. geometry:   threads per line and lines per block

One benchmark process per GPU (--tune-serve) runs all passes, so that the GPU is initialized once.
Every phase runs all its candidates once per round in shuffled order and times only the tuned pass
(--time transform times the whole transform). Candidates are ranked by the median over rounds of
the benchmark's median time. A final confirmation compares the whole transform of the best
configuration with the baseline. If it is faster by more than --min-gain, the script prints
table entries for the architecture profile under src/spfft/gpu/tuning/profiles/.

Example, forward x pass of a 270 x 64 x 64 FP64 grid:

  benchmark/tune_sweep.py build/bin/bench_spfft_v2 --axis x --direction forward \\
      -- -d 270,64,64 -P double

Several passes, tuned in parallel on four GPUs, one pass per GPU at a time:

  benchmark/tune_sweep.py build/bin/bench_spfft_v2 --gpus 0,1,2,3 \\
      --job '-d 270,64,64' --job '-d 360,64,64' --job '--axis z -d 64,64,250'

All passes of a range of lengths, whose --output tune_select.py turns into profile entries:

  benchmark/tune_sweep.py build/bin/bench_spfft_v2 --gpus 0,1,2,3 --lengths 16-128 \\
      --output sweep.json

Each benchmark process sees only its GPU, which also shortens GPU initialization. It compiles the
kernels of a phase in parallel before timing (--compile-threads) and drops slow candidates after
the first rounds (--drop).
"""

import argparse
import concurrent.futures
import itertools
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
import threading
import time

AXES = "xyz"
MAX_RADIX = 31
MAX_SPLIT = 16  # max_outer_butterfly
MAX_TILE = 2048  # max_convolution_tile


# --- Benchmark runs ---------------------------------------------------------------------------


class JobError(Exception):
    pass


class Run:
    def __init__(self, record, args, timing):
        self.ok = record["ok"]
        self.error = record.get("error")
        self.summary = record
        key = "fwd" if args.direction == "forward" else "bwd"
        key += "_pass_median_ms" if timing == "pass" else "_median_ms"
        if self.ok and key not in record:
            raise JobError(f"The benchmark reported no {key}. Rebuild bench_spfft_v2.")
        self.times = record.get(key, [])
        self.dropped = bool(record.get("dropped", False))
        forward = args.direction == "forward"
        self.stages = [r for r in record.get("stages", [])
                       if r["axis"] == AXES.index(args.axis) and bool(r["forward"]) == forward]


def spec(args, tune):
    """The SPFFT_BENCH_TUNE string of a candidate; empty for the default policies."""
    return f"axis={args.axis},{args.direction},{tune}" if tune else ""


class BenchServer:
    """One benchmark process (--tune-serve) for all jobs on a GPU, so that they share the GPU
    context and the runtime-compiled kernels, and the input data of jobs on the same grid."""

    def __init__(self, args, device):
        cmd = [args.binary, "--gpu", "--tune-serve", "--compile-threads", str(args.compile_threads)]
        # Show the process only its GPU: initializing every visible GPU costs time, and the
        # candidates of a job must all run on the same device.
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, HIP_VISIBLE_DEVICES=device)
        self.stderr = tempfile.TemporaryFile("w+")
        self.job_stderr = 0  # where the messages of the current job start
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.stderr, text=True, env=env)

    def send(self, text):
        try:
            self.proc.stdin.write(text)
            self.proc.stdin.flush()
        except BrokenPipeError:
            raise JobError(f"Benchmark failed: {self.error()}") from None

    def start_job(self, args):
        """Select the problem and options of the following batches. Invalid options end the
        process, which the first batch reports."""
        words = ["-D", args.direction, "-w", str(args.warmup), "-n", str(args.iters)]
        words += args.bench_args
        if any(not w or any(c.isspace() for c in w) for w in words):
            raise JobError("Benchmark options must not be empty or contain spaces")
        # The process shares the file offset, so do not seek while it runs.
        self.job_stderr = os.fstat(self.stderr.fileno()).st_size
        self.send(" ".join(["@job"] + words) + "\n")

    def run(self, specs, rounds, axis="all", drop="none"):
        """Time specs: the pass of one axis, or whole transforms if axis is "all". drop: see
        --drop. The first spec is never dropped."""
        self.send(f"@batch {rounds} {len(specs)} {axis} {drop}\n" +
                  "".join(s + "\n" for s in specs))
        records = []
        while (line := self.proc.stdout.readline()) != "@end\n":
            if not line:
                raise JobError(f"Benchmark failed: {self.error()}")
            records.append(json.loads(line))
        return records

    def error(self):
        self.proc.wait()
        self.stderr.seek(self.job_stderr)
        return self.stderr.read().strip() or f"exit code {self.proc.returncode}"

    def alive(self):
        return self.proc.poll() is None

    def close(self):
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass  # unsent input of a process that failed
        self.proc.wait()
        self.proc.stdout.close()
        self.stderr.close()


def run_list(args, tunes, rounds, timing, drop="none"):
    """Time all candidates in the job's benchmark process, interleaved over rounds.
    timing: "pass" for the tuned pass alone, "transform" for the whole transform."""
    records = args.server.run([spec(args, t) for t in tunes], rounds,
                              args.axis if timing == "pass" else "all", drop)
    if len(records) != len(tunes):
        raise JobError(f"Expected {len(tunes)} results, got {len(records)}")
    return [Run(r, args, timing) for r in records]


def run_bench(args, tune):
    """Run one candidate for one round, for its trace."""
    return run_list(args, [tune], 1, args.time)[0]


def accuracy_limit(summary, baseline_err):
    # Reject configurations that lose accuracy: within a factor of the baseline, and at least
    # a small multiple of the precision's rounding error.
    eps = 1e-15 if summary["precision"] == "double" else 1e-6
    return max(10 * baseline_err, 100 * eps)


def sweep(args, name, candidates, baseline_err, rounds, timing, drop="none"):
    """Time candidates (tuning strings) interleaved over rounds. Returns ranked results, with the
    candidates that were dropped early last."""
    candidates = list(dict.fromkeys(candidates))
    args.say(f"\n== {name}: {len(candidates)} candidates x {rounds} rounds, "
             f"{args.axis + ' pass' if timing == 'pass' else 'whole transform'}")
    start = time.perf_counter()
    runs = run_list(args, candidates, rounds, timing, drop)
    failed = {}
    results = []
    for c, run in zip(candidates, runs):
        if not run.ok:
            failed[c] = run.error
        elif run.summary["roundtrip_err"] > accuracy_limit(run.summary, baseline_err):
            failed[c] = f"roundtrip error {run.summary['roundtrip_err']:.3g}"
        else:
            t = run.times
            results.append({"tune": c, "median_ms": statistics.median(t), "min_ms": min(t),
                            "max_ms": max(t), "rounds_ms": t, "dropped": run.dropped,
                            "stages": run.stages})
    dropped = sum(x["dropped"] for x in results)
    args.say(f"   {time.perf_counter() - start:.1f} s" +
             (f", {dropped} dropped early" if dropped else ""))
    results.sort(key=lambda x: (x["dropped"], x["median_ms"]))
    base = next((x["median_ms"] for x in results if x["tune"] == candidates[0]), None)
    for x in results[: args.show]:
        rel = f"{x['median_ms'] / base - 1:+7.1%}" if base else ""
        args.say(f"   {x['median_ms']:.5f} ms {rel}  [{x['min_ms']:.5f}, {x['max_ms']:.5f}]"
                 f"  {x['tune'] or '(start)'}"
                 + (f"  (dropped after round {len(x['rounds_ms'])})" if x["dropped"] else ""))
    if failed:
        args.say(f"   {len(failed)} rejected, e.g. {next(iter(failed))!r}: "
                 f"{next(iter(failed.values()))}")
    return results, failed


# --- Candidates -------------------------------------------------------------------------------


def factor(n):
    result, p = [], 2
    while p * p <= n:
        while n % p == 0:
            result.append(p)
            n //= p
        p += 1
    if n > 1:
        result.append(n)
    return result


def direct(n):
    return n >= 1 and all(p <= MAX_RADIX for p in factor(n))


def smooth7(n):
    return all(p <= 7 for p in factor(n))


def algorithm_candidates(fft, rader):
    """Rader and Bluestein overrides for a transform of length fft (after real packing).
    rader: the baseline already uses Rader."""
    out = []
    primes = [p for p in factor(fft) if p > MAX_RADIX]
    if not rader and len(primes) == 1 and direct(primes[0] - 1) and fft <= MAX_TILE:
        out.append("rader")
    minimum = 2 * fft - 1
    # Bluestein: the shortest few 7-smooth lengths, and lengths of three equal radices, which
    # keep every lane busy, up to 30% longer.
    lengths = [m for m in range(minimum, int(minimum * 1.3) + 1) if smooth7(m)][:4]
    lengths += [r**3 for r in range(6, 13) if minimum <= r**3 <= minimum * 1.3]
    out += [f"bluestein={m}" for m in sorted(set(lengths))]
    # Split Bluestein: D interleaved subtransforms of the shortest direct length M/D.
    for d in range(2, MAX_SPLIT + 1):
        if fft % d:
            continue
        sub = next(m for m in itertools.count(2 * (fft // d) - 1) if smooth7(m))
        if d * sub <= MAX_TILE:
            out.append(f"bluestein={d * sub},split={d}")
    return out


def order_candidates(order, limit):
    """Permutations and regroupings of a radix order, fewest stages first."""
    base = tuple(order)
    groups = {base}
    # Merge two radices into one butterfly or split one into two.
    for i, j in itertools.combinations(range(len(base)), 2):
        if base[i] * base[j] <= 16:
            rest = [r for k, r in enumerate(base) if k not in (i, j)]
            groups.add(tuple(sorted(rest + [base[i] * base[j]], reverse=True)))
    for i, r in enumerate(base):
        for a in range(2, r):
            if r % a == 0 and a <= r // a:
                rest = [x for k, x in enumerate(base) if k != i]
                groups.add(tuple(sorted(rest + [a, r // a], reverse=True)))
    # Every permutation of the baseline radices, then a few orders of each regrouping with the
    # largest radix first, which needs no stage twiddles for the widest butterfly.
    out = sorted(set(itertools.permutations(base)))
    for g in sorted(groups - {base}, key=lambda g: (len(g), g)):
        perms = sorted(set(itertools.permutations(g)), key=lambda p: (p[0] != max(p), p))
        out += perms[:4]
    out = [p for p in dict.fromkeys(out) if p != base]
    return ["order=" + "x".join(map(str, p)) for p in out[:limit]]


def geometry_candidates(stage, split, order, threads, batch):
    """Threads per line from the stage radices, combined with lines per block."""
    inner = stage // split
    counts = {threads} | {split * (inner // r) for r in order}
    counts = sorted(t for t in counts if 0 < t <= 1024 and t % split == 0)
    out = []
    for t in counts:
        for b in sorted({batch, 1, 2, 4, 8, 16, 32}):
            if 32 <= t * b <= 1024 and (t, b) != (threads, batch):
                out.append(f"threads={t},batch={b}")
    return out


# --- Main -------------------------------------------------------------------------------------


def describe(stage):
    return (f"fft={stage['fft']} length={stage['length']} split={stage['split']} "
            f"stage={stage['stage']} threads={stage['threads']} batch={stage['batch']} "
            f"order={stage['order']} stride={stage['stride']} aot={stage['aot']} "
            f"algorithm_rule={stage['algorithm_rule']} parameter_rule={stage['parameter_rule']}")


def join(*parts):
    return ",".join(p for p in parts if p)


ALGORITHM_KEYS = {"rader", "bluestein", "split", "full", "parts"}


def pinned(stage):
    """The overrides that repeat the profile's parameter entry of a stage, as (order, geometry).
    An override replaces such an entry as a whole, so a candidate that changes one field has to
    repeat the others. Both are empty if no entry applies."""
    if stage["parameter_rule"] not in ("architecture", "backend"):
        return "", ""
    return f"order={stage['order']}", f"threads={stage['threads']},batch={stage['batch']}"


def split_tune(tune):
    """Split a tuning string into its algorithm and parameter overrides."""
    items = [i for i in tune.split(",") if i]
    algorithm = [i for i in items if i.split("=")[0] in ALGORITHM_KEYS]
    return join(*algorithm), join(*(i for i in items if i not in algorithm))


def entries(args, base_stage, best_stage, algorithm, parameters):
    """Print table entries for the best configuration. Returns (table, text) pairs."""
    found = []
    s = best_stage
    lines = s["lines"]
    match = (f".n = {s['n']}, .axis = {s['axis']}, .bytes = {s['bytes']}, "
             f".forward = {s['forward']}, .real = {s['real']}")
    args.say("\nSuggested entries for the profile of "
          f"{s['target']} in src/spfft/gpu/tuning/profiles/")
    args.say(f"(measured with {lines} lines; add .min_lines/.max_lines if the gain depends on it):")
    unsupported = [i for i in algorithm.split(",") if i.split("=")[0] in {"full", "parts"}]
    if unsupported:
        args.say(f"  (translate {', '.join(unsupported)} by hand; see AlgorithmRule in "
                 "src/spfft/gpu/fft_planner.hpp)")
    if algorithm and not unsupported:
        fields = dict(item.partition("=")[::2] for item in algorithm.split(","))
        if "rader" in fields:
            rule = "{.method = Method::Rader}"
        else:
            rule = f"{{.method = Method::Bluestein, .padding = {fields['bluestein']}"
            rule += f", .split = {fields['split']}}}" if "split" in fields else "}"
        text = f"  {{{{{match}}},\n   {rule}}},"
        found.append(("algorithms", text))
        args.say(f"\n  // algorithms table\n{text}")
    if parameters:
        rule = []
        for item in parameters.split(","):
            key, _, value = item.partition("=")
            if key in ("threads", "batch"):
                rule.append(f".{key} = {value}")
            elif key in ("pad", "unpad", "pair", "unpair"):
                rule.append(f".{key.removeprefix('un')} = {'false' if key[:2] == 'un' else 'true'}")
            elif key in ("order", "outer"):
                rule.append(f".{key} = {{" + ", ".join(value.split("x")) + "}")
        # Designated initializers follow the member order of ParameterRule.
        members = [".threads", ".batch", ".pad", ".pair", ".order", ".outer"]
        rule.sort(key=lambda f: members.index(f.split(" =")[0]))
        stage = (f".length = {s['length']}, .split = {s['split']}, .stage = {s['stage']}, "
                 f".multi = 0")
        text = f"  {{{{{match}}},\n   {{{stage}}},\n   {{{', '.join(rule)}}}}},"
        found.append(("parameters", text))
        args.say(f"\n  // parameters table\n{text}")
    if s["aot"] == 0 and base_stage["aot"] == 1:
        args.say("\nNote: the baseline used a precompiled kernel. The benchmark compiled this "
                 "configuration at plan creation. A parameter entry without a line range joins "
                 "the precompiled catalog when the library is rebuilt; with a line range, it "
                 "keeps compiling at plan creation.")
    return found


def tune_job(args):
    """Sweep one pass with args.server. Writes its report with args.say and returns it as a
    dict."""
    args.server.start_job(args)
    phases = args.phases.split(",")
    base = run_bench(args, "")
    if not base.ok:
        raise JobError(f"Baseline run failed: {base.error}")
    if not base.stages:
        raise JobError("No trace records for the selected pass")
    base_stage = base.stages[0]
    baseline_err = base.summary["roundtrip_err"]
    args.say(f"Target {base_stage['target']} (profile {base_stage['profile'] or 'none'}), "
          f"{base.summary['grid']} {base.summary['type']} {base.summary['precision']}, "
          f"{args.direction} {args.axis}, {base_stage['lines']} lines")
    for s in base.stages:
        args.say(f"  baseline: {describe(s)}")
    multi = len(base.stages) > 1

    algorithm = ""
    stage = base_stage
    report = {"baseline": base_stage, "timing": args.time, "summary": {k: base.summary[k] for k in
                                                  ("grid", "type", "precision")}, "phases": {}}

    def phase(name, candidates, start=""):
        if args.dry_run:
            args.say(f"\n== {name}: {len(candidates)} candidates")
            for c in candidates:
                args.say(f"   {c}")
            return start
        results, failed = sweep(args, name, [start] + candidates, baseline_err, args.rounds,
                                args.time, args.drop)
        if not results:
            raise JobError(f"Every candidate of the {name} phase failed, including "
                           f"{start or 'the baseline'!r}")
        choice = results[0]["tune"]
        base = next((x["median_ms"] for x in results if x["tune"] == start), None)
        # Keep the start unless the winner is clearly faster, so that later phases and the
        # suggested entries do not accumulate changes within the noise.
        if choice != start and base and results[0]["median_ms"] > base * (1 - args.min_step):
            args.say(f"   within --min-step {args.min_step:.1%} of {start or 'the baseline'!r}: "
                     "keeping it")
            choice = start
        report["phases"][name] = {"start": start, "chosen": choice, "results": results,
                                  "rejected": failed}
        return choice

    def traced(name, tune):
        return next(x for x in report["phases"][name]["results"] if x["tune"] == tune)["stages"]

    # Only a convolution (Rader or Bluestein) has an algorithm to choose. An algorithm override
    # disables real packing, so the candidates for a packed real x pass would not apply.
    packed = stage["fft"] != stage["n"]
    if "algorithm" in phases and stage["length"] != stage["fft"] and packed:
        args.say("\nSkipping algorithm: an override would disable the packing of the real x pass.")
    elif "algorithm" in phases and stage["length"] != stage["fft"]:
        rader = stage["length"] < stage["fft"]
        algorithm = phase("algorithm", algorithm_candidates(stage["fft"], rader))
        if algorithm and not args.dry_run:
            stages = traced("algorithm", algorithm)
            stage = stages[0]
            multi = len(stages) > 1
            args.say(f"  selected: {describe(stage)}")
    params = ""
    if multi and ("order" in phases or "geometry" in phases):
        args.say("\nSkipping order and geometry: a parameter override applies to every stage of "
              "a multi-block pass.")
    else:
        order = [int(r) for r in stage["order"].split("x")]
        order_item, geometry_items = pinned(stage)
        if "order" in phases:
            choice = phase("order", [join(algorithm, c, geometry_items) for c in
                                     order_candidates(order, args.max_orders)], algorithm)
            params = split_tune(choice)[1]
            if params:
                order_item = params.split(",")[0]
                order = [int(r) for r in order_item.split("=")[1].split("x")]
        if "geometry" in phases:
            start = join(algorithm, params)
            candidates = geometry_candidates(stage["stage"], stage["split"], order,
                                             stage["threads"], stage["batch"])
            choice = phase("geometry", [join(algorithm, order_item, c) for c in candidates], start)
            params = split_tune(choice)[1]
    best = join(algorithm, params)
    if args.candidates:
        best = phase("extra candidates", args.candidates, best)
    if args.dry_run:
        return report

    # Confirm against the baseline with fresh, longer interleaved runs. Always time the whole
    # transform: its gain decides whether an entry is worthwhile, and it includes the effect of
    # the pass on its neighbors.
    if not best:
        args.say("\nThe baseline was fastest in every phase.")
        return report
    results, failed = sweep(args, "confirmation", ["", best], baseline_err, 2 * args.rounds,
                            "transform")
    report["phases"]["confirmation"] = {"results": results, "rejected": failed}
    times = {x["tune"]: x["median_ms"] for x in results}
    if best not in times or "" not in times:
        raise JobError("Confirmation failed")
    gain = 1 - times[best] / times[""]
    report["best"] = {"tune": best, "gain": gain}
    args.say(f"\nBest: {best!r}, {gain:.1%} {'faster' if gain >= 0 else 'slower'} than the "
             "baseline (whole transform)")
    if gain < args.min_gain:
        args.say(f"Below --min-gain {args.min_gain:.0%}: keep the baseline.")
        return report
    algorithm, params = split_tune(best)
    report["entries"] = entries(args, base_stage, traced("confirmation", best)[0], algorithm,
                                params)
    return report


class JobQueue:
    """Hands out jobs to the GPUs. A GPU gets a job on its current grid if there is one left,
    which reuses the input data, else a job on a grid that no other GPU works on, else any."""

    def __init__(self, jobs):
        self.waiting = list(enumerate(jobs))
        self.current = {}  # benchmark options of the job of each device
        self.lock = threading.Lock()

    def take(self, device):
        """The (index, job) to run next, or None."""
        with self.lock:
            own = self.current.pop(device, None)
            if not self.waiting:
                return None

            def rank(item):
                grid = item[1].bench_args
                return 0 if grid == own else 1 if grid not in self.current.values() else 2

            item = min(self.waiting, key=rank)
            self.waiting.remove(item)
            self.current[device] = item[1].bench_args
            return item


def parse_job(text, defaults):
    """A job: optional --axis and --direction, then benchmark options."""
    words = shlex.split(text)
    job = argparse.Namespace(**vars(defaults))
    while words and words[0] in ("--axis", "--direction"):
        if len(words) < 2:
            raise SystemExit(f"Missing value in job {text!r}")
        key, value = words[0][2:], words[1]
        if value not in (AXES if key == "axis" else ("forward", "backward")):
            raise SystemExit(f"Invalid {key} {value!r} in job {text!r}")
        setattr(job, key, value)
        words = words[2:]
    if words and words[0] == "--":
        words = words[1:]
    job.bench_args = words
    job.name = " ".join([f"--axis {job.axis} --direction {job.direction}"] + words)
    return job


def parse_lengths(text):
    """Lengths from a list of numbers and ranges, e.g. 16-128,135."""
    lengths = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        try:
            lengths += range(int(first), int(last or first) + 1)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid lengths {part!r}") from None
    if not lengths or min(lengths) < 1:
        raise argparse.ArgumentTypeError(f"invalid lengths {text!r}")
    return list(dict.fromkeys(lengths))


def length_jobs(lengths):
    """Jobs for every pass of n^3 grids with kernels of its own: C2C x, y and z and R2C x. The y
    and z passes of R2C plans run the C2C kernels on about half the lines."""
    return [f"--axis {axis} --direction {direction} -d {n},{n},{n} -P {precision} -t {kind}"
            for n in lengths for precision in ("double", "float")
            for kind, axes in (("c2c", AXES), ("r2c", "x")) for axis in axes
            for direction in ("forward", "backward")]


def default_device():
    for var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        if os.environ.get(var):
            return os.environ[var].split(",")[0]
    return "0"


def default_compile_threads(processes):
    return max(1, min(16, len(os.sched_getaffinity(0)) // processes))


def run_workers(work, devices):
    """Run work(device) for all devices in parallel and pass on its exceptions."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        for worker in [pool.submit(work, d) for d in devices]:
            worker.result()


def main():
    parser = argparse.ArgumentParser(
        usage="%(prog)s BINARY [options] [--job ARGS ...] [-- benchmark options]",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary", help="path to bench_spfft_v2 built with a GPU backend")
    parser.add_argument("--axis", choices=list(AXES), default="x")
    parser.add_argument("--direction", choices=["forward", "backward"], default="forward")
    parser.add_argument("--job", action="append", default=[], metavar="ARGS",
                        help="a pass to tune: [--axis A] [--direction D] benchmark options, "
                             "e.g. '-d 270,64,64 -P double'; repeat for more passes")
    parser.add_argument("--jobs", metavar="FILE",
                        help="file with one --job value per line; # starts a comment")
    parser.add_argument("--lengths", type=parse_lengths, default=[], metavar="LIST",
                        help="add jobs for all passes of n^3 grids of these lengths, e.g. "
                             "16-128,135: C2C x, y, z and R2C x, both directions and precisions")
    parser.add_argument("--gpus", default=default_device(),
                        help="comma-separated GPU ids for parallel jobs, one job per GPU at a "
                             "time (default: the first visible GPU)")
    parser.add_argument("--phases", default="algorithm,order,geometry",
                        help="comma-separated subset of algorithm,order,geometry")
    parser.add_argument("--time", choices=["pass", "transform"], default="pass",
                        help="what the phases time: the tuned pass or the whole transform. The "
                             "confirmation always times the whole transform (default: pass)")
    parser.add_argument("--rounds", type=int, default=5, help="interleaved rounds per phase")
    parser.add_argument("--drop", default="0.05,0.03", metavar="FIRST,LATER",
                        help="drop a candidate from its phase if it is slower than the fastest one "
                             "by more than the fraction FIRST after round 1 or LATER after another "
                             "round, or none (default: %(default)s). The phase's start is kept")
    parser.add_argument("--compile-threads", type=int, metavar="N",
                        help="threads per benchmark process that compile the kernels of a phase "
                             "(default: the CPUs divided among the GPUs in use, at most 16)")
    parser.add_argument("-w", "--warmup", type=int, default=10, help="benchmark warmup iterations")
    parser.add_argument("-n", "--iters", type=int, default=100, help="benchmark timed iterations")
    parser.add_argument("--max-orders", type=int, default=32, help="radix order candidates")
    parser.add_argument("--min-gain", type=float, default=0.03,
                        help="relative gain of the whole transform required to suggest an entry "
                             "(default 0.03)")
    parser.add_argument("--min-step", type=float, default=0.015,
                        help="relative gain a phase's winner needs over the phase's start to be "
                             "kept, in terms of --time (default 0.015)")
    parser.add_argument("--candidates", nargs="*", default=[],
                        help="extra tuning strings to time in a final phase, e.g. threads=54")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the baseline and the candidates without timing them")
    parser.add_argument("--show", type=int, default=8, help="results shown per phase")
    parser.add_argument("--output", help="write all results as JSON to this file")
    parser.epilog = "Arguments after -- form one more job, e.g. -- -d 270,64,64 -P double."
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    texts = list(args.job)
    if args.jobs:
        with open(args.jobs) as f:
            texts += [line.split("#")[0].strip() for line in f if line.split("#")[0].strip()]
    texts += length_jobs(args.lengths)
    if split < len(argv) or not texts:
        texts.append(shlex.join(argv[split + 1:]))
    jobs = [parse_job(t, args) for t in texts]
    devices = [d.strip() for d in args.gpus.split(",") if d.strip()]
    if not devices:
        sys.exit("--gpus lists no device")
    if args.compile_threads is None:
        args.compile_threads = default_compile_threads(min(len(devices), len(jobs)))

    # A single job reports as it goes. Parallel jobs collect their report and print it whole.
    live = len(jobs) == 1
    lock = threading.Lock()
    todo = JobQueue(jobs)
    reports = [None] * len(jobs)

    def run(index, job):
        lines = []
        job.say = (lambda text="": print(text, flush=True)) if live else lines.append
        start = time.perf_counter()
        if not live:
            with lock:
                print(f"[GPU {job.device}] start {index + 1}/{len(jobs)}: {job.name}",
                      file=sys.stderr, flush=True)
        try:
            report = tune_job(job)
            error = None
        except JobError as e:
            report, error = {}, str(e)
            job.say(f"Error: {error}")
        report.update(job=job.name, device=job.device, error=error)
        if not live:
            with lock:
                print(f"[GPU {job.device}] done {index + 1}/{len(jobs)} in "
                      f"{time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)
                print(f"\n### {index + 1}/{len(jobs)}: {job.name} (GPU {job.device})")
                print("\n".join(lines), flush=True)
        return report

    def work(device):
        server = None
        try:
            while item := todo.take(device):
                index, job = item
                # A failed job can end the process. The next job then starts a new one.
                if server and not server.alive():
                    server.close()
                    server = None
                if not server:
                    server = BenchServer(args, device)
                job.device, job.server = device, server
                reports[index] = run(index, job)
        finally:
            if server:
                server.close()

    run_workers(work, devices[:len(jobs)])

    if args.output:
        with open(args.output, "w") as f:
            json.dump(reports, f, indent=1)
    if not live:
        print("\n### Summary")
        for r in reports:
            best = r.get("best")
            result = (f"error: {r['error']}" if r["error"]
                      else f"{best['tune']!r}, {best['gain']:.1%} faster" if best
                      else "baseline" if not args.dry_run else "dry run")
            print(f"  {r['job']}: {result}")
        for table in ("algorithms", "parameters"):
            found = [text for r in reports for t, text in r.get("entries", []) if t == table]
            if found:
                print(f"\n  // {table} table")
                print("\n".join(found))
    if any(r["error"] for r in reports):
        sys.exit(1)


if __name__ == "__main__":
    main()
