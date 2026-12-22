#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause

"""Turn tune_sweep.py results of many passes into profile entries that hold beyond the swept grids.

tune_sweep.py times every pass on one grid. The best parameters also depend on the number of lines
of a pass, which changes with the other grid sides, the density of the sphere and the transform
kind: R2C plans run the y and z kernels on about half the lines. The script therefore

  1. shortlists the fastest candidates of the sweep for each length and axis,
  2. times them again, as pass times, on n^3 and wide grids, with sparse and dense spheres, and for
     y and z in C2C and R2C plans, in the precisions and directions of the sweep,
  3. selects per length and axis the candidate with the lowest mean time among those that slow no
     timed pass by more than --tolerance. It selects separately by precision or direction only if
     that gains --split-gain more,
  4. merges entries that differ in one field only and prints them for the profile's tables.

Example, for all lengths from 16 to 128 on four GPUs:

  benchmark/tune_sweep.py build/bin/bench_spfft_v2 --gpus 0,1,2,3 --lengths 16-128 \\
      --output sweep.json
  benchmark/tune_select.py build/bin/bench_spfft_v2 sweep.json --gpus 0,1,2,3 \\
      --profile src/spfft/gpu/tuning/profiles/sm_90.hpp --output select.json

--output keeps the timings. With --timings select.json, the script selects again from them, for
example with other thresholds, without a GPU and without the sweep.
"""

import argparse
import collections
import itertools
import json
import math
import queue
import re
import statistics
import sys
import threading
import time

import tune_sweep
from tune_sweep import AXES, JobError, split_tune

DIRECTIONS = ("backward", "forward")
PRECISIONS = ("float", "double")
# Values of the PassMatch fields that an entry can leave out.
DOMAIN = {"axis": (0, 1, 2), "bytes": (8, 16), "forward": (0, 1), "real": (0, 1)}


def mean(ratios):
    return math.exp(sum(map(math.log, ratios)) / len(ratios))


# --- Candidates of the sweep ------------------------------------------------------------------


def sweep_ratios(report):
    """Time ratios of all candidates of a pass to its default. Each phase starts from the winner of
    the one before, so its ratios are scaled by the gain of that winner."""
    ratios, scale = {}, 1.0
    for name in ("algorithm", "order", "geometry"):
        phase = report["phases"].get(name)
        if not phase:
            continue
        times = {x["tune"]: x["median_ms"] for x in phase["results"]}
        for tune, t in times.items():
            ratios.setdefault(tune, scale * t / times[phase["start"]])
        scale *= times[phase["chosen"]] / times[phase["start"]]
    return ratios


def shortlist(passes, args):
    """The candidates of a group worth timing again: the best on average over its passes, then the
    best of each pass in turn. Empty if no pass gains enough for an entry."""
    if min(min(p.values()) for p in passes) > 1 - args.min_gain:
        return []
    common = set.intersection(*(set(p) for p in passes)) - {""}
    lists = [sorted(p, key=lambda c: (p[c], c)) for p in passes]
    turns = itertools.zip_longest(*([c for c in q if c and p[c] < 1][:6]
                                    for p, q in zip(passes, lists)))
    ranked = sorted(common, key=lambda c: (mean([p[c] for p in passes]), c))[:5]
    ranked += [c for turn in turns for c in turn if c]
    return list(dict.fromkeys(ranked))[:args.candidates]


def load_groups(files, args):
    """The passes of the sweeps by (length, axis, real). R2C y and z passes run the C2C kernels, so
    only x groups are split by transform kind, and real is None for the others."""
    ratios, cells = collections.defaultdict(list), collections.defaultdict(set)
    for report in (r for f in files for r in json.load(open(f))):
        if report.get("error"):
            print(f"Skipping failed job: {report['job']}", file=sys.stderr)
            continue
        if report.get("timing") != "pass":
            sys.exit("The sweep has to time passes (tune_sweep.py --time pass)")
        base = report["baseline"]
        key = base["n"], base["axis"], base["real"] if base["axis"] == 0 else None
        if args.lengths and key[0] not in args.lengths:
            continue
        ratios[key].append(sweep_ratios(report))
        cells[key].add((PRECISIONS[base["bytes"] == 16], DIRECTIONS[base["forward"]]))
    groups = {key: (shortlist(passes, args), sorted(cells[key]))
              for key, passes in ratios.items()}
    print(f"{len(groups)} groups of passes in the sweep, "
          f"{sum(bool(c) for c, _ in groups.values())} with candidates")
    return {key: g for key, g in groups.items() if g[0]}


# --- Timing -----------------------------------------------------------------------------------


def conditions(n, axis, real, args):
    """Grids, sphere radii and transform kinds to time a group with."""
    wide = tuple(n if a == axis else args.wide for a in range(3))
    kinds = ("c2c", "r2c") if real is None else ("r2c",) if real else ("c2c",)
    return list(itertools.product(dict.fromkeys(((n,) * 3, wide)), args.radii, kinds))


def time_group(server, key, candidates, cells, args):
    """Time the candidates of a group under all conditions, as ratios to the default."""
    n, axis, real = key
    results = []
    alive = {cell: list(candidates) for cell in cells}
    for (grid, radius, kind), cell in itertools.product(conditions(n, axis, real, args), cells):
        # A candidate that is too slow once cannot be selected for this precision and direction.
        if not alive[cell]:
            continue
        precision, direction = cell
        job = argparse.Namespace(
            axis=AXES[axis], direction=direction, warmup=args.warmup, iters=args.iters,
            bench_args=["-d", ",".join(map(str, grid)), "-r", str(radius), "-P", precision, "-t",
                        kind])
        server.start_job(job)
        records = server.run([tune_sweep.spec(job, c) for c in [""] + alive[cell]], args.rounds,
                             job.axis, args.drop)
        base = records[0]
        if not base["ok"]:
            raise JobError(f"Default failed for {' '.join(job.bench_args)}: {base.get('error')}")
        name = ("fwd" if direction == "forward" else "bwd") + "_pass_median_ms"
        limit = tune_sweep.accuracy_limit(base, base["roundtrip_err"])
        ratios, stages = {}, {}
        for tune, record in zip(alive[cell], records[1:]):
            if not record["ok"] or record["roundtrip_err"] > limit:
                continue
            own = [s for s in record["stages"]
                   if s["axis"] == axis and s["forward"] == (direction == "forward")]
            # A parameter override of a multi-block pass applies to every stage, unlike an entry.
            if len(own) == 1:
                ratios[tune] = statistics.median(record[name]) / statistics.median(base[name])
                stages[tune] = {"stage": own[0]["stage"], "split": own[0]["split"]}
        alive[cell] = [c for c in alive[cell] if ratios.get(c, 2) <= 1 + 2 * args.tolerance]
        results.append({"n": n, "axis": axis, "real": real, "precision": precision,
                        "direction": direction, "grid": grid, "radius": radius, "kind": kind,
                        "ratios": ratios, "stages": stages})
    return results


def time_groups(groups, args):
    todo = queue.Queue()
    for item in sorted(groups.items(), key=lambda g: (-g[0][0], g[0][1], bool(g[0][2]))):
        todo.put(item)
    total, start = todo.qsize(), time.perf_counter()
    results, errors, done, lock = [], [], itertools.count(1), threading.Lock()

    def work(device):
        server = None
        try:
            while True:
                try:
                    key, (candidates, cells) = todo.get_nowait()
                except queue.Empty:
                    return
                if server and not server.alive():
                    server.close()
                    server = None
                server = server or tune_sweep.BenchServer(args, device)
                try:
                    found = time_group(server, key, candidates, cells, args)
                    with lock:
                        results.extend(found)
                except JobError as e:
                    with lock:
                        errors.append(f"n={key[0]} {AXES[key[1]]}: {e}")
                with lock:
                    if (count := next(done)) % 25 == 0:
                        print(f"{count}/{total} groups, "
                              f"{time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)
        finally:
            if server:
                server.close()

    tune_sweep.run_workers(work, args.gpus)
    print(f"Timed {len(results)} passes of {total} groups in {time.perf_counter() - start:.0f} s")
    for e in errors:
        print(f"Error: {e}", file=sys.stderr)
    return results, bool(errors)


# --- Selection --------------------------------------------------------------------------------


def choose(passes, args):
    """The best candidate for all passes as (mean ratio, worst ratio, candidate), or the default."""
    found = []
    for c in sorted(set.intersection(*(set(p["ratios"]) for p in passes))):
        ratios = [p["ratios"][c] for p in passes]
        if max(ratios) <= 1 + args.tolerance and mean(ratios) <= 1 - args.min_gain:
            found.append((mean(ratios), max(ratios), c))
    if not found:
        return 1.0, 1.0, ""
    # Of candidates within the noise of the best one, take the one that overrides the least.
    best = min(found)[0]
    return min((f for f in found if f[0] <= best + 0.006), key=lambda f: (f[2].count(","), f))


def partition(passes, dims):
    parts = collections.defaultdict(list)
    for p in passes:
        parts[tuple(p[d] for d in dims)].append(p)
    return parts


def select(results, args):
    """Rules as dicts with the match, the candidate, its stage and its gains."""
    groups = collections.defaultdict(list)
    for p in results:
        groups[p["n"], p["axis"], p["real"]].append(p)
    rules = []
    for (n, axis, real), passes in sorted(groups.items(), key=lambda g: (g[0][0], g[0][1],
                                                                         bool(g[0][2]))):
        best = None
        for dims in ((), ("precision",), ("direction",), ("precision", "direction")):
            parts = partition(passes, dims)
            chosen = {k: choose(v, args) for k, v in parts.items()}
            ratio = mean([c[0] for c in chosen.values()])
            if best is None or ratio < best[0] - args.split_gain:
                best = ratio, dims, parts, chosen
        _, dims, parts, chosen = best
        for k in sorted(chosen):
            ratio, worst, tune = chosen[k]
            if not tune:
                continue
            match = {"n": n, "axis": axis}
            for dim, value in zip(dims, k):
                if dim == "precision":
                    match["bytes"] = 16 if value == "double" else 8
                else:
                    match["forward"] = int(value == "forward")
            if real is not None:
                match["real"] = real
            rules.append({"match": match, "tune": tune, "stage": parts[k][0]["stages"][tune],
                          "gain": 1 - ratio, "worst": worst - 1})
    return rules


# --- Entries ----------------------------------------------------------------------------------


def merge(entries):
    """Join entries (match, text, gains) that differ in one match field and cover its values."""
    for field, domain in DOMAIN.items():
        for match, text, _ in entries:
            if field not in match:
                continue
            rest = {k: v for k, v in match.items() if k != field}
            same = [e for e in entries if e[1] == text and field in e[0]
                    and {k: v for k, v in e[0].items() if k != field} == rest]
            if len(same) == len(domain):
                at = entries.index(same[0])
                joined = rest, text, [g for e in same for g in e[2]]
                others = [e for e in entries if e not in same]
                return merge(others[:at] + [joined] + others[at:])
    return entries


def table_entries(rules):
    algorithms, parameters = [], []
    for rule in rules:
        algorithm, params = split_tune(rule["tune"])
        fields = dict(i.partition("=")[::2] for i in rule["tune"].split(","))
        if "rader" in fields:
            algorithms.append((rule["match"], "{.method = Method::Rader}", [rule["gain"]]))
        elif algorithm:
            split = f", .split = {fields['split']}" if "split" in fields else ""
            text = f"{{.method = Method::Bluestein, .padding = {fields['bluestein']}{split}}}"
            algorithms.append((rule["match"], text, [rule["gain"]]))
        if params:
            values = [f".{k} = {fields[k]}" for k in ("threads", "batch") if k in fields]
            if "order" in fields:
                values.append(f".order = {{{fields['order'].replace('x', ', ')}}}")
            stage = rule["stage"]
            split = f".split = {stage['split']}, " if stage["split"] != 1 else ""
            text = f"{{{split}.stage = {stage['stage']}, .multi = 0}}, {{{', '.join(values)}}}"
            parameters.append((rule["match"], text, [rule["gain"]]))
    return merge(algorithms), merge(parameters)


def format_entry(entry):
    match, text, gains = entry
    fields = ", ".join(f".{k} = {match[k]}" for k in ("n", *DOMAIN) if k in match)
    return f"    {{{{{fields}}}, {text}}},  // {sum(gains) / len(gains):.0%}"


def designated(text):
    return {k: int(v) for k, v in re.findall(r"\.(\w+) = (-?\d+)", text)}


def hidden_entries(source, algorithms, parameters):
    """Entries of a profile header that the new ones hide completely if placed before them."""
    hidden = []
    for text in re.findall(r"^    (\{\{\.n = .*?\}\},)", source, re.M | re.S):
        match, second = (designated(p) for p in text.split("}")[:2])
        if "min_lines" in match or "max_lines" in match:
            continue
        if ".stage =" in text.split("}")[1]:
            stage = second.get("stage"), second.get("split", 1)
            new = [m for m, t, _ in parameters
                   if (designated(t)["stage"], designated(t).get("split", 1)) == stage]
        elif ".method" in text:
            new = [m for m, _, _ in algorithms]
        else:
            continue
        passes = [dict(zip(DOMAIN, v), n=match["n"]) for v in itertools.product(*DOMAIN.values())]
        accepts = lambda m, q: all(q[k] == v for k, v in m.items())
        if all(any(accepts(m, q) for m in new) for q in passes if accepts(match, q)):
            hidden.append(" ".join(text.split()))
    return hidden


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary", nargs="?", help="path to bench_spfft_v2, as for the sweep")
    parser.add_argument("sweeps", nargs="*", help="--output files of tune_sweep.py")
    parser.add_argument("--timings", nargs="+", metavar="FILE",
                        help="select from --output files of this script instead of timing. Several "
                             "files are combined")
    parser.add_argument("--output", help="write the timings as JSON to this file")
    parser.add_argument("--profile", metavar="HEADER",
                        help="profile header to check for entries that the new ones hide")
    parser.add_argument("--lengths", type=tune_sweep.parse_lengths, metavar="LIST",
                        help="only these lengths, e.g. 16-64,135 (default: all)")
    parser.add_argument("--gpus", default=tune_sweep.default_device(),
                        help="comma-separated GPU ids (default: the first visible GPU)")
    parser.add_argument("--radii", default="0.5,0.914", metavar="LIST",
                        help="sphere radii to time with (default: %(default)s)")
    parser.add_argument("--wide", type=int, default=160, metavar="N",
                        help="other sides of the wide grid (default: %(default)s)")
    parser.add_argument("--candidates", type=int, default=10,
                        help="candidates per length and axis (default: %(default)s)")
    parser.add_argument("--min-gain", type=float, default=0.04,
                        help="mean gain of the pass an entry needs (default: %(default)s)")
    parser.add_argument("--tolerance", type=float, default=0.015,
                        help="slowdown allowed for any timed pass (default: %(default)s)")
    parser.add_argument("--split-gain", type=float, default=0.05,
                        help="additional mean gain that justifies entries per precision or "
                             "direction (default: %(default)s)")
    parser.add_argument("--rounds", type=int, default=5, help="interleaved rounds")
    parser.add_argument("--drop", default="0.12,0.08", metavar="FIRST,LATER",
                        help="as for tune_sweep.py (default: %(default)s)")
    parser.add_argument("-w", "--warmup", type=int, default=10)
    parser.add_argument("-n", "--iters", type=int, default=100)
    parser.add_argument("--compile-threads", type=int, metavar="N",
                        help="as for tune_sweep.py")
    args = parser.parse_args()
    failed = False
    if args.timings:
        if args.binary or args.output:
            parser.error("--timings takes neither a binary nor --output")
        results = [r for f in args.timings for r in json.load(open(f))
                   if not args.lengths or r["n"] in args.lengths]
    else:
        if not args.binary or not args.sweeps:
            parser.error("a binary and sweep files, or --timings, are required")
        args.radii = [float(r) for r in args.radii.split(",")]
        args.gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
        args.compile_threads = args.compile_threads or tune_sweep.default_compile_threads(
            len(args.gpus))
        results, failed = time_groups(load_groups(args.sweeps, args), args)
        if args.output:
            with open(args.output, "w") as f:
                json.dump(results, f)

    rules = select(results, args)
    if not rules:
        print("No candidate gains enough under all conditions.")
        sys.exit(failed)
    print(f"\n{len(rules)} rules for {len({r['match']['n'] for r in rules})} lengths, "
          f"{1 - mean([1 - r['gain'] for r in rules]):.1%} mean gain of their passes, worst timed "
          f"pass {max(r['worst'] for r in rules):+.1%}")
    algorithms, parameters = table_entries(rules)
    for name, entries in (("algorithms", algorithms), ("parameters", parameters)):
        if entries:
            print(f"\n    // {name} table, {len(entries)} entries with the gain of the pass")
            print("\n".join(map(format_entry, entries)))
    if args.profile:
        with open(args.profile) as f:
            hidden = hidden_entries(f.read(), algorithms, parameters)
        print(f"\n{len(hidden)} entries of {args.profile} are hidden by the new ones and have to "
              "be removed:" if hidden else f"\nThe new entries hide none of {args.profile}.")
        print("\n".join(f"    {h}" for h in hidden))
    sys.exit(failed)


if __name__ == "__main__":
    main()
