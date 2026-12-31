#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause

"""Combine tune_sweep.py results of many passes into a few profile entries.

Reads the --output files of tune_sweep.py. For each kind of choice, it compares every
candidate with the start of its phase in the same pass, as a time ratio (of the pass alone,
unless the sweep used --time transform):

  order      radix orders, grouped by the length they factor (a profile's direct_orders)
  algorithm  Rader and Bluestein overrides, grouped by physical length
  parameters radix order, threads per line and lines per block together, grouped by physical
             length, stage length and split

First it reports which pass properties the best choice depends on. Using one choice for a
whole group costs some time relative to the best choice of each pass (the regret). The
report shows the regret for groups by length alone and when the groups are also split by
axis, direction, precision or transform kind. A dimension that removes most of the regret
matters; the others do not.

Then it suggests entries: for each group, the choice with the lowest mean time ratio, if it
gains at least --min-gain on average and slows no pass in the group by more than --tolerance.
Choices that some pass of the group did not time are not considered for that group.

The suggestions hold for the grids of the sweep. The best number of lines per block depends on the
number of lines, so use tune_select.py to time the leading candidates on other grids and to produce
the entries of a profile.

Example:

  benchmark/tune_aggregate.py pilot.json
"""

import argparse
import collections
import json
import math
import sys

DIMENSIONS = ("axis", "direction", "precision", "kind")
AXES = "xyz"


def split_tune(tune):
    items = [i for i in tune.split(",") if i]
    algorithm = [i for i in items if i.split("=")[0] in {"rader", "bluestein", "split", "full",
                                                          "parts"}]
    return ",".join(algorithm), ",".join(i for i in items if i not in algorithm)


def part(tune, keys):
    """The items of a tuning string with the given keys, in their order."""
    return ",".join(i for i in tune.split(",") if i and i.split("=")[0] in keys)


class Observation:
    """The candidates of one phase of one pass, as time ratios to the phase's start."""

    def __init__(self, report, phase, group, label):
        base = report["baseline"]
        self.job = report["job"]
        self.n = base["n"]
        self.props = {
            "axis": AXES[base["axis"]],
            "direction": "forward" if base["forward"] else "backward",
            "precision": "fp64" if base["bytes"] == 16 else "fp32",
            "kind": "r2c" if base["real"] else "c2c",
        }
        results = phase["results"]
        start = next(x for x in results if x["tune"] == phase["start"])
        self.stage = start["stages"][0]
        self.group = group(self)
        self.ratios = {label(self, x["tune"]): x["median_ms"] / start["median_ms"]
                       for x in results}
        self.start = label(self, phase["start"])

    def describe(self):
        return f"n={self.n} " + " ".join(self.props.values())


class ParameterObservation(Observation):
    """The parameter overrides that the order and geometry phases of a pass timed, as ratios to its
    default parameters. The geometry phase starts from the winner of the order phase, so its ratios
    are scaled by the gain of that winner. The empty label stands for the default."""

    def __init__(self, report):
        phases = [report["phases"][p] for p in ("order", "geometry") if p in report["phases"]]
        super().__init__(report, phases[0],
                         lambda o: (o.n, o.stage["stage"], o.stage["split"]),
                         lambda o, tune: split_tune(tune)[1])
        scale = 1.0
        for phase in phases:
            times = {x["tune"]: x["median_ms"] for x in phase["results"]}
            for tune, t in times.items():
                self.ratios.setdefault(split_tune(tune)[1], scale * t / times[phase["start"]])
            scale *= times[phase["chosen"]] / times[phase["start"]]


def observations(reports, name, group, label):
    out = []
    for r in reports:
        phase = r.get("phases", {}).get(name)
        if not r.get("error") and phase and "start" in phase:
            out.append(Observation(r, phase, group, label))
    return out


def best_common(obs):
    """The choice with the lowest mean log ratio among those every observation timed."""
    common = set.intersection(*(set(o.ratios) for o in obs))
    return min(common, key=lambda c: (sum(math.log(o.ratios[c]) for o in obs), c))


def regret(obs, dims):
    """Mean slowdown of one choice per group (and given dimensions) versus the per-pass best."""
    groups = collections.defaultdict(list)
    for o in obs:
        groups[(o.group,) + tuple(o.props[d] for d in dims)].append(o)
    total = []
    for members in groups.values():
        choice = best_common(members)
        total += [o.ratios[choice] / min(o.ratios.values()) for o in members]
    return sum(total) / len(total) - 1, len(groups)


# PassMatch fields of the dimensions.
def match_fields(dims, values):
    fields = []
    for d, v in zip(dims, values):
        if d == "axis":
            fields.append(f".axis = {AXES.index(v)}")
        elif d == "precision":
            fields.append(f".bytes = {16 if v == 'fp64' else 8}")
        elif d == "direction":
            fields.append(f".forward = {int(v == 'forward')}")
        elif d == "kind":
            fields.append(f".real = {int(v == 'r2c')}")
    return fields


def analyze(name, obs, args, entry, by=()):
    if not obs:
        return
    print(f"\n=== {name}: {len(obs)} passes, {len({o.group for o in obs})} groups")
    gain = 1 - sum(min(o.ratios.values()) for o in obs) / len(obs)
    print(f"  best choice of every pass: {gain:.1%} mean gain over the phase start")
    print("  regret of one choice per group, mean over passes:")
    for dims in [()] + [(d,) for d in DIMENSIONS]:
        value, count = regret(obs, dims)
        print(f"    {'length' + ''.join(' + ' + d for d in dims):24} {value:6.2%}"
              f"  ({count} groups)")

    print(f"  suggestions per length{''.join(' + ' + d for d in by)} (mean gain >= "
          f"{args.min_gain:.1%}, no pass slower than {args.tolerance:.1%}):")
    groups = collections.defaultdict(list)
    for o in obs:
        groups[(o.group,) + tuple(o.props[d] for d in by)].append(o)
    lines = []
    for key in sorted(groups):
        members = groups[key]
        choice = best_common(members)
        ratios = [o.ratios[choice] for o in members]
        mean = 1 - math.exp(sum(map(math.log, ratios)) / len(ratios))
        worst = max(ratios) - 1
        starts = {o.start for o in members}
        status = ""
        if all(choice == s for s in starts):
            status = "keep"
        elif mean < args.min_gain:
            status = "small"
        elif worst > args.tolerance:
            status = "mixed"
        if args.verbose or not status:
            head = key[0] if isinstance(key[0], tuple) else key[:1]
            label = " ".join(map(str, head + key[1:]))
            print(f"    {label:>14}: {choice or '(start)'!r:32} {mean:+6.1%} mean, worst pass "
                  f"{worst:+.1%}, {len(members)} passes {status}")
            if args.verbose and status == "mixed":
                for o in members:
                    print(f"            {o.describe()}: {o.ratios[choice] - 1:+.1%}")
        if not status:
            lines.append(entry(key[0], choice, match_fields(by, key[1:])))
    if lines:
        print("\n" + "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="--output files of tune_sweep.py")
    parser.add_argument("--min-gain", type=float, default=0.02,
                        help="mean gain a group needs for an entry (default 0.02)")
    parser.add_argument("--tolerance", type=float, default=0.01,
                        help="slowdown allowed for any pass of a group (default 0.01)")
    parser.add_argument("--algorithm-by", default="", metavar="DIMS",
                        help=f"split algorithm groups by these of {','.join(DIMENSIONS)}")
    parser.add_argument("--parameters-by", default="", metavar="DIMS",
                        help="split parameter groups likewise, e.g. axis,precision")
    parser.add_argument("--verbose", action="store_true", help="list every group")
    args = parser.parse_args()
    by = {}
    for name in ("algorithm", "parameters"):
        by[name] = tuple(d for d in getattr(args, f"{name}_by").split(",") if d)
        if any(d not in DIMENSIONS for d in by[name]):
            sys.exit(f"--{name}-by takes dimensions from {', '.join(DIMENSIONS)}")
    reports = [r for f in args.files for r in json.load(open(f))]
    # Ratios of pass times and of whole transform times are not comparable. Files without the
    # field predate pass timing.
    timing = {r.get("timing", "transform") for r in reports if not r.get("error")}
    if len(timing) > 1:
        sys.exit("The files mix sweeps with --time pass and --time transform")
    failed = [r for r in reports if r.get("error")]
    print(f"{len(reports)} passes from {len(args.files)} file(s), {len(failed)} failed")
    if timing:
        print("Times are those of the " +
              ("tuned pass alone" if timing == {"pass"} else "whole transform"))
    for r in failed:
        print(f"  failed: {r['job']}: {r['error']}")

    # Radix orders, by the length they factor. The start is the pass's default order.
    def order_label(o, tune):
        return part(tune, {"order"}).removeprefix("order=") or o.stage["order"]

    analyze("order", observations(reports, "order",
                                  lambda o: o.stage["stage"] // o.stage["split"], order_label),
            args, lambda key, choice, _: f"    {{{key}, {{{choice.replace('x', ', ')}}}}},")

    # Algorithms, by physical length.
    def algorithm_entry(key, choice, match):
        fields = dict(i.partition("=")[::2] for i in choice.split(","))
        rule = ("{.method = Method::Rader}" if "rader" in fields else
                f"{{.method = Method::Bluestein, .padding = {fields['bluestein']}"
                + (f", .split = {fields['split']}}}" if "split" in fields else "}"))
        return f"    {{{{{', '.join([f'.n = {key}'] + match)}}}, {rule}}},"

    analyze("algorithm", observations(reports, "algorithm", lambda o: o.n,
                                      lambda o, tune: split_tune(tune)[0]),
            args, algorithm_entry, by["algorithm"])

    # Parameters, by physical length and stage. Each entry sets exactly the fields of the timed
    # override, because an entry, too, leaves the other fields to the baseline.
    def parameter_entry(key, choice, match):
        n, stage, split = key
        fields = dict(i.partition("=")[::2] for i in choice.split(","))
        rule = [f".{k} = {fields[k]}" for k in ("threads", "batch") if k in fields]
        if "order" in fields:
            rule.append(f".order = {{{fields['order'].replace('x', ', ')}}}")
        return (f"    {{{{{', '.join([f'.n = {n}'] + match)}}}, "
                f"{{.split = {split}, .stage = {stage}, .multi = 0}}, {{{', '.join(rule)}}}}},")

    analyze("parameters", [ParameterObservation(r) for r in reports if not r.get("error")
                           and {"order", "geometry"} & set(r.get("phases", {}))],
            args, parameter_entry, by["parameters"])


if __name__ == "__main__":
    main()
