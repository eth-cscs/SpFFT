#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause

"""Run SpFFT benchmarks across SIRIUS cases and report timings and roundtrip errors."""

import argparse
import json
import math
import os
import shlex
import subprocess
import sys

# Launcher of runs with more than one rank; {ranks} and {threads} are substituted. The default is
# for Open MPI; e.g. "mpiexec -n {ranks}" for MPICH.
DEFAULT_LAUNCHER = "mpirun -np {ranks} --map-by slot:PE={threads} --bind-to core"

DEFAULT_CASES = [
    "Si64-wf",
    "Si216-wf",
    "Si512-wf",
    "Si1728-wf",
    "Si4096-wf",
    "slab-wf",
    "Si216-rho",
    "Si1728-rho",
]


def run_one(
    binary: str,
    case: str,
    trans_type: str,
    precision: str,
    batch_size: int,
    threads: int,
    ranks: int,
    warmup: int,
    iters: int,
    extra_args: list[str],
    launcher: str = DEFAULT_LAUNCHER,
) -> dict:
    cmd = []
    if ranks > 1:
        cmd.extend(shlex.split(launcher.format(ranks=ranks, threads=threads)))
    cmd.extend(
        [
            binary,
            "--case",
            case,
            "-t",
            trans_type,
            "-P",
            precision,
            "-b",
            str(batch_size),
            "-T",
            str(threads),
            "-w",
            str(warmup),
            "-n",
            str(iters),
            "--json",
        ]
    )
    cmd.extend(extra_args)

    env = os.environ.copy()
    env.setdefault("OMP_PROC_BIND", "close")
    env.setdefault("OMP_PLACES", "cores")
    env["OMP_NUM_THREADS"] = str(threads)

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"No JSON output from: {' '.join(cmd)}\nstdout:\n{proc.stdout}")


def check_roundtrip(result: dict, precision: str) -> tuple[bool, str]:
    rt_tol = 1e-5 if precision == "float" else 1e-12
    err = result["roundtrip_err"]
    if not math.isfinite(err) or err > rt_tol:
        return False, f"roundtrip err {err:.2e} > {rt_tol:.0e}"
    return True, "ok"


def fmt_ms(v: float) -> str:
    if v >= 100.0:
        return f"{v:.1f}"
    if v >= 10.0:
        return f"{v:.2f}"
    return f"{v:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", help="Path to bench_spfft")
    parser.add_argument(
        "--cases",
        nargs="+",
        default=DEFAULT_CASES,
        help="Named cases to run",
    )
    parser.add_argument("-t", "--type", choices=["c2c", "r2c"], default="c2c")
    parser.add_argument("-P", "--precision", choices=["double", "float"], default="double")
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=1,
        help="Transforms per call; times are for the whole call (default: %(default)s)",
    )
    parser.add_argument("-T", "--threads", type=int, default=1)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("-w", "--warmup", type=int, default=2)
    parser.add_argument("-n", "--iters", type=int, default=10)
    parser.add_argument("--flush", action="store_true")
    parser.add_argument("--gpu", action="store_true", help="Run on GPU with device buffers")
    parser.add_argument(
        "--no-gpu-direct",
        action="store_true",
        help="Stage MPI exchanges through host memory instead of GPU-aware MPI",
    )
    parser.add_argument(
        "--launcher",
        default=DEFAULT_LAUNCHER,
        help="Launcher of multi-rank runs, with {ranks} and {threads} substituted "
        "(default: Open MPI's mpirun)",
    )
    parser.add_argument("--save-json", default="", help="Optional path to dump raw JSON results")
    args = parser.parse_args()

    extra_args = []
    if args.gpu:
        extra_args.append("--gpu")
    if args.no_gpu_direct:
        extra_args.append("--no-gpu-direct")
    if args.flush:
        extra_args.append("--flush")

    title_extra = []
    if args.batch_size != 1:
        title_extra.append(f"batch size {args.batch_size}")
    if args.gpu:
        title_extra.append("GPU")
    if args.ranks > 1:
        title_extra.append(f"{args.ranks} MPI ranks")
    if not args.gpu:
        title_extra.append(f"{args.threads} thread{'s' if args.threads != 1 else ''}")
    if args.flush:
        title_extra.append("cache flush")

    print(
        f"### {args.type.upper()} {args.precision} ({', '.join(title_extra)})\n",
        flush=True,
    )
    print(
        "| Case | Grid | Fill | Bwd (ms) | Bwd min (ms) | Fwd (ms) | Fwd min (ms) | "
        "Setup (ms) | Roundtrip err | Check |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")

    all_rows = []
    any_failed = False

    for case in args.cases:
        if args.type == "r2c" and case.endswith("-k"):
            continue
        r = run_one(
            args.binary,
            case,
            args.type,
            args.precision,
            args.batch_size,
            args.threads,
            args.ranks,
            args.warmup,
            args.iters,
            extra_args,
            args.launcher,
        )
        ok, msg = check_roundtrip(r, args.precision)
        if not ok:
            any_failed = True

        row = dict(r)
        row["check"] = msg
        all_rows.append(row)

        print(
            f"| {case} | {r['grid']} | {r['fill_pct']:.1f}% "
            f"| {fmt_ms(r['bwd_median_ms'])} "
            f"| {fmt_ms(r['bwd_min_ms'])} "
            f"| {fmt_ms(r['fwd_median_ms'])} "
            f"| {fmt_ms(r['fwd_min_ms'])} "
            f"| {fmt_ms(r['setup_ms'])} "
            f"| {r['roundtrip_err']:.2e} "
            f"| {'OK' if ok else 'FAIL: ' + msg} |",
            flush=True,
        )

    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(all_rows, f, indent=2)

    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(main())
