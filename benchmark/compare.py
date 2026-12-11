#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause

"""Compare SpFFT v2 against legacy SpFFT (v1) across cases selected from ../spfft_test."""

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


def check_agreement(r1: dict, r2: dict, precision: str) -> tuple[bool, str]:
    tol = 1e-4 if precision == "float" else 1e-11
    rt_tol = 1e-5 if precision == "float" else 1e-12

    if r1["roundtrip_err"] > rt_tol:
        return False, f"v1 roundtrip err {r1['roundtrip_err']:.2e} > {rt_tol:.0e}"
    if r2["roundtrip_err"] > rt_tol:
        return False, f"v2 roundtrip err {r2['roundtrip_err']:.2e} > {rt_tol:.0e}"

    for key, scale_key in [
        ("bwd_norm", "bwd_norm"),
        ("bwd_wre", "bwd_norm"),
        ("bwd_wim", "bwd_norm"),
        ("fwd_norm", "fwd_norm"),
        ("fwd_wre", "fwd_norm"),
        ("fwd_wim", "fwd_norm"),
    ]:
        denom = max(1.0, abs(r1[scale_key]))
        diff = abs(r1[key] - r2[key]) / denom
        if diff > tol or math.isnan(diff):
            return False, f"{key} mismatch: v1={r1[key]:.6e} v2={r2[key]:.6e} (rel {diff:.2e})"
    return True, "ok"


def fmt_ms(v: float) -> str:
    if v >= 100.0:
        return f"{v:.1f}"
    if v >= 10.0:
        return f"{v:.2f}"
    return f"{v:.3f}"


def fmt_speedup(v1: float, v2: float) -> str:
    if v2 <= 0.0:
        return "n/a"
    return f"{v1 / v2:.2f}x"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-bin", required=True, help="Path to bench_spfft_v1")
    parser.add_argument("--v2-bin", required=True, help="Path to bench_spfft_v2")
    parser.add_argument(
        "--cases",
        nargs="+",
        default=DEFAULT_CASES,
        help="Named cases to run",
    )
    parser.add_argument("-t", "--type", choices=["c2c", "r2c"], default="c2c")
    parser.add_argument("-P", "--precision", choices=["double", "float"], default="double")
    parser.add_argument("-T", "--threads", type=int, default=1)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("-w", "--warmup", type=int, default=2)
    parser.add_argument("-n", "--iters", type=int, default=10)
    parser.add_argument("--flush", action="store_true")
    parser.add_argument("--gpu", action="store_true", help="Run on GPU with device buffers")
    parser.add_argument("--gpu-direct", action="store_true", help="Enable GPU-aware MPI (v2)")
    parser.add_argument(
        "--fft",
        choices=["auto", "vkfft", "cufft"],
        default="auto",
        help="GPU FFT backend of v2",
    )
    parser.add_argument(
        "--launcher",
        default=DEFAULT_LAUNCHER,
        help="Launcher of multi-rank runs, with {ranks} and {threads} substituted "
        "(default: Open MPI's mpirun)",
    )
    parser.add_argument(
        "--include-pool",
        action="store_true",
        help="Also run spfft_v2 with --pool (pooled Allocator)",
    )
    parser.add_argument("--pool-only", action="store_true", help="Run spfft_v2 with --pool only")
    parser.add_argument("--exchange", default="default", help="SpFFT v1 MPI exchange type")
    parser.add_argument("--save-json", default="", help="Optional path to dump raw JSON results")
    args = parser.parse_args()

    common_v1 = ["--exchange", args.exchange]
    common_v2 = []
    if args.gpu:
        common_v1.append("--gpu")
        common_v2.append("--gpu")
    if args.gpu_direct:
        common_v2.append("--gpu-direct")
    if args.gpu:
        common_v2.extend(["--fft", args.fft])
    if args.flush:
        common_v1.append("--flush")
        common_v2.append("--flush")

    show_pool = args.include_pool and not args.pool_only
    if args.pool_only:
        common_v2.append("--pool")

    title_extra = []
    if args.gpu:
        title_extra.append("GPU")
    if args.ranks > 1:
        title_extra.append(f"{args.ranks} MPI ranks")
    if not args.gpu:
        title_extra.append(f"{args.threads} thread{'s' if args.threads != 1 else ''}")
    if args.flush:
        title_extra.append("cache flush")
    if args.pool_only:
        title_extra.append("v2 pooled")

    print(
        f"### {args.type.upper()} {args.precision} ({', '.join(title_extra)})\n",
        flush=True,
    )

    if show_pool:
        print(
            "| Case | Grid | Fill | Bwd v1 (ms) | Bwd v2 (ms) | Bwd v2-pool (ms) | "
            "Fwd v1 (ms) | Fwd v2 (ms) | Fwd v2-pool (ms) | Check |"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    else:
        v2_label = "v2-pool" if args.pool_only else "v2"
        print(
            f"| Case | Grid | Fill | Bwd v1 (ms) | Bwd {v2_label} (ms) | "
            f"Fwd v1 (ms) | Fwd {v2_label} (ms) | Setup v1/v2 (ms) | Check |"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|---|")

    all_rows = []
    any_failed = False

    for case in args.cases:
        if args.type == "r2c" and case.endswith("-k"):
            continue
        r1 = run_one(
            args.v1_bin,
            case,
            args.type,
            args.precision,
            args.threads,
            args.ranks,
            args.warmup,
            args.iters,
            common_v1,
            args.launcher,
        )
        r2 = run_one(
            args.v2_bin,
            case,
            args.type,
            args.precision,
            args.threads,
            args.ranks,
            args.warmup,
            args.iters,
            common_v2,
            args.launcher,
        )
        ok, msg = check_agreement(r1, r2, args.precision)
        if not ok:
            any_failed = True

        row = {"case": case, "v1": r1, "v2": r2, "check": msg}

        if show_pool:
            r2p = run_one(
                args.v2_bin,
                case,
                args.type,
                args.precision,
                args.threads,
                args.ranks,
                args.warmup,
                args.iters,
                common_v2 + ["--pool"],
                args.launcher,
            )
            okp, msgp = check_agreement(r1, r2p, args.precision)
            if not okp:
                any_failed = True
                ok = False
                msg = f"{msg}; pool: {msgp}"
            row["v2_pool"] = r2p
            print(
                f"| {case} | {r1['grid']} | {r1['fill_pct']:.1f}% "
                f"| {fmt_ms(r1['bwd_median_ms'])} "
                f"| {fmt_ms(r2['bwd_median_ms'])} ({fmt_speedup(r1['bwd_median_ms'], r2['bwd_median_ms'])}) "
                f"| {fmt_ms(r2p['bwd_median_ms'])} ({fmt_speedup(r1['bwd_median_ms'], r2p['bwd_median_ms'])}) "
                f"| {fmt_ms(r1['fwd_median_ms'])} "
                f"| {fmt_ms(r2['fwd_median_ms'])} ({fmt_speedup(r1['fwd_median_ms'], r2['fwd_median_ms'])}) "
                f"| {fmt_ms(r2p['fwd_median_ms'])} ({fmt_speedup(r1['fwd_median_ms'], r2p['fwd_median_ms'])}) "
                f"| {'OK' if ok else 'FAIL: ' + msg} |",
                flush=True,
            )
        else:
            print(
                f"| {case} | {r1['grid']} | {r1['fill_pct']:.1f}% "
                f"| {fmt_ms(r1['bwd_median_ms'])} "
                f"| {fmt_ms(r2['bwd_median_ms'])} ({fmt_speedup(r1['bwd_median_ms'], r2['bwd_median_ms'])}) "
                f"| {fmt_ms(r1['fwd_median_ms'])} "
                f"| {fmt_ms(r2['fwd_median_ms'])} ({fmt_speedup(r1['fwd_median_ms'], r2['fwd_median_ms'])}) "
                f"| {fmt_ms(r1['setup_ms'])} / {fmt_ms(r2['setup_ms'])} "
                f"| {'OK' if ok else 'FAIL: ' + msg} |",
                flush=True,
            )
        all_rows.append(row)

    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(all_rows, f, indent=2)

    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(main())
