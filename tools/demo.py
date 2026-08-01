#!/usr/bin/env python3
"""Run a short real CoSTM experiment or print an existing native result."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from costm.reporting import ReportError, format_native_report, load_native_report  # noqa: E402
from costm.online.mps import IsolatedMpsDaemon, OnlineMpsError  # noqa: E402


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        help="print an existing result directory (or summary.json) without running a GPU",
    )
    parser.add_argument("--n", type=int, choices=(3, 5, 7), default=3)
    parser.add_argument("--duration-seconds", type=float, default=5.0)
    parser.add_argument("--rps", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/costm-native")
    parser.add_argument(
        "--artifact-root", type=Path, default=ROOT / "data/local/v100/artifacts"
    )
    parser.add_argument(
        "--profile-root", type=Path, default=ROOT / "data/local/v100/profiles"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/demo")
    parser.add_argument(
        "--ddl-aware",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable CoSTM deadline-aware automatic HP selection (default: enabled)",
    )
    return parser.parse_args(argv)


def _positive(value: float, name: str) -> None:
    if value <= 0.0:
        raise ReportError(f"{name} must be positive")


def _run(args: argparse.Namespace) -> Path:
    _positive(args.duration_seconds, "duration")
    _positive(args.rps, "RPS")
    output = args.output.expanduser().resolve(strict=False)
    if output.exists():
        raise ReportError(f"demo output already exists: {output}")
    output.mkdir(parents=True)
    arrival = output / "arrival.csv"
    run_dir = output / "run"
    generate = (
        sys.executable,
        str(ROOT / "tools/generate_single_node_arrivals.py"),
        "--n",
        str(args.n),
        "--rps",
        str(args.rps),
        "--duration-seconds",
        str(args.duration_seconds),
        "--distribution",
        "poisson",
        "--seed",
        str(args.seed),
        "--output",
        str(arrival),
    )
    execute = [
        sys.executable,
        str(ROOT / "tools/run_single_node.py"),
        "--n",
        str(args.n),
        "--binary",
        str(args.binary),
        "--arrival",
        str(arrival),
        "--artifact-root",
        str(args.artifact_root),
        "--profile-root",
        str(args.profile_root),
        "--result-dir",
        str(run_dir),
        "--device",
        "0",
    ]
    if args.ddl_aware:
        execute.append("--ddl-aware")
    completed = subprocess.run(
        generate, cwd=ROOT, capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise ReportError(
            f"demo command failed with status {completed.returncode}: "
            f"{generate[1]}{': ' + detail if detail else ''}"
        )
    daemon = IsolatedMpsDaemon(args.device, output / "mps_evidence")
    daemon.start()
    try:
        environment = dict(os.environ)
        environment.update(daemon.worker_environment)
        completed = subprocess.run(
            tuple(execute),
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise ReportError(
                f"demo command failed with status {completed.returncode}: "
                f"{execute[1]}{': ' + detail if detail else ''}"
            )
    finally:
        daemon.stop()
    return run_dir


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        result = args.summary if args.summary is not None else _run(args)
        report = load_native_report(result)
        print("\nCoSTM native inference summary")
        print(format_native_report(report))
        print(f"Evidence: {report.result_dir}")
        return 0
    except (OSError, OnlineMpsError, ReportError, subprocess.SubprocessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
