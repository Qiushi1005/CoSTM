#!/usr/bin/env python3
"""Prepare or execute an eight-GPU native replay of simulated edge batches."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
from typing import Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.edge import (  # noqa: E402
    NativeReplayOptions,
    load_edge_contract,
    load_placement,
    prepare_native_replay,
    run_native_replay,
)
from costm.edge.evidence import BATCH_FIELDS, REQUEST_FIELDS  # noqa: E402


def _batches(path: Path) -> tuple[Mapping[str, object], ...]:
    selected = path.expanduser().resolve(strict=True)
    with selected.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != BATCH_FIELDS:
            raise ValueError("batch evidence columns differ")
        return tuple(reader)


def _requests(path: Path) -> tuple[Mapping[str, object], ...]:
    selected = path.expanduser().resolve(strict=True)
    with selected.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != REQUEST_FIELDS:
            raise ValueError("request evidence columns differ")
        return tuple(reader)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--placement", required=True, type=Path)
    parser.add_argument("--batch-events", required=True, type=Path)
    parser.add_argument("--request-events", type=Path)
    parser.add_argument("--native-binary", required=True, type=Path)
    parser.add_argument("--result-dir", required=True, type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    parser.add_argument("--plan-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        contract = load_edge_contract(args.contract)
        placement = load_placement(args.placement, contract)
        plan = prepare_native_replay(
            contract,
            placement,
            _batches(args.batch_events),
            args.result_dir,
            args.native_binary,
            options=NativeReplayOptions(timeout_seconds=args.timeout_seconds),
        )
        if args.plan_only:
            output = plan.manifest
        else:
            if args.request_events is None:
                raise ValueError("--request-events is required for native execution")
            output = run_native_replay(plan, _requests(args.request_events))
        print(os.fspath(output))
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
