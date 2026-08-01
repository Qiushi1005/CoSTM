#!/usr/bin/env python3
"""Run one causal CoSTM edge workload and persist complete evidence."""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys
import time
from typing import Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.edge import (  # noqa: E402
    load_capacity_catalog,
    load_edge_contract,
    load_interference_catalog,
    load_placement,
    load_workload,
    simulate_edge,
    write_edge_evidence,
)
from costm.edge.policies import POLICY_REGISTRIES  # noqa: E402


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--placement", required=True, type=Path)
    parser.add_argument("--result-dir", required=True, type=Path)
    parser.add_argument(
        "--policy",
        action="append",
        default=[],
        metavar="FAMILY=NAME",
        help="Override one independent runtime policy for an ablation.",
    )
    return parser.parse_args(argv)


def _overrides(contract, values: Sequence[str]):
    selected: dict[str, str] = {}
    for value in values:
        if value.count("=") != 1:
            raise ValueError(f"invalid policy override: {value}")
        family, name = value.split("=", 1)
        if family == "placement":
            raise ValueError("placement ablations require a regenerated placement file")
        if family not in POLICY_REGISTRIES or name not in POLICY_REGISTRIES[family]:
            raise ValueError(f"unknown policy override: {value}")
        if family in selected:
            raise ValueError(f"duplicate policy override: {family}")
        selected[family] = name
    if not selected:
        return contract
    policies = replace(contract.policies, **selected)
    state = (
        replace(contract.state, policy=selected["state"])
        if "state" in selected
        else contract.state
    )
    return replace(contract, policies=policies, state=state)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        contract = _overrides(load_edge_contract(args.contract), args.policy)
        capacity = load_capacity_catalog(contract.catalogs.capacity, contract)
        interference = load_interference_catalog(contract.catalogs.interference, contract)
        placement = load_placement(args.placement, contract)
        workload_path = args.workload.expanduser().resolve(strict=True)
        requests = load_workload(workload_path, contract)
        started = time.perf_counter()
        result = simulate_edge(contract, capacity, interference, placement, requests)
        wall_time = time.perf_counter() - started
        inputs = {
            "contract": contract.path,
            "capacity": capacity.path,
            "interference": interference.path,
            "placement": args.placement,
            "workload": workload_path,
        }
        metadata = workload_path.with_suffix(workload_path.suffix + ".json")
        if metadata.is_file():
            inputs["workload_metadata"] = metadata
        outputs = write_edge_evidence(
            contract,
            result,
            args.result_dir,
            duration_seconds=contract.workload.duration_seconds,
            wall_time_seconds=wall_time,
            inputs=inputs,
        )
        print(os.fspath(next(path for path in outputs if path.name == "summary.json")))
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
