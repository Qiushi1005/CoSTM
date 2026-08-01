#!/usr/bin/env python3
"""Plan replicas and generate five capacity-normalized 60-second edge traces."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
from typing import Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.edge import (  # noqa: E402
    demand_rates,
    generate_workload,
    load_capacity_catalog,
    load_edge_contract,
    load_interference_catalog,
    load_placement,
    placement_document,
    plan_placement,
    write_workload,
)
from costm.edge.profiles import write_json  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tier_name(value: float) -> str:
    return f"rho_{value:.3f}".replace(".", "p")


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--placement", type=Path)
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        contract = load_edge_contract(args.contract)
        capacity = load_capacity_catalog(contract.catalogs.capacity, contract)
        interference = load_interference_catalog(contract.catalogs.interference, contract)
        output_dir = args.output_dir.expanduser().resolve(strict=False)
        output_dir.mkdir(parents=True, exist_ok=True)
        if args.placement is None:
            placement = plan_placement(
                contract,
                capacity,
                interference,
                demand_rates=demand_rates(contract, capacity),
            )
            placement_path = write_json(
                output_dir / "placement.json",
                placement_document(contract, placement),
                replace=args.replace,
            )
        else:
            placement_path = args.placement.expanduser().resolve(strict=True)
            placement = load_placement(placement_path, contract)
        outputs = []
        for tier in contract.workload.load_tiers:
            workload = generate_workload(contract, capacity, tier)
            csv_path, metadata_path = write_workload(
                output_dir / f"{_tier_name(tier)}.csv",
                contract,
                capacity,
                workload,
                replace=args.replace,
            )
            outputs.append(
                {
                    "target_rho": tier,
                    "realized_rho": workload.realized_rho,
                    "requests": len(workload.requests),
                    "arrival": csv_path.name,
                    "arrival_sha256": _sha256(csv_path),
                    "metadata": metadata_path.name,
                    "metadata_sha256": _sha256(metadata_path),
                }
            )
        manifest = write_json(
            output_dir / "manifest.json",
            {
                "schema_version": 1,
                "kind": "costm_edge_workload_suite",
                "experiment_id": contract.experiment_id,
                "duration_seconds": contract.workload.duration_seconds,
                "placement": placement_path.name,
                "placement_sha256": _sha256(placement_path),
                "tiers": outputs,
            },
            replace=args.replace,
        )
        print(os.fspath(manifest))
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
