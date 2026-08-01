#!/usr/bin/env python3
"""Run the seven unique cooperative-baseline and 2x2 edge configurations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.edge import (  # noqa: E402
    UNIQUE_PRESETS,
    apply_preset,
    build_resource_plan,
    get_preset,
    load_capacity_catalog,
    load_edge_contract,
    load_interference_catalog,
    load_placement,
    load_workload,
    placement_document,
    plan_placement,
    simulate_edge,
    write_edge_evidence,
)


class EdgeComparisonError(RuntimeError):
    """Raised when the fixed-input comparison matrix is incomplete."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> Mapping[str, object]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise EdgeComparisonError(f"invalid JSON {path}: {error}") from error
    if not isinstance(document, Mapping):
        raise EdgeComparisonError(f"JSON root must be an object: {path}")
    return document


def _write_json(path: Path, document: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise EdgeComparisonError(f"existing evidence differs: {path}")
        return path
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(path)
    return path


def _tier_name(tier: float) -> str:
    return f"rho_{tier:.3f}".replace(".", "p")


def _validate_frozen_tier(suite: Path, tier: float) -> Path:
    workload = suite / f"{_tier_name(tier)}.csv"
    metadata = workload.with_suffix(workload.suffix + ".json")
    if not workload.is_file() or not metadata.is_file():
        raise EdgeComparisonError(f"frozen workload is missing for rho={tier}")
    document = _json(metadata)
    if (
        document.get("kind") != "costm_edge_poisson_workload"
        or float(document.get("target_rho", -1.0)) != tier
        or document.get("arrival_sha256") != _sha256(workload)
    ):
        raise EdgeComparisonError(f"frozen workload metadata differs for rho={tier}")
    return workload.resolve(strict=True)


def _demand_rates(path: Path) -> dict[tuple[str, str], float]:
    document = _json(path)
    if document.get("kind") != "costm_edge_placement_demand":
        raise EdgeComparisonError("demand matrix identity differs")
    raw = document.get("target_rates_rps")
    if not isinstance(raw, Mapping):
        raise EdgeComparisonError("demand matrix lacks target rates")
    result = {}
    for key, value in raw.items():
        node_id, separator, model_id = str(key).partition(":")
        if separator != ":" or not node_id or not model_id:
            raise EdgeComparisonError(f"invalid demand key: {key}")
        result[(node_id, model_id)] = float(value)
    return result


def _placement_path(
    suite_root: Path,
    result_root: Path,
    base_contract,
    contract,
    capacity,
    interference,
    preset_name: str,
) -> Path:
    preset = get_preset(preset_name)
    if preset.placement == "load_only":
        return (suite_root / "placement_load_only.json").resolve(strict=True)
    if preset_name == "costm":
        return (suite_root / "placement.json").resolve(strict=True)
    demand = _demand_rates((suite_root / "demand_matrix.json").resolve(strict=True))
    plan = plan_placement(
        contract,
        capacity,
        interference,
        policy="interference_aware",
        demand_rates=demand,
        interference_policy=preset.interference,
    )
    path = result_root / "placements" / f"{preset_name}.json"
    return _write_json(path, placement_document(base_contract, plan))


def _summary_row(path: Path, preset_name: str, tier: float) -> Mapping[str, object]:
    summary = _json(path)
    overall = summary.get("overall")
    if not isinstance(overall, Mapping):
        raise EdgeComparisonError(f"summary lacks overall metrics: {path}")
    latency = overall.get("latency")
    if not isinstance(latency, Mapping):
        raise EdgeComparisonError(f"summary lacks latency metrics: {path}")
    return {
        "preset": preset_name,
        "rho": tier,
        "offered": overall["offered"],
        "completed": overall["completed"],
        "offered_slo_attainment": overall["offered_slo_attainment"],
        "mean_ms": latency["mean_ms"],
        "p50_ms": latency["p50_ms"],
        "p95_ms": latency["p95_ms"],
        "p99_ms": latency["p99_ms"],
    }


def run_suite(
    *,
    suite_root: Path,
    result_root: Path,
    presets: Sequence[str],
    tiers: Sequence[float],
    resume: bool,
) -> Path:
    suite = suite_root.expanduser().resolve(strict=True)
    output = result_root.expanduser().resolve(strict=False)
    output.mkdir(parents=True, exist_ok=True)
    contract_path = (suite / "edge_contract.json").resolve(strict=True)
    base_contract = load_edge_contract(contract_path)
    capacity = load_capacity_catalog(base_contract.catalogs.capacity, base_contract)
    interference = load_interference_catalog(
        base_contract.catalogs.interference, base_contract
    )
    workload_paths = {tier: _validate_frozen_tier(suite, tier) for tier in tiers}
    if len(set(presets)) != len(presets):
        raise EdgeComparisonError("preset list contains duplicates")
    rows = []
    workload_hashes: dict[str, str] = {}
    total = len(presets) * len(tiers)
    completed = 0
    for preset_name in presets:
        preset = get_preset(preset_name)
        contract = apply_preset(base_contract, preset)
        placement_path = _placement_path(
            suite,
            output,
            base_contract,
            contract,
            capacity,
            interference,
            preset_name,
        )
        placement = load_placement(placement_path, contract)
        for tier in tiers:
            tier_name = _tier_name(tier)
            workload_path = workload_paths[tier]
            workload_hashes[tier_name] = _sha256(workload_path)
            requests = load_workload(workload_path, contract)
            result_dir = output / preset_name / tier_name
            summary_path = result_dir / "summary.json"
            if result_dir.exists():
                if not resume or not summary_path.is_file():
                    raise EdgeComparisonError(
                        f"result exists without a resumable completed cell: {result_dir}"
                    )
            else:
                resource_plan = build_resource_plan(
                    contract,
                    capacity,
                    interference,
                    placement,
                    requests,
                    preset.quota_mode,
                )
                started = time.perf_counter()
                result = simulate_edge(
                    contract,
                    capacity,
                    interference,
                    placement,
                    requests,
                    resource_plan,
                )
                wall_time = time.perf_counter() - started
                inputs = {
                    "contract": contract_path,
                    "capacity": capacity.path,
                    "interference": interference.path,
                    "placement": placement_path,
                    "workload": workload_path,
                }
                metadata_path = workload_path.with_suffix(workload_path.suffix + ".json")
                if metadata_path.is_file():
                    inputs["workload_metadata"] = metadata_path
                write_edge_evidence(
                    contract,
                    result,
                    result_dir,
                    duration_seconds=contract.workload.duration_seconds,
                    wall_time_seconds=wall_time,
                    inputs=inputs,
                    run_metadata={
                        "preset": preset.document(),
                        "resource_plan": resource_plan.document(),
                        "target_rho": tier,
                    },
                )
            rows.append(_summary_row(summary_path, preset_name, tier))
            completed += 1
            print(
                f"[{completed}/{total}] {preset_name} {tier_name} -> {summary_path}",
                flush=True,
            )
    manifest = {
        "schema_version": 1,
        "kind": "costm_edge_baseline_2x2_suite",
        "contract": {"path": os.fspath(contract_path), "sha256": _sha256(contract_path)},
        "presets": [get_preset(name).document() for name in presets],
        "tiers": list(tiers),
        "workload_sha256": workload_hashes,
        "runs": rows,
    }
    return _write_json(output / "suite_manifest.json", manifest)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", required=True, type=Path)
    parser.add_argument("--result-root", required=True, type=Path)
    parser.add_argument(
        "--preset",
        action="append",
        choices=tuple(UNIQUE_PRESETS),
        help="run only selected preset; repeat for more than one",
    )
    parser.add_argument("--tier", action="append", type=float)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        manifest = run_suite(
            suite_root=args.suite_root,
            result_root=args.result_root,
            presets=tuple(args.preset or UNIQUE_PRESETS),
            tiers=tuple(args.tier or (0.4, 0.6, 0.8, 1.0, 1.2)),
            resume=args.resume,
        )
        print(os.fspath(manifest))
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
