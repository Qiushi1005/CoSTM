#!/usr/bin/env python3
"""Run the frozen four-algorithm online load comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.edge import (  # noqa: E402
    apply_preset,
    build_resource_plan,
    generate_workload,
    get_preset,
    load_capacity_catalog,
    load_edge_contract,
    load_interference_catalog,
    load_placement,
    load_workload,
    simulate_edge,
    write_edge_evidence,
    write_workload,
)
from costm.online import OnlineRunOptions, run_online_native  # noqa: E402


TIERS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
ALGORITHMS = ("costm", "jellyfish", "jsas", "inss")
PRESETS = {
    "costm": "costm",
    "jellyfish": "jellyfish_adapted",
    "jsas": "jsas_mtmgs_adapted",
    "inss": "inss_adapted",
}
REAL_ORDER = (
    (0.1, "costm"),
    (0.1, "jellyfish"),
    (0.1, "jsas"),
    (0.2, "jellyfish"),
    (0.2, "jsas"),
    (0.2, "costm"),
    (0.4, "jsas"),
    (0.4, "costm"),
    (0.4, "jellyfish"),
    (0.6, "costm"),
    (0.6, "jsas"),
    (0.6, "jellyfish"),
    (0.8, "jellyfish"),
    (0.8, "jsas"),
    (0.8, "costm"),
    (1.0, "jellyfish"),
    (1.0, "costm"),
    (1.0, "jsas"),
)


class LoadSweepError(RuntimeError):
    """Raised when frozen inputs or immutable results differ."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tier_name(tier: float) -> str:
    return f"rho_{tier:.3f}".replace(".", "p")


def _load_json(path: Path) -> Mapping[str, object]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise LoadSweepError(f"invalid JSON {path}: {error}") from error
    if not isinstance(document, Mapping):
        raise LoadSweepError(f"JSON root must be an object: {path}")
    return document


def _write_json(path: Path, document: object) -> Path:
    encoded = json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise LoadSweepError(f"existing frozen evidence differs: {path}")
        return path
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(path)
    return path


def _workload_paths(suite: Path, tier: float) -> tuple[Path, Path]:
    arrival = suite / f"{_tier_name(tier)}.csv"
    return arrival, arrival.with_suffix(arrival.suffix + ".json")


def prepare_workloads(suite: Path, result_root: Path) -> Mapping[float, Path]:
    contract_path = (suite / "edge_contract.json").resolve(strict=True)
    contract = load_edge_contract(contract_path)
    capacity = load_capacity_catalog(contract.catalogs.capacity, contract)
    rows = []
    result: dict[float, Path] = {}
    for tier in TIERS:
        arrival, metadata = _workload_paths(suite, tier)
        if arrival.exists() != metadata.exists():
            raise LoadSweepError(f"partial workload evidence for {_tier_name(tier)}")
        if not arrival.exists():
            workload = generate_workload(contract, capacity, tier)
            write_workload(arrival, contract, capacity, workload)
        selected = arrival.resolve(strict=True)
        selected_metadata = metadata.resolve(strict=True)
        requests = load_workload(selected, contract)
        document = _load_json(selected_metadata)
        if (
            float(document.get("target_rho", -1.0)) != tier
            or int(document.get("seed", -1)) != contract.workload.seed
            or float(document.get("duration_seconds", -1.0))
            != contract.workload.duration_seconds
            or int(document.get("requests", -1)) != len(requests)
            or document.get("arrival_sha256") != _sha256(selected)
        ):
            raise LoadSweepError(f"workload metadata differs for {_tier_name(tier)}")
        result[tier] = selected
        rows.append(
            {
                "rho": tier,
                "requests": len(requests),
                "arrival": os.fspath(selected),
                "arrival_sha256": _sha256(selected),
                "metadata": os.fspath(selected_metadata),
                "metadata_sha256": _sha256(selected_metadata),
            }
        )
    _write_json(
        result_root / "frozen_inputs.json",
        {
            "schema_version": 1,
            "kind": "costm_four_algorithm_load_sweep_inputs",
            "contract": {
                "path": os.fspath(contract_path),
                "sha256": _sha256(contract_path),
            },
            "capacity": {
                "path": os.fspath(capacity.path),
                "sha256": _sha256(capacity.path),
            },
            "seed": contract.workload.seed,
            "duration_seconds": contract.workload.duration_seconds,
            "tiers": rows,
        },
    )
    return result


def _placement_path(
    algorithm: str,
    tier: float,
    suite: Path,
    result_root: Path,
    base_contract,
    capacity,
    interference,
) -> Path:
    if algorithm == "costm":
        return (suite / "placement.json").resolve(strict=True)
    if algorithm in {"jellyfish", "jsas"}:
        return (suite / "placement_load_only.json").resolve(strict=True)
    return (suite / "placement_load_only.json").resolve(strict=True)


def _preserve_failed(result_directory: Path) -> Path | None:
    if not result_directory.exists() or not any(result_directory.iterdir()):
        return None
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    target = (
        result_directory.parents[1]
        / "failures"
        / result_directory.parent.name
        / f"{result_directory.name}_{stamp}"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = 1
    while target.exists():
        target = target.with_name(f"{target.name}_{suffix}")
        suffix += 1
    shutil.move(os.fspath(result_directory), os.fspath(target))
    return target


def _completed_cell(
    result_directory: Path,
    preset: str,
    workload_sha: str,
    *,
    simulation: bool,
) -> bool:
    summary_path = result_directory / "summary.json"
    manifest_path = result_directory / "manifest.json"
    if not summary_path.is_file() or not manifest_path.is_file():
        return False
    manifest = _load_json(manifest_path)
    inputs = manifest.get("inputs")
    metadata = manifest.get("run_metadata")
    preset_document = (
        metadata.get("preset")
        if simulation and isinstance(metadata, Mapping)
        else manifest.get("preset")
    )
    return bool(
        isinstance(inputs, Mapping)
        and isinstance(inputs.get("workload"), Mapping)
        and inputs["workload"].get("sha256") == workload_sha
        and isinstance(preset_document, Mapping)
        and preset_document.get("name") == preset
    )


def run_cell(
    *,
    algorithm: str,
    tier: float,
    suite: Path,
    result_root: Path,
    worker_binary: Path | None,
    warmup: int,
    resume: bool,
) -> Path:
    contract_path = (suite / "edge_contract.json").resolve(strict=True)
    base_contract = load_edge_contract(contract_path)
    capacity = load_capacity_catalog(base_contract.catalogs.capacity, base_contract)
    interference = load_interference_catalog(
        base_contract.catalogs.interference, base_contract
    )
    workload_path, _ = _workload_paths(suite, tier)
    workload_path = workload_path.resolve(strict=True)
    requests = load_workload(workload_path, base_contract)
    placement_path = _placement_path(
        algorithm,
        tier,
        suite,
        result_root,
        base_contract,
        capacity,
        interference,
    )
    preset_name = PRESETS[algorithm]
    result_directory = result_root / algorithm / _tier_name(tier)
    if result_directory.exists():
        complete = _completed_cell(
            result_directory,
            preset_name,
            _sha256(workload_path),
            simulation=algorithm == "inss",
        )
        if resume and complete:
            return result_directory / "summary.json"
        if not resume:
            raise LoadSweepError(f"result already exists: {result_directory}")
        preserved = _preserve_failed(result_directory)
        if preserved is None:
            result_directory.rmdir()
    if algorithm != "inss":
        if worker_binary is None:
            raise LoadSweepError("native algorithms require --worker-binary")
        binary = worker_binary.expanduser().resolve(strict=True)
        placement = load_placement(placement_path, base_contract)
        run_online_native(
            base_contract,
            capacity,
            interference,
            placement,
            requests,
            binary,
            result_directory,
            OnlineRunOptions(
                preset=preset_name,
                warmup_requests=warmup,
                placement_path=placement_path,
                workload_path=workload_path,
            ),
        )
    else:
        preset = get_preset(preset_name)
        contract = apply_preset(base_contract, preset)
        placement = load_placement(placement_path, contract)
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
        write_edge_evidence(
            contract,
            result,
            result_directory,
            duration_seconds=contract.workload.duration_seconds,
            wall_time_seconds=time.perf_counter() - started,
            inputs={
                "contract": contract_path,
                "capacity": capacity.path,
                "interference": interference.path,
                "placement": placement_path,
                "workload": workload_path,
            },
            run_metadata={
                "algorithm": "InSS-style reimplemented",
                "evidence_type": "trace-driven causal simulation",
                "preset": preset.document(),
                "resource_plan": resource_plan.document(),
                "target_rho": tier,
                "execution_truth_interference": "directional",
                "scheduler_interference_view": preset.interference,
            },
        )
    return result_directory / "summary.json"


def _matrix(algorithm: str | None, tier: float | None) -> tuple[tuple[float, str], ...]:
    if algorithm is not None and tier is not None:
        return ((tier, algorithm),)
    if algorithm is not None:
        return tuple((value, algorithm) for value in TIERS)
    if tier is not None:
        return tuple(
            (value, name)
            for value, name in (*REAL_ORDER, *((item, "inss") for item in TIERS))
            if value == tier
        )
    return (*REAL_ORDER, *((item, "inss") for item in TIERS))


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", required=True, type=Path)
    parser.add_argument("--result-root", required=True, type=Path)
    parser.add_argument("--worker-binary", type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--algorithm", choices=ALGORITHMS)
    parser.add_argument("--rho", type=float, choices=TIERS)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        suite = args.suite_root.expanduser().resolve(strict=True)
        result_root = args.result_root.expanduser().resolve(strict=False)
        result_root.mkdir(parents=True, exist_ok=True)
        prepare_workloads(suite, result_root)
        if args.prepare_only:
            print(result_root / "frozen_inputs.json")
            return 0
        matrix = _matrix(args.algorithm, args.rho)
        binary = (
            None
            if args.worker_binary is None
            else args.worker_binary.expanduser().resolve(strict=True)
        )
        _write_json(
            result_root / "experiment_protocol.json",
            {
                "schema_version": 1,
                "kind": "costm_four_algorithm_load_sweep_protocol",
                "source_commit": args.source_commit,
                "tiers": list(TIERS),
                "algorithms": {
                    "costm": "measured 8x RTX 4090 online GPU",
                    "jellyfish": "measured 8x RTX 4090 online GPU",
                    "jsas": "measured 8x RTX 4090 online GPU",
                    "inss": "trace-driven causal simulation",
                },
                "native_run_order": [
                    {"rho": tier, "algorithm": algorithm}
                    for tier, algorithm in REAL_ORDER
                ],
                "warmup_requests_per_resident_model": args.warmup,
                "worker_binary": (
                    None
                    if binary is None
                    else {"path": os.fspath(binary), "sha256": _sha256(binary)}
                ),
            },
        )
        for index, (tier, algorithm) in enumerate(matrix, start=1):
            print(
                f"[{index}/{len(matrix)}] START {algorithm} {_tier_name(tier)}",
                flush=True,
            )
            summary = run_cell(
                algorithm=algorithm,
                tier=tier,
                suite=suite,
                result_root=result_root,
                worker_binary=binary,
                warmup=args.warmup,
                resume=args.resume,
            )
            print(
                f"[{index}/{len(matrix)}] DONE  {algorithm} {_tier_name(tier)} {summary}",
                flush=True,
            )
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
