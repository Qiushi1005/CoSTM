#!/usr/bin/env python3
"""Prepare the persistent 8x4090 CoSTM edge contract and workload suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.native.catalog import load_catalog  # noqa: E402
from costm.edge import (  # noqa: E402
    capacity_document,
    demand_document,
    demand_rates,
    generate_workload,
    load_capacity_catalog,
    load_edge_contract,
    load_interference_catalog,
    load_measured_interference_csv,
    modeled_interference_document,
    placement_document,
    plan_placement,
    profile_points,
    select_model_contexts,
    write_workload,
)
from costm.edge.profiles import write_json  # noqa: E402
from costm.edge.scenarios import (  # noqa: E402
    DEFAULT_INGRESS_CV,
    DEFAULT_NETWORK_TOTAL_MS,
    DDL_RULE_ID,
    LOAD_TIERS,
    PILOT_SEED,
    PRELIMINARY_SEED,
    frozen_scenario_document,
)
from costm.edge.workload import calibrated_node_multipliers, node_rate_cv  # noqa: E402


CORE_MODELS = frozenset(
    (
        "resnet50_bs4",
        "resnet101_bs4",
        "mobilenet_v2_bs4",
        "densenet121_bs4",
        "bert_base_qa_bs4_seq384",
        "vgg16_bs4",
        "yolov5s_bs4_640",
    )
)
class EdgePreparationError(RuntimeError):
    """Raised when the persistent edge experiment cannot be materialized."""


def _json(path: Path) -> Mapping[str, object]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise EdgePreparationError(f"invalid JSON {path}: {error}") from error
    if not isinstance(document, Mapping):
        raise EdgePreparationError(f"JSON root must be an object: {path}")
    return document


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _p99_ms(profile: Path, sm: int) -> float:
    document = _json(profile)
    contexts = document.get("contexts")
    if not isinstance(contexts, list):
        raise EdgePreparationError(f"profile lacks contexts: {profile}")
    matches = [
        row
        for row in contexts
        if isinstance(row, Mapping) and row.get("actual_sm") == sm
    ]
    if len(matches) != 1:
        raise EdgePreparationError(f"profile lacks unique {sm}-SM context: {profile}")
    samples = matches[0].get("full_request_samples_us")
    if not isinstance(samples, list) or not samples:
        raise EdgePreparationError(f"profile lacks request samples: {profile}")
    values = sorted(float(value) for value in samples)
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise EdgePreparationError(f"profile samples are invalid: {profile}")
    rank = max(0, math.ceil(0.99 * len(values)) - 1)
    return values[rank] / 1000.0


def _memory_mb(artifact: Path, context_count: int) -> int:
    document = _json(artifact / "manifest.json")
    arenas = document.get("arenas")
    if not isinstance(arenas, list) or not arenas:
        raise EdgePreparationError(f"artifact lacks arenas: {artifact}")
    try:
        arena_bytes = sum(int(row["bytes"]) for row in arenas if isinstance(row, Mapping))
    except (KeyError, TypeError, ValueError) as error:
        raise EdgePreparationError(f"invalid artifact arenas: {artifact}") from error
    if arena_bytes <= 0:
        raise EdgePreparationError(f"artifact arena size is invalid: {artifact}")
    # VMM arenas are shared across contexts. Account separately for per-context
    # CUDA/module state so placement cannot treat extra resident tiers as free.
    arena_mb = arena_bytes / (1024 * 1024)
    return math.ceil(arena_mb * 1.5 + 96.0 + 48.0 * context_count)


def _contract_document(
    *,
    catalog: Path,
    asset_root: Path,
    profile_root: Path,
    output_root: Path,
    ddl_floor_ms: float,
    duration_seconds: float,
    capacity_probe_seconds: float,
    capacity_probe_iterations: int,
) -> tuple[Mapping[str, object], tuple[Mapping[str, object], ...]]:
    models = load_catalog(catalog).models
    if len(models) != 16 or not CORE_MODELS <= {model.id for model in models}:
        raise EdgePreparationError("the model catalog must contain all 16 frozen models")
    model_rows = []
    selections = []
    profile_context_sets: set[tuple[int, ...]] = set()
    for model in models:
        artifact = (asset_root / "artifacts" / model.id).resolve(strict=True)
        profile = (profile_root / model.id / "profile.json").resolve(strict=True)
        profile_document = _json(profile)
        points = profile_points(profile_document)
        available_sm = tuple(point.sm for point in points)
        profile_context_sets.add(available_sm)
        if available_sm[-1] != 128:
            raise EdgePreparationError(f"profile lacks 128-SM baseline: {profile}")
        deadline_ms = max(ddl_floor_ms, 2.0 * _p99_ms(profile, 128))
        selection = select_model_contexts(
            points,
            deadline_ms=deadline_ms,
            physical_sm=128,
        )
        model_rows.append(
            {
                "model_id": model.id,
                "batch_size": model.batch,
                "core": model.id in CORE_MODELS,
                "deadline_ms": deadline_ms,
                "memory_mb": _memory_mb(artifact, len(selection.selected_sm)),
                "sm_choices": list(selection.selected_sm),
                "artifact": os.fspath(artifact),
                "profile": os.fspath(profile),
            }
        )
        selections.append(
            {
                "model_id": model.id,
                "core": model.id in CORE_MODELS,
                "profile": os.fspath(profile),
                "profile_candidates": list(available_sm),
                "estimated_resident_memory_mb": _memory_mb(
                    artifact, len(selection.selected_sm)
                ),
                **selection.document(),
            }
        )
    if len(profile_context_sets) != 1:
        raise EdgePreparationError("all model profiles must expose the same candidate SM grid")
    runtime_choices = next(iter(profile_context_sets))
    return {
        "schema_version": 5,
        "experiment_id": "costm-edge-ada4090x8-v9",
        "seed": 8916,
        "nodes": [
            {
                "node_id": f"server{index}",
                "device_id": f"server{index}-gpu0",
                "cuda_device": index,
                "physical_sm": 128,
                "memory_mb": 24564,
                "architecture": "sm_89",
            }
            for index in range(8)
        ],
        "models": model_rows,
        "catalogs": {
            "capacity": os.fspath((output_root / "capacity_catalog.json").resolve()),
            "interference": os.fspath((output_root / "interference_catalog.json").resolve()),
        },
        "placement": {
            "policy": "interference_aware",
            "minimum_models": 7,
            "maximum_models": 8,
            "core_replicas": 5,
            "extended_replicas": 3,
            "load_weight": 1.0,
            "interference_weight": 0.8,
            "memory_weight": 0.2,
            "distance_weight": 0.1,
        },
        "state": {
            "policy": "partial_stale",
            "epoch_ms": 5.0,
            "dissemination_ms": 1.0,
            "validity_ms": 15.0,
        },
        "network": {
            "kind": "constant",
            "total_ms": DEFAULT_NETWORK_TOTAL_MS,
            "ddl_ratio": None,
            "request_fraction": 0.5,
            "jitter_ms": 0.0,
        },
        "workload": {
            "duration_seconds": duration_seconds,
            "load_tiers": list(LOAD_TIERS),
            "core_weight": 2.0,
            "extended_weight": 1.0,
            "node_multipliers": [1.0] * 8,
            "minimum_models_per_ingress": 9,
            "maximum_models_per_ingress": 12,
            "seed": 8916,
        },
        "scenario": frozen_scenario_document(),
        "policies": {
            "placement": "interference_aware",
            "state": "partial_stale",
            "interference": "directional",
            "routing": "marginal_cost",
            "batching": "deadline",
            "resource": "spatiotemporal",
            "slo": "deadline_aware",
            "admission": "accept_all",
        },
        "runtime": {
            "sm_choices": list(runtime_choices),
            "max_batch_wait_ms": 4.0,
            "hold_limit_ms": 8.0,
            "context_switch_ms": 0.07341,
            "min_offload_gain_ms": 0.5,
            "slo_penalty": 4.0,
            "interference_cap": 3.0,
            "capacity_target": 0.99,
            "capacity_probe_seconds": capacity_probe_seconds,
            "capacity_probe_iterations": capacity_probe_iterations,
        },
    }, tuple(selections)


def prepare(
    *,
    catalog: Path,
    asset_root: Path,
    profile_root: Path,
    output_root: Path,
    ddl_floor_ms: float,
    duration_seconds: float = 60.0,
    capacity_probe_seconds: float = 30.0,
    capacity_probe_iterations: int = 14,
    measured_csv: Path | None = None,
    replace: bool,
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    capacity_path = output_root / "capacity_catalog.json"
    interference_path = output_root / "interference_catalog.json"
    demand_path = output_root / "demand_matrix.json"
    contract_path = output_root / "edge_contract.json"
    for placeholder in (capacity_path, interference_path):
        if not placeholder.exists():
            write_json(placeholder, {})
    contract_document, selections = _contract_document(
        catalog=catalog,
        asset_root=asset_root,
        profile_root=profile_root,
        output_root=output_root,
        ddl_floor_ms=ddl_floor_ms,
        duration_seconds=duration_seconds,
        capacity_probe_seconds=capacity_probe_seconds,
        capacity_probe_iterations=capacity_probe_iterations,
    )
    write_json(
        contract_path,
        contract_document,
        replace=replace,
    )
    contract = load_edge_contract(contract_path)
    selection_path = write_json(
        output_root / "context_selection.json",
        {
            "schema_version": 1,
            "kind": "costm_edge_context_selection",
            "candidate_actual_sm": list(contract.runtime.sm_choices),
            "resident_context_count_bounds": [3, 5],
            "models": list(selections),
        },
        replace=replace,
    )
    write_json(capacity_path, capacity_document(contract), replace=True)
    capacity = load_capacity_catalog(capacity_path, contract)
    calibrated = calibrated_node_multipliers(
        contract, capacity, DEFAULT_INGRESS_CV
    )
    mutable_contract = json.loads(json.dumps(contract_document))
    mutable_contract["workload"]["node_multipliers"] = list(calibrated)
    write_json(contract_path, mutable_contract, replace=True)
    contract = load_edge_contract(contract_path)
    write_json(capacity_path, capacity_document(contract), replace=True)
    capacity = load_capacity_catalog(capacity_path, contract)
    write_json(
        interference_path,
        modeled_interference_document(
            contract,
            capacity,
            ()
            if measured_csv is None
            else load_measured_interference_csv(measured_csv),
        ),
        replace=True,
    )
    interference = load_interference_catalog(interference_path, contract)
    demand = demand_rates(contract, capacity)
    write_json(
        demand_path,
        demand_document(contract, capacity),
        replace=replace,
    )
    placement_files = {
        "interference_aware": output_root / "placement.json",
        "inss_symmetric": output_root / "placement_inss_symmetric.json",
        "load_only": output_root / "placement_load_only.json",
        "round_robin": output_root / "placement_round_robin.json",
    }
    placements = {
        policy: plan_placement(
            contract,
            capacity,
            interference,
            policy=policy,
            demand_rates=demand,
        )
        for policy in ("interference_aware", "load_only", "round_robin")
    }
    placements["inss_symmetric"] = plan_placement(
        contract,
        capacity,
        interference,
        policy="interference_aware",
        demand_rates=demand,
        interference_policy="symmetric",
    )
    for policy, path in placement_files.items():
        write_json(
            path,
            placement_document(contract, placements[policy]),
            replace=replace,
        )
    placement = placements["interference_aware"]
    placement_path = placement_files["interference_aware"]
    tiers = []
    for tier in contract.workload.load_tiers:
        workload = generate_workload(contract, capacity, tier)
        name = f"rho_{tier:.3f}".replace(".", "p") + ".csv"
        arrival, metadata = write_workload(
            output_root / name,
            contract,
            capacity,
            workload,
            replace=replace,
        )
        tiers.append(
            {
                "target_rho": tier,
                "realized_rho": workload.realized_rho,
                "requests": len(workload.requests),
                "arrival": arrival.name,
                "arrival_sha256": _sha256(arrival),
                "metadata": metadata.name,
                "metadata_sha256": _sha256(metadata),
            }
        )
    manifest = write_json(
        output_root / "manifest.json",
        {
            "schema_version": 2,
            "kind": "costm_edge_ada4090x8_preparation",
            "logical_nodes": 8,
            "physical_gpus": 8,
            "models": 16,
            "core_models": sorted(CORE_MODELS),
            "duration_seconds": contract.workload.duration_seconds,
            "offload_total_ms": contract.offload_total_ms,
            "ddl_rule_id": DDL_RULE_ID,
            "default_rho": contract.scenario.default_rho,
            "default_network_total_ms": contract.scenario.default_network_total_ms,
            "target_ingress_cv": contract.scenario.default_ingress_cv,
            "actual_declared_ingress_cv": node_rate_cv(
                demand_rates(contract, capacity, contract.scenario.default_rho),
                tuple(node.node_id for node in contract.nodes),
            ),
            "pilot_seed": PILOT_SEED,
            "preliminary_seed": PRELIMINARY_SEED,
            "contract": {"path": contract_path.name, "sha256": _sha256(contract_path)},
            "capacity": {"path": capacity_path.name, "sha256": _sha256(capacity_path)},
            "demand": {
                "path": demand_path.name,
                "sha256": _sha256(demand_path),
                "placement_independent": True,
            },
            "interference": {
                "path": interference_path.name,
                "sha256": _sha256(interference_path),
                "measured_csv": (
                    None
                    if measured_csv is None
                    else {
                        "path": os.fspath(measured_csv),
                        "sha256": _sha256(measured_csv),
                    }
                ),
            },
            "context_selection": {
                "path": selection_path.name,
                "sha256": _sha256(selection_path),
            },
            "placement": {"path": placement_path.name, "sha256": _sha256(placement_path)},
            "placement_variants": {
                policy: {"path": path.name, "sha256": _sha256(path)}
                for policy, path in placement_files.items()
            },
            "node_model_counts": {
                node.node_id: len(placement.models_for_node(node.node_id))
                for node in contract.nodes
            },
            "tiers": tiers,
        },
        replace=replace,
    )
    return manifest


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=COSTM_ROOT / "models/catalog.json",
    )
    parser.add_argument(
        "--asset-root",
        type=Path,
        default=COSTM_ROOT / "data/local/ada4090",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=COSTM_ROOT / "experiments/edge/ada4090x8-v8",
    )
    parser.add_argument(
        "--profile-root",
        type=Path,
        help="candidate-grid native profiles (default: ASSET_ROOT/profiles)",
    )
    parser.add_argument("--ddl-floor-ms", type=float, default=10.0)
    parser.add_argument("--duration-seconds", type=float, default=60.0)
    parser.add_argument("--capacity-probe-seconds", type=float, default=30.0)
    parser.add_argument("--capacity-probe-iterations", type=int, default=14)
    parser.add_argument("--measured-csv", type=Path)
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        if any(
            not math.isfinite(value) or value <= 0.0
            for value in (
                args.ddl_floor_ms,
                args.duration_seconds,
                args.capacity_probe_seconds,
            )
        ) or args.capacity_probe_iterations <= 0:
            raise EdgePreparationError("DDL, duration and probe settings must be positive")
        manifest = prepare(
            catalog=args.catalog.expanduser().resolve(strict=True),
            asset_root=args.asset_root.expanduser().resolve(strict=True),
            profile_root=(
                args.asset_root.expanduser().resolve(strict=True) / "profiles"
                if args.profile_root is None
                else args.profile_root.expanduser().resolve(strict=True)
            ),
            output_root=args.output_root.expanduser().resolve(strict=False),
            ddl_floor_ms=args.ddl_floor_ms,
            duration_seconds=args.duration_seconds,
            capacity_probe_seconds=args.capacity_probe_seconds,
            capacity_probe_iterations=args.capacity_probe_iterations,
            measured_csv=(
                None
                if args.measured_csv is None
                else args.measured_csv.expanduser().resolve(strict=True)
            ),
            replace=args.replace,
        )
        print(os.fspath(manifest))
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
