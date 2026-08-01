"""Capacity-normalized heterogeneous Poisson workload generation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from typing import Mapping, Sequence

from .contracts import EdgeContract
from .profiles import CapacityCatalog


REQUEST_FIELDS = (
    "request_id",
    "ingress_node",
    "model_id",
    "arrival_ms",
    "deadline_ms",
    "absolute_deadline_ms",
    "load_tier",
)


class EdgeWorkloadError(ValueError):
    """Raised when a generated workload does not match its capacity contract."""


@dataclass(frozen=True)
class EdgeRequest:
    request_id: str
    ingress_node: str
    model_id: str
    arrival_ms: float
    deadline_ms: float
    absolute_deadline_ms: float
    load_tier: float


@dataclass(frozen=True)
class EdgeWorkload:
    target_rho: float
    realized_rho: float
    duration_seconds: float
    requests: tuple[EdgeRequest, ...]
    model_subsets: Mapping[str, tuple[str, ...]]
    target_rates_rps: Mapping[tuple[str, str], float]


def coefficient_of_variation(values: Sequence[float]) -> float:
    selected = tuple(float(value) for value in values)
    if not selected or any(not math.isfinite(value) or value < 0.0 for value in selected):
        raise EdgeWorkloadError("CV inputs must be finite non-negative values")
    mean = statistics.fmean(selected)
    if mean <= 0.0:
        raise EdgeWorkloadError("CV inputs must have positive mean")
    return statistics.pstdev(selected) / mean


def node_rate_cv(
    rates: Mapping[tuple[str, str], float], node_ids: Sequence[str]
) -> float:
    return coefficient_of_variation(
        tuple(
            sum(rate for (candidate, _), rate in rates.items() if candidate == node_id)
            for node_id in node_ids
        )
    )


def calibrated_node_multipliers(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    target_cv: float,
) -> tuple[float, ...]:
    if not math.isfinite(target_cv) or target_cv < 0.0:
        raise EdgeWorkloadError("target ingress CV must be finite and non-negative")
    rates = demand_rates(contract, capacity, 1.0)
    node_ids = tuple(node.node_id for node in contract.nodes)
    current_totals = tuple(
        sum(rate for (candidate, _), rate in rates.items() if candidate == node_id)
        for node_id in node_ids
    )
    bases = tuple(
        total / multiplier
        for total, multiplier in zip(current_totals, contract.workload.node_multipliers)
    )
    centered = tuple(index - (len(node_ids) - 1) / 2.0 for index in range(len(node_ids)))
    scale = statistics.pstdev(centered)
    targets = tuple(1.0 + target_cv * value / scale for value in centered)
    if any(value <= 0.0 for value in targets):
        raise EdgeWorkloadError("target ingress CV produces a non-positive node rate")
    raw = tuple(target / base for target, base in zip(targets, bases))
    normalization = statistics.fmean(raw)
    return tuple(float(format(value / normalization, ".12f")) for value in raw)


def _rng(seed: int, *parts: object) -> random.Random:
    material = ":".join(("costm-edge", str(seed), *(str(part) for part in parts)))
    selected = int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big")
    return random.Random(selected)


def model_subsets(contract: EdgeContract) -> Mapping[str, tuple[str, ...]]:
    """Return a deterministic ingress demand domain independent of placement."""

    all_models = {model.model_id for model in contract.models}
    result: dict[str, tuple[str, ...]] = {}
    span = (
        contract.workload.maximum_models_per_ingress
        - contract.workload.minimum_models_per_ingress
        + 1
    )
    for node_index, node in enumerate(contract.nodes):
        target = contract.workload.minimum_models_per_ingress + node_index % span
        remaining = sorted(all_models)
        generator = _rng(contract.workload.seed, "subset", node.node_id)
        generator.shuffle(remaining)
        selected = set(remaining[:target])
        if not selected < all_models:
            raise EdgeWorkloadError(f"invalid ingress subset for {node.node_id}")
        result[node.node_id] = tuple(sorted(selected))
    covered = {model_id for subset in result.values() for model_id in subset}
    if covered != all_models:
        raise EdgeWorkloadError("ingress subsets do not cover the complete model catalog")
    return result


def _affinity(contract: EdgeContract, node_id: str, model_id: str) -> float:
    generator = _rng(contract.workload.seed, "affinity", node_id, model_id)
    return (0.60, 0.80, 1.00, 1.25, 1.60)[generator.randrange(5)]


def _target_rates(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    subsets: Mapping[str, Sequence[str]],
    target_rho: float,
) -> dict[tuple[str, str], float]:
    if not math.isfinite(target_rho) or target_rho <= 0.0:
        raise EdgeWorkloadError("target rho must be positive and finite")
    weights: dict[tuple[str, str], float] = {}
    for node_index, node in enumerate(contract.nodes):
        for model_id in subsets[node.node_id]:
            model = contract.model(model_id)
            class_weight = (
                contract.workload.core_weight
                if model.core
                else contract.workload.extended_weight
            )
            weights[(node.node_id, model_id)] = (
                contract.workload.node_multipliers[node_index]
                * class_weight
                * _affinity(contract, node.node_id, model_id)
            )
    normalized = sum(
        weight / capacity.model(model_id).slo_capacity_rps
        for (_, model_id), weight in weights.items()
    )
    if normalized <= 0.0:
        raise EdgeWorkloadError("workload has no positive normalized demand")
    scale = target_rho * len(contract.nodes) / normalized
    return {key: value * scale for key, value in weights.items()}


def demand_rates(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    target_rho: float = 1.0,
) -> Mapping[tuple[str, str], float]:
    return _target_rates(contract, capacity, model_subsets(contract), target_rho)


def demand_document(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    target_rho: float = 1.0,
) -> Mapping[str, object]:
    subsets = model_subsets(contract)
    rates = _target_rates(contract, capacity, subsets, target_rho)
    return {
        "schema_version": 1,
        "kind": "costm_edge_placement_demand",
        "experiment_id": contract.experiment_id,
        "placement_independent": True,
        "seed": contract.workload.seed,
        "target_rho": target_rho,
        "model_subsets": {key: list(value) for key, value in subsets.items()},
        "target_rates_rps": {
            f"{node_id}:{model_id}": value
            for (node_id, model_id), value in rates.items()
        },
        "capacity_catalog_sha256": _sha256(capacity.path),
    }


def generate_workload(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    target_rho: float,
) -> EdgeWorkload:
    subsets = model_subsets(contract)
    rates = _target_rates(contract, capacity, subsets, target_rho)
    duration_ms = contract.workload.duration_seconds * 1000.0
    requests: list[EdgeRequest] = []
    counts: dict[tuple[str, str], int] = {}
    for (node_id, model_id), rate in sorted(rates.items()):
        generator = _rng(contract.workload.seed, "arrival", target_rho, node_id, model_id)
        now_ms = 0.0
        sequence = 0
        model = contract.model(model_id)
        while True:
            now_ms += generator.expovariate(rate) * 1000.0
            if now_ms >= duration_ms:
                break
            request_id = f"{node_id}-{model_id}-request{sequence:07d}"
            arrival_ms = float(format(now_ms, ".12f"))
            deadline_ms = float(format(model.deadline_ms, ".9f"))
            requests.append(
                EdgeRequest(
                    request_id=request_id,
                    ingress_node=node_id,
                    model_id=model_id,
                    arrival_ms=arrival_ms,
                    deadline_ms=deadline_ms,
                    absolute_deadline_ms=float(
                        format(arrival_ms + deadline_ms, ".12f")
                    ),
                    load_tier=float(format(target_rho, ".6f")),
                )
            )
            sequence += 1
        counts[(node_id, model_id)] = sequence
    requests.sort(key=lambda row: (row.arrival_ms, row.ingress_node, row.model_id, row.request_id))
    realized = sum(
        (count / contract.workload.duration_seconds)
        / capacity.model(model_id).slo_capacity_rps
        for (_, model_id), count in counts.items()
    ) / len(contract.nodes)
    return EdgeWorkload(
        target_rho=target_rho,
        realized_rho=realized,
        duration_seconds=contract.workload.duration_seconds,
        requests=tuple(requests),
        model_subsets={key: tuple(value) for key, value in subsets.items()},
        target_rates_rps=rates,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_workload(
    path: Path,
    contract: EdgeContract,
    capacity: CapacityCatalog,
    workload: EdgeWorkload,
    *,
    replace: bool = False,
) -> tuple[Path, Path]:
    selected = path.expanduser().resolve(strict=False)
    metadata = selected.with_suffix(selected.suffix + ".json")
    if not replace and (selected.exists() or metadata.exists()):
        raise EdgeWorkloadError(f"refusing to replace workload evidence: {selected}")
    selected.parent.mkdir(parents=True, exist_ok=True)
    temporary_csv = selected.with_suffix(selected.suffix + ".tmp")
    with temporary_csv.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=REQUEST_FIELDS)
        writer.writeheader()
        for row in workload.requests:
            writer.writerow(
                {
                    "request_id": row.request_id,
                    "ingress_node": row.ingress_node,
                    "model_id": row.model_id,
                    "arrival_ms": format(row.arrival_ms, ".12f"),
                    "deadline_ms": format(row.deadline_ms, ".9f"),
                    "absolute_deadline_ms": format(row.absolute_deadline_ms, ".12f"),
                    "load_tier": format(row.load_tier, ".6f"),
                }
            )
    temporary_csv.replace(selected)
    counts = {
        f"{node_id}:{model_id}": sum(
            row.ingress_node == node_id and row.model_id == model_id
            for row in workload.requests
        )
        for node_id, model_id in workload.target_rates_rps
    }
    document = {
        "schema_version": 2,
        "kind": "costm_edge_poisson_workload",
        "placement_independent": True,
        "experiment_id": contract.experiment_id,
        "seed": contract.workload.seed,
        "duration_seconds": workload.duration_seconds,
        "target_rho": workload.target_rho,
        "realized_rho": workload.realized_rho,
        "target_ingress_cv": node_rate_cv(
            workload.target_rates_rps,
            tuple(node.node_id for node in contract.nodes),
        ),
        "realized_ingress_cv": coefficient_of_variation(
            tuple(
                sum(
                    count
                    for key, count in counts.items()
                    if key.startswith(f"{node.node_id}:")
                )
                / workload.duration_seconds
                for node in contract.nodes
            )
        ),
        "requests": len(workload.requests),
        "core_weight": contract.workload.core_weight,
        "extended_weight": contract.workload.extended_weight,
        "model_subsets": {key: list(value) for key, value in workload.model_subsets.items()},
        "target_rates_rps": {
            f"{node_id}:{model_id}": value
            for (node_id, model_id), value in workload.target_rates_rps.items()
        },
        "request_counts": counts,
        "capacity_catalog_sha256": _sha256(capacity.path),
        "arrival_sha256": _sha256(selected),
    }
    temporary_json = metadata.with_suffix(metadata.suffix + ".tmp")
    temporary_json.write_text(
        json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_json.replace(metadata)
    return selected, metadata


def load_workload(path: Path, contract: EdgeContract) -> tuple[EdgeRequest, ...]:
    try:
        selected = path.expanduser().resolve(strict=True)
        with selected.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) != REQUEST_FIELDS:
                raise EdgeWorkloadError("workload columns differ")
            raw_rows = tuple(reader)
    except OSError as error:
        raise EdgeWorkloadError(f"cannot read workload {path}: {error}") from error
    nodes = {node.node_id for node in contract.nodes}
    models = {model.model_id for model in contract.models}
    rows: list[EdgeRequest] = []
    seen: set[str] = set()
    previous = -math.inf
    for index, raw in enumerate(raw_rows):
        try:
            row = EdgeRequest(
                request_id=raw["request_id"],
                ingress_node=raw["ingress_node"],
                model_id=raw["model_id"],
                arrival_ms=float(raw["arrival_ms"]),
                deadline_ms=float(raw["deadline_ms"]),
                absolute_deadline_ms=float(raw["absolute_deadline_ms"]),
                load_tier=float(raw["load_tier"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise EdgeWorkloadError(f"invalid workload row {index}") from error
        if (
            not row.request_id
            or row.request_id in seen
            or row.ingress_node not in nodes
            or row.model_id not in models
            or row.arrival_ms < previous
            or row.deadline_ms <= 0.0
            or not math.isclose(
                row.absolute_deadline_ms,
                row.arrival_ms + row.deadline_ms,
                rel_tol=1e-9,
                abs_tol=1e-8,
            )
        ):
            raise EdgeWorkloadError(f"workload invariant failed at row {index}")
        seen.add(row.request_id)
        previous = row.arrival_ms
        rows.append(row)
    return tuple(rows)


__all__ = (
    "EdgeRequest",
    "EdgeWorkload",
    "EdgeWorkloadError",
    "REQUEST_FIELDS",
    "calibrated_node_multipliers",
    "coefficient_of_variation",
    "demand_rates",
    "demand_document",
    "generate_workload",
    "load_workload",
    "model_subsets",
    "node_rate_cv",
    "write_workload",
)
