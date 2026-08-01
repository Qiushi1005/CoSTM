"""Replica placement policies for the eight-node edge experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Mapping

from .contracts import EdgeContract
from .profiles import CapacityCatalog, InterferenceCatalog


class PlacementError(ValueError):
    """Raised when a replica plan violates the edge placement contract."""


@dataclass(frozen=True)
class ReplicaPlacement:
    model_id: str
    node_id: str
    replica_index: int


@dataclass(frozen=True)
class PlacementPlan:
    policy: str
    placements: tuple[ReplicaPlacement, ...]
    score: float

    def nodes_for_model(self, model_id: str) -> tuple[str, ...]:
        return tuple(
            row.node_id for row in self.placements if row.model_id == model_id
        )

    def models_for_node(self, node_id: str) -> tuple[str, ...]:
        return tuple(
            sorted(row.model_id for row in self.placements if row.node_id == node_id)
        )


def _model_weights(
    contract: EdgeContract, selected: Mapping[str, float] | None
) -> dict[str, float]:
    if selected is None:
        return {
            model.model_id: (
                contract.workload.core_weight
                if model.core
                else contract.workload.extended_weight
            )
            for model in contract.models
        }
    if set(selected) != {model.model_id for model in contract.models}:
        raise PlacementError("placement model weights differ from the model catalog")
    result = {model_id: float(value) for model_id, value in selected.items()}
    if any(not math.isfinite(value) or value <= 0.0 for value in result.values()):
        raise PlacementError("placement model weights must be positive and finite")
    return result


def _placement_demand(
    contract: EdgeContract,
    selected: Mapping[tuple[str, str], float] | None,
) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    if selected is None:
        return _model_weights(contract, None), {}
    nodes = {node.node_id for node in contract.nodes}
    models = {model.model_id for model in contract.models}
    demand: dict[tuple[str, str], float] = {}
    for key, raw_value in selected.items():
        if (
            not isinstance(key, tuple)
            or len(key) != 2
            or key[0] not in nodes
            or key[1] not in models
        ):
            raise PlacementError("placement demand contains an unknown node/model key")
        value = float(raw_value)
        if not math.isfinite(value) or value <= 0.0:
            raise PlacementError("placement demand must be positive and finite")
        demand[(key[0], key[1])] = value
    weights = {
        model_id: sum(
            value for (_, selected_model), value in demand.items()
            if selected_model == model_id
        )
        for model_id in models
    }
    if any(value <= 0.0 for value in weights.values()):
        raise PlacementError("placement demand must cover every model")
    return weights, demand


def _pair_completion_cost(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    interference: InterferenceCatalog,
    first_model: str,
    second_model: str,
    interference_policy: str,
) -> float:
    """Return the best parallel request-completion cost relative to serial."""

    first = contract.model(first_model)
    second = contract.model(second_model)
    first_full = capacity.model(first_model).context(max(first.sm_choices)).p95_ms
    second_full = capacity.model(second_model).context(max(second.sm_choices)).p95_ms
    serial = min(
        first.batch_size * first_full
        + second.batch_size * (first_full + second_full),
        second.batch_size * second_full
        + first.batch_size * (second_full + first_full),
    )
    parallel = []
    for first_sm in first.sm_choices:
        for second_sm in second.sm_choices:
            if first_sm + second_sm > contract.nodes[0].physical_sm:
                continue
            first_service = capacity.model(first_model).context(first_sm).p95_ms
            second_service = capacity.model(second_model).context(second_sm).p95_ms
            parallel.append(
                first.batch_size
                * first_service
                * interference.estimate(
                    first_model,
                    second_model,
                    first_sm,
                    second_sm,
                    interference_policy,
                ).slowdown
                + second.batch_size
                * second_service
                * interference.estimate(
                    second_model,
                    first_model,
                    second_sm,
                    first_sm,
                    interference_policy,
                ).slowdown
            )
    if not parallel:
        return contract.runtime.interference_cap - 1.0
    return min(parallel) / serial - 1.0


def _distance_penalty(node_index: int, occupied: set[int], count: int) -> float:
    if not occupied:
        return 0.0
    distance = min(
        min((node_index - other) % count, (other - node_index) % count)
        for other in occupied
    )
    return 1.0 - distance / max(1.0, count / 2.0)


def _score_candidate(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    interference: InterferenceCatalog,
    policy: str,
    model_id: str,
    node_index: int,
    node_models: list[set[str]],
    node_load: list[float],
    occupied: set[int],
    weights: Mapping[str, float],
    demand: Mapping[tuple[str, str], float],
    pair_costs: Mapping[tuple[str, str], float],
) -> tuple[float, int]:
    node = contract.nodes[node_index]
    model = contract.model(model_id)
    replicas = (
        contract.placement.core_replicas
        if model.core
        else contract.placement.extended_replicas
    )
    load_increment = (
        weights[model_id]
        / capacity.model(model_id).slo_capacity_rps
        / replicas
    )
    projected_load = node_load[node_index] + load_increment
    if policy == "round_robin":
        return (float(len(node_models[node_index])), node_index)
    load_term = projected_load * contract.placement.load_weight
    local_fraction = demand.get((node.node_id, model_id), 0.0) / weights[model_id]
    locality_benefit = (
        local_fraction
        * replicas
        * contract.offload_total_ms
        / model.deadline_ms
    )
    if policy == "load_only":
        return (
            load_term - locality_benefit + len(node_models[node_index]) * 1e-6,
            node_index,
        )
    residents = node_models[node_index]
    interference_term = 0.0
    if residents:
        pair_values = [
            pair_costs[(model_id, resident)]
            for resident in residents
        ]
        interference_term = sum(pair_values) / len(pair_values)
    memory_used = sum(contract.model(item).memory_mb for item in residents)
    memory_term = (memory_used + model.memory_mb) / node.memory_mb
    distance_term = _distance_penalty(node_index, occupied, len(contract.nodes))
    total = (
        load_term
        - locality_benefit
        + contract.placement.interference_weight * interference_term
        + contract.placement.memory_weight * memory_term
        + contract.placement.distance_weight * distance_term
        + len(residents) * 1e-6
    )
    return total, node_index


def _rebalance(
    contract: EdgeContract,
    assignments: list[ReplicaPlacement],
) -> list[ReplicaPlacement]:
    minimum = contract.placement.minimum_models
    maximum = contract.placement.maximum_models
    while True:
        counts = {
            node.node_id: sum(row.node_id == node.node_id for row in assignments)
            for node in contract.nodes
        }
        under = next((node_id for node_id, count in counts.items() if count < minimum), None)
        if under is None:
            break
        moved = False
        under_models = {row.model_id for row in assignments if row.node_id == under}
        under_node = contract.node(under)
        under_memory = sum(
            contract.model(row.model_id).memory_mb
            for row in assignments
            if row.node_id == under
        )
        for source, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            if count <= minimum:
                continue
            candidates = sorted(
                (
                    row
                    for row in assignments
                    if row.node_id == source and row.model_id not in under_models
                    and under_memory + contract.model(row.model_id).memory_mb
                    <= under_node.memory_mb
                ),
                key=lambda row: (row.model_id, row.replica_index),
            )
            if not candidates:
                continue
            selected = candidates[0]
            assignments[assignments.index(selected)] = ReplicaPlacement(
                selected.model_id, under, selected.replica_index
            )
            moved = True
            break
        if not moved:
            raise PlacementError("cannot satisfy minimum models per node")
    if any(
        sum(row.node_id == node.node_id for row in assignments) > maximum
        for node in contract.nodes
    ):
        raise PlacementError("placement exceeds maximum models per node")
    return assignments


def _improve_demand_locality(
    contract: EdgeContract,
    assignments: list[ReplicaPlacement],
    demand: Mapping[tuple[str, str], float],
) -> list[ReplicaPlacement]:
    """Apply deterministic positive-gain moves and swaps after greedy placement."""

    if not demand:
        return assignments
    while True:
        node_models = {
            node.node_id: {
                row.model_id for row in assignments if row.node_id == node.node_id
            }
            for node in contract.nodes
        }
        node_memory = {
            node_id: sum(contract.model(model_id).memory_mb for model_id in models)
            for node_id, models in node_models.items()
        }
        best: tuple[tuple[object, ...], tuple[object, ...]] | None = None

        for index, row in enumerate(assignments):
            source_models = node_models[row.node_id]
            if len(source_models) <= contract.placement.minimum_models:
                continue
            for node in contract.nodes:
                target_models = node_models[node.node_id]
                if (
                    node.node_id == row.node_id
                    or row.model_id in target_models
                    or len(target_models) >= contract.placement.maximum_models
                    or node_memory[node.node_id] + contract.model(row.model_id).memory_mb
                    > node.memory_mb
                ):
                    continue
                gain = demand.get((node.node_id, row.model_id), 0.0) - demand.get(
                    (row.node_id, row.model_id), 0.0
                )
                if gain <= 1e-12:
                    continue
                rank = (-gain, 0.0, row.node_id, node.node_id, row.model_id)
                operation = ("move", index, node.node_id)
                if best is None or rank < best[0]:
                    best = (rank, operation)

        for first_index, first in enumerate(assignments):
            for second_index in range(first_index + 1, len(assignments)):
                second = assignments[second_index]
                if (
                    first.node_id == second.node_id
                    or first.model_id == second.model_id
                    or first.model_id in node_models[second.node_id]
                    or second.model_id in node_models[first.node_id]
                ):
                    continue
                first_memory = (
                    node_memory[first.node_id]
                    - contract.model(first.model_id).memory_mb
                    + contract.model(second.model_id).memory_mb
                )
                second_memory = (
                    node_memory[second.node_id]
                    - contract.model(second.model_id).memory_mb
                    + contract.model(first.model_id).memory_mb
                )
                if (
                    first_memory > contract.node(first.node_id).memory_mb
                    or second_memory > contract.node(second.node_id).memory_mb
                ):
                    continue
                gain = (
                    demand.get((second.node_id, first.model_id), 0.0)
                    + demand.get((first.node_id, second.model_id), 0.0)
                    - demand.get((first.node_id, first.model_id), 0.0)
                    - demand.get((second.node_id, second.model_id), 0.0)
                )
                if gain <= 1e-12:
                    continue
                rank = (
                    -gain,
                    1.0,
                    first.node_id,
                    second.node_id,
                    first.model_id,
                    second.model_id,
                )
                operation = ("swap", first_index, second_index)
                if best is None or rank < best[0]:
                    best = (rank, operation)

        if best is None:
            return assignments
        operation = best[1]
        if operation[0] == "move":
            _, index, target = operation
            selected = assignments[int(index)]
            assignments[int(index)] = ReplicaPlacement(
                selected.model_id,
                str(target),
                selected.replica_index,
            )
        else:
            _, first_index, second_index = operation
            first = assignments[int(first_index)]
            second = assignments[int(second_index)]
            assignments[int(first_index)] = ReplicaPlacement(
                first.model_id,
                second.node_id,
                first.replica_index,
            )
            assignments[int(second_index)] = ReplicaPlacement(
                second.model_id,
                first.node_id,
                second.replica_index,
            )


def validate_placement(contract: EdgeContract, plan: PlacementPlan) -> None:
    models = {model.model_id for model in contract.models}
    nodes = {node.node_id for node in contract.nodes}
    if any(row.model_id not in models or row.node_id not in nodes for row in plan.placements):
        raise PlacementError("placement references an unknown model or node")
    keys = {(row.model_id, row.node_id) for row in plan.placements}
    if len(keys) != len(plan.placements):
        raise PlacementError("one model cannot have duplicate replicas on a node")
    for model in contract.models:
        expected = (
            contract.placement.core_replicas
            if model.core
            else contract.placement.extended_replicas
        )
        rows = [row for row in plan.placements if row.model_id == model.model_id]
        if len(rows) != expected or {row.replica_index for row in rows} != set(range(expected)):
            raise PlacementError(f"replica contract failed for {model.model_id}")
    for node in contract.nodes:
        deployed = plan.models_for_node(node.node_id)
        if not contract.placement.minimum_models <= len(deployed) <= contract.placement.maximum_models:
            raise PlacementError(f"model count outside bounds on {node.node_id}")
        memory = sum(contract.model(model_id).memory_mb for model_id in deployed)
        if memory > node.memory_mb:
            raise PlacementError(f"model memory exceeds {node.node_id}")


def plan_placement(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    interference: InterferenceCatalog,
    *,
    policy: str | None = None,
    model_weights: Mapping[str, float] | None = None,
    demand_rates: Mapping[tuple[str, str], float] | None = None,
    interference_policy: str = "directional",
) -> PlacementPlan:
    selected_policy = contract.placement.policy if policy is None else policy
    if selected_policy not in {"interference_aware", "load_only", "round_robin"}:
        raise PlacementError(f"unknown placement policy: {selected_policy}")
    if model_weights is not None and demand_rates is not None:
        raise PlacementError("model_weights and demand_rates are mutually exclusive")
    if interference_policy not in {
        "directional",
        "confidence_aware",
        "symmetric",
        "none",
    }:
        raise PlacementError(
            f"unknown placement interference policy: {interference_policy}"
        )
    if demand_rates is None:
        weights = _model_weights(contract, model_weights)
        demand: Mapping[tuple[str, str], float] = {}
    else:
        weights, demand = _placement_demand(contract, demand_rates)
    node_models = [set() for _ in contract.nodes]
    node_load = [0.0 for _ in contract.nodes]
    assignments: list[ReplicaPlacement] = []
    pair_costs: dict[tuple[str, str], float] = {}
    if selected_policy == "interference_aware":
        for first in contract.models:
            for second in contract.models:
                if first.model_id == second.model_id:
                    continue
                key = tuple(sorted((first.model_id, second.model_id)))
                if key not in pair_costs:
                    pair_costs[key] = _pair_completion_cost(
                        contract,
                        capacity,
                        interference,
                        key[0],
                        key[1],
                        interference_policy,
                    )
                pair_costs[(first.model_id, second.model_id)] = pair_costs[key]
    jobs = []
    for model in contract.models:
        replicas = (
            contract.placement.core_replicas
            if model.core
            else contract.placement.extended_replicas
        )
        for replica in range(replicas):
            jobs.append((model.model_id, replica, weights[model.model_id]))
    jobs.sort(key=lambda row: (-row[2], row[1], row[0]))
    for model_id, replica_index, _ in jobs:
        occupied = {
            index for index, models in enumerate(node_models) if model_id in models
        }
        candidates = []
        model = contract.model(model_id)
        for node_index, node in enumerate(contract.nodes):
            if (
                node_index in occupied
                or len(node_models[node_index]) >= contract.placement.maximum_models
                or sum(contract.model(item).memory_mb for item in node_models[node_index])
                + model.memory_mb
                > node.memory_mb
            ):
                continue
            candidates.append(
                _score_candidate(
                    contract,
                    capacity,
                    interference,
                    selected_policy,
                    model_id,
                    node_index,
                    node_models,
                    node_load,
                    occupied,
                    weights,
                    demand,
                    pair_costs,
                )
            )
        if not candidates:
            raise PlacementError(f"no feasible node for {model_id} replica {replica_index}")
        _, node_index = min(candidates)
        node_models[node_index].add(model_id)
        replicas = (
            contract.placement.core_replicas
            if model.core
            else contract.placement.extended_replicas
        )
        node_load[node_index] += (
            weights[model_id]
            / capacity.model(model_id).slo_capacity_rps
            / replicas
        )
        assignments.append(
            ReplicaPlacement(model_id, contract.nodes[node_index].node_id, replica_index)
        )
    assignments = _rebalance(contract, assignments)
    if selected_policy != "round_robin":
        assignments = _improve_demand_locality(contract, assignments, demand)
    plan = PlacementPlan(
        policy=selected_policy,
        placements=tuple(sorted(assignments, key=lambda row: (row.model_id, row.replica_index))),
        score=sum(node_load),
    )
    validate_placement(contract, plan)
    return plan


def placement_document(contract: EdgeContract, plan: PlacementPlan) -> Mapping[str, object]:
    validate_placement(contract, plan)
    return {
        "schema_version": 1,
        "kind": "costm_edge_placement",
        "experiment_id": contract.experiment_id,
        "policy": plan.policy,
        "score": plan.score,
        "placements": [asdict(row) for row in plan.placements],
        "node_models": {
            node.node_id: list(plan.models_for_node(node.node_id)) for node in contract.nodes
        },
    }


def load_placement(path: Path, contract: EdgeContract) -> PlacementPlan:
    try:
        selected = path.expanduser().resolve(strict=True)
        document = json.loads(selected.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise PlacementError(f"invalid placement {path}: {error}") from error
    if not isinstance(document, Mapping) or set(document) != {
        "schema_version",
        "kind",
        "experiment_id",
        "policy",
        "score",
        "placements",
        "node_models",
    }:
        raise PlacementError("placement fields differ")
    if (
        document["schema_version"] != 1
        or document["kind"] != "costm_edge_placement"
        or document["experiment_id"] != contract.experiment_id
    ):
        raise PlacementError("placement identity differs from the contract")
    raw_rows = document["placements"]
    if not isinstance(raw_rows, list):
        raise PlacementError("placements must be a list")
    try:
        rows = tuple(
            ReplicaPlacement(
                model_id=str(row["model_id"]),
                node_id=str(row["node_id"]),
                replica_index=int(row["replica_index"]),
            )
            for row in raw_rows
        )
        score = float(document["score"])
    except (KeyError, TypeError, ValueError) as error:
        raise PlacementError("invalid placement row") from error
    if not math.isfinite(score):
        raise PlacementError("placement score must be finite")
    plan = PlacementPlan(str(document["policy"]), rows, score)
    validate_placement(contract, plan)
    expected_nodes = {
        node.node_id: list(plan.models_for_node(node.node_id)) for node in contract.nodes
    }
    if document["node_models"] != expected_nodes:
        raise PlacementError("placement node index differs from replica rows")
    return plan


__all__ = (
    "PlacementError",
    "PlacementPlan",
    "ReplicaPlacement",
    "load_placement",
    "placement_document",
    "plan_placement",
    "validate_placement",
)
