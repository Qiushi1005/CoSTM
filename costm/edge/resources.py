"""Coarse per-model SM provisioning used by adapted edge baselines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping, Sequence

from .contracts import EdgeContract
from .placement import PlacementPlan, validate_placement
from .profiles import CapacityCatalog, InterferenceCatalog
from .workload import EdgeRequest, demand_rates


RESOURCE_PLAN_MODES = frozenset(
    ("adaptive", "exclusive", "equal_static", "demand_dynamic", "interference_dynamic")
)
INSS_CAPACITY_HEADROOM = 0.80


class EdgeResourcePlanError(ValueError):
    """Raised when a coarse resource plan cannot be constructed safely."""


@dataclass(frozen=True)
class ResourceQuota:
    node_id: str
    model_id: str
    base_sm: int
    estimated_rate_rps: float


@dataclass(frozen=True)
class EdgeResourcePlan:
    mode: str
    quotas: tuple[ResourceQuota, ...]

    @property
    def dynamic(self) -> bool:
        return self.mode in {"demand_dynamic", "interference_dynamic"}

    def quota(self, node_id: str, model_id: str) -> int:
        matches = [
            row.base_sm
            for row in self.quotas
            if row.node_id == node_id and row.model_id == model_id
        ]
        if len(matches) != 1:
            raise EdgeResourcePlanError(
                f"resource plan lacks unique quota for {node_id}/{model_id}"
            )
        return matches[0]

    def document(self) -> Mapping[str, object]:
        return {
            "schema_version": 1,
            "kind": "costm_edge_resource_plan",
            "mode": self.mode,
            "dynamic": self.dynamic,
            "quotas": [asdict(row) for row in self.quotas],
        }


def _equal_quota(choices: Sequence[int], physical_sm: int) -> int:
    legal = [sm for sm in choices if sm <= physical_sm // 2]
    if not legal:
        return min(choices)
    return max(legal)


def _demand_quota(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    model_id: str,
    rate_rps: float,
    capacity_fraction: float,
) -> int:
    model = contract.model(model_id)
    for sm in model.sm_choices:
        context = capacity.model(model_id).context(sm)
        capacity_ok = context.raw_capacity_rps * capacity_fraction >= rate_rps
        deadline_ok = (
            context.p95_ms + contract.runtime.max_batch_wait_ms <= model.deadline_ms
        )
        if capacity_ok and deadline_ok:
            return sm
    return max(model.sm_choices)


def jsas_interference_bound(
    contract: EdgeContract,
    interference: InterferenceCatalog,
    placement: PlacementPlan,
    node_id: str,
    model_id: str,
    victim_sm: int,
) -> float:
    """Return JSAS's model-level worst symmetric co-location slowdown."""

    physical_sm = contract.node(node_id).physical_sm
    bound = 1.0
    for corunner in placement.models_for_node(node_id):
        if corunner == model_id:
            continue
        for corunner_sm in contract.model(corunner).sm_choices:
            if (
                corunner_sm >= physical_sm
                or victim_sm + corunner_sm > physical_sm
            ):
                continue
            bound = max(
                bound,
                interference.estimate(
                    model_id,
                    corunner,
                    victim_sm,
                    corunner_sm,
                    "symmetric",
                ).tail_slowdown,
            )
    return min(contract.runtime.interference_cap, bound)


def _linear_quota(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    node_id: str,
    model_id: str,
    rate_rps: float,
) -> int:
    model = contract.model(model_id)
    physical_sm = contract.node(node_id).physical_sm
    restricted = tuple(sm for sm in model.sm_choices if sm < physical_sm)
    if not restricted:
        raise EdgeResourcePlanError(
            f"JSAS has no restricted quota for {node_id}/{model_id}"
        )
    fixed_overhead_ms = (
        contract.runtime.max_batch_wait_ms + contract.state.dissemination_ms
    )
    for sm in restricted:
        context = capacity.model(model_id).context(sm)
        capacity_ok = context.raw_capacity_rps * 0.80 >= rate_rps
        deadline_ok = context.p95_ms + fixed_overhead_ms <= model.deadline_ms
        if capacity_ok and deadline_ok:
            return sm
    return max(restricted)


def inss_mean_interference_bound(
    contract: EdgeContract,
    interference: InterferenceCatalog,
    placement: PlacementPlan,
    node_id: str,
    model_id: str,
    victim_sm: int,
    demand_quotas: Mapping[tuple[str, str], int],
) -> float:
    """Return InSS's coarse symmetric mean slowdown for one partition."""

    physical_sm = contract.node(node_id).physical_sm
    bound = 1.0
    for corunner in placement.models_for_node(node_id):
        if corunner == model_id:
            continue
        corunner_sm = demand_quotas[(node_id, corunner)]
        if victim_sm + corunner_sm > physical_sm:
            continue
        bound = max(
            bound,
            interference.estimate(
                model_id,
                corunner,
                victim_sm,
                corunner_sm,
                "symmetric",
            ).mean_slowdown,
        )
    return min(contract.runtime.interference_cap, bound)


def _interference_quota(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    interference: InterferenceCatalog,
    placement: PlacementPlan,
    node_id: str,
    model_id: str,
    rate_rps: float,
    demand_quotas: Mapping[tuple[str, str], int],
) -> int:
    model = contract.model(model_id)
    for sm in model.sm_choices:
        context = capacity.model(model_id).context(sm)
        if context.raw_capacity_rps * INSS_CAPACITY_HEADROOM < rate_rps:
            continue
        slowdown = inss_mean_interference_bound(
            contract,
            interference,
            placement,
            node_id,
            model_id,
            sm,
            demand_quotas,
        )
        if (
            context.mean_ms * slowdown + contract.runtime.max_batch_wait_ms
            <= model.deadline_ms
        ):
            return sm
    return max(model.sm_choices)


def _declared_replica_rates(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    placement: PlacementPlan,
    requests: Sequence[EdgeRequest],
) -> Mapping[str, float]:
    tiers = {row.load_tier for row in requests}
    if len(tiers) != 1:
        raise EdgeResourcePlanError(
            "InSS provisioning requires one declared workload tier"
        )
    declared = demand_rates(contract, capacity, tiers.pop())
    return {
        model.model_id: sum(
            rate
            for (_, model_id), rate in declared.items()
            if model_id == model.model_id
        )
        / len(placement.nodes_for_model(model.model_id))
        for model in contract.models
    }


def build_resource_plan(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    interference: InterferenceCatalog,
    placement: PlacementPlan,
    requests: Sequence[EdgeRequest],
    mode: str,
) -> EdgeResourcePlan:
    if mode not in RESOURCE_PLAN_MODES:
        raise EdgeResourcePlanError(f"unknown resource plan mode: {mode}")
    validate_placement(contract, placement)
    if mode in {"adaptive", "exclusive"}:
        return EdgeResourcePlan(mode, ())
    duration = contract.workload.duration_seconds
    if not math.isfinite(duration) or duration <= 0.0:
        raise EdgeResourcePlanError("resource plan duration must be positive")
    # Provisioning is computed before the measured window.  Both JSAS-style
    # demand quotas and InSS-style interference-aware quotas therefore consume
    # declared rates, never realized request counts from the test trace.
    rates = _declared_replica_rates(
        contract, capacity, placement, requests
    )
    if mode == "demand_dynamic":
        demand_quotas = {
            (node.node_id, model_id): _linear_quota(
                contract,
                capacity,
                node.node_id,
                model_id,
                rates[model_id],
            )
            for node in contract.nodes
            for model_id in placement.models_for_node(node.node_id)
        }
    else:
        demand_quotas = {
            (node.node_id, model_id): _demand_quota(
                contract,
                capacity,
                model_id,
                rates[model_id],
                INSS_CAPACITY_HEADROOM,
            )
            for node in contract.nodes
            for model_id in placement.models_for_node(node.node_id)
        }
    rows = []
    for node in contract.nodes:
        for model_id in placement.models_for_node(node.node_id):
            if mode == "equal_static":
                selected = _equal_quota(
                    contract.model(model_id).sm_choices, node.physical_sm
                )
            elif mode == "demand_dynamic":
                selected = demand_quotas[(node.node_id, model_id)]
            else:
                selected = _interference_quota(
                    contract,
                    capacity,
                    interference,
                    placement,
                    node.node_id,
                    model_id,
                    rates[model_id],
                    demand_quotas,
                )
            if selected not in contract.model(model_id).sm_choices:
                raise EdgeResourcePlanError(
                    f"unprepared quota for {node.node_id}/{model_id}: {selected}"
                )
            rows.append(ResourceQuota(node.node_id, model_id, selected, rates[model_id]))
    return EdgeResourcePlan(
        mode,
        tuple(sorted(rows, key=lambda row: (row.node_id, row.model_id))),
    )


__all__ = (
    "EdgeResourcePlan",
    "EdgeResourcePlanError",
    "RESOURCE_PLAN_MODES",
    "ResourceQuota",
    "build_resource_plan",
    "inss_mean_interference_bound",
    "jsas_interference_bound",
)
