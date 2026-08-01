"""Strict contract for the causal eight-node CoSTM edge simulator."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping


PLACEMENT_POLICIES = frozenset(("interference_aware", "load_only", "round_robin"))
STATE_POLICIES = frozenset(("partial_stale", "oracle_state", "local_only"))
INTERFERENCE_POLICIES = frozenset(
    ("directional", "confidence_aware", "symmetric", "none")
)
ROUTING_POLICIES = frozenset(
    ("marginal_cost", "least_queue", "local_only", "predicted_finish", "network_budget")
)
BATCHING_POLICIES = frozenset(("deadline", "fixed_timeout", "full_only"))
RESOURCE_POLICIES = frozenset(
    (
        "spatiotemporal",
        "risk_aware",
        "spatial_only",
        "temporal_only",
        "static_mps",
        "inss_coarse",
        "exclusive",
    )
)
SLO_POLICIES = frozenset(("deadline_aware", "work_aware", "fifo"))
ADMISSION_POLICIES = frozenset(("accept_all", "slo_guard"))
NETWORK_KINDS = frozenset(("ddl_ratio", "constant"))


class EdgeContractError(ValueError):
    """Raised when an edge experiment contract is incomplete or ambiguous."""


@dataclass(frozen=True)
class EdgeNode:
    node_id: str
    device_id: str
    cuda_device: int
    physical_sm: int
    memory_mb: int
    architecture: str


@dataclass(frozen=True)
class EdgeModel:
    model_id: str
    batch_size: int
    core: bool
    deadline_ms: float
    memory_mb: int
    sm_choices: tuple[int, ...]
    artifact: Path
    profile: Path


@dataclass(frozen=True)
class CatalogSpec:
    capacity: Path
    interference: Path


@dataclass(frozen=True)
class PlacementSettings:
    policy: str
    minimum_models: int
    maximum_models: int
    core_replicas: int
    extended_replicas: int
    load_weight: float
    interference_weight: float
    memory_weight: float
    distance_weight: float


@dataclass(frozen=True)
class StateSettings:
    policy: str
    epoch_ms: float
    dissemination_ms: float
    validity_ms: float


@dataclass(frozen=True)
class NetworkSettings:
    kind: str
    total_ms: float | None
    ddl_ratio: float | None
    request_fraction: float
    jitter_ms: float

    def offload_total_ms(self, minimum_ddl_ms: float) -> float:
        selected = (
            self.total_ms
            if self.kind == "constant"
            else minimum_ddl_ms * float(self.ddl_ratio)
        )
        assert selected is not None
        return selected


@dataclass(frozen=True)
class WorkloadSettings:
    duration_seconds: float
    load_tiers: tuple[float, ...]
    core_weight: float
    extended_weight: float
    node_multipliers: tuple[float, ...]
    minimum_models_per_ingress: int
    maximum_models_per_ingress: int
    seed: int


@dataclass(frozen=True)
class PolicySettings:
    placement: str
    state: str
    interference: str
    routing: str
    batching: str
    resource: str
    slo: str
    admission: str


@dataclass(frozen=True)
class RuntimeSettings:
    sm_choices: tuple[int, ...]
    max_batch_wait_ms: float
    hold_limit_ms: float
    context_switch_ms: float
    min_offload_gain_ms: float
    slo_penalty: float
    interference_cap: float
    capacity_target: float
    capacity_probe_seconds: float
    capacity_probe_iterations: int


@dataclass(frozen=True)
class ScenarioSettings:
    load_tiers: tuple[float, ...]
    default_rho: float
    default_network_total_ms: float
    default_ingress_cv: float
    ddl_rule_id: str
    pilot_seed: int
    preliminary_seed: int


@dataclass(frozen=True)
class EdgeContract:
    path: Path
    experiment_id: str
    seed: int
    nodes: tuple[EdgeNode, ...]
    models: tuple[EdgeModel, ...]
    catalogs: CatalogSpec
    placement: PlacementSettings
    state: StateSettings
    network: NetworkSettings
    workload: WorkloadSettings
    policies: PolicySettings
    runtime: RuntimeSettings
    scenario: ScenarioSettings

    def node(self, node_id: str) -> EdgeNode:
        try:
            return next(node for node in self.nodes if node.node_id == node_id)
        except StopIteration as error:
            raise EdgeContractError(f"unknown node: {node_id}") from error

    def model(self, model_id: str) -> EdgeModel:
        try:
            return next(model for model in self.models if model.model_id == model_id)
        except StopIteration as error:
            raise EdgeContractError(f"unknown model: {model_id}") from error

    @property
    def minimum_ddl_ms(self) -> float:
        return min(model.deadline_ms for model in self.models)

    @property
    def offload_total_ms(self) -> float:
        return self.network.offload_total_ms(self.minimum_ddl_ms)


def _object(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise EdgeContractError(f"{field} must be an object")
    return value


def _list(value: object, field: str) -> list[object]:
    if not isinstance(value, list) or not value:
        raise EdgeContractError(f"{field} must be a non-empty list")
    return value


def _strict(value: Mapping[str, object], fields: set[str], name: str) -> None:
    if set(value) != fields:
        raise EdgeContractError(
            f"{name} fields differ; missing={sorted(fields - set(value))}, "
            f"extra={sorted(set(value) - fields)}"
        )


def _string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EdgeContractError(f"{field} must be a non-empty string")
    return value.strip()


def _integer(value: object, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise EdgeContractError(f"{field} must be an integer >= {minimum}")
    return value


def _number(
    value: object,
    field: str,
    *,
    minimum: float = 0.0,
    maximum: float | None = None,
    strict_minimum: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EdgeContractError(f"{field} must be a finite number")
    selected = float(value)
    invalid_minimum = selected <= minimum if strict_minimum else selected < minimum
    if (
        not math.isfinite(selected)
        or invalid_minimum
        or (maximum is not None and selected > maximum)
    ):
        suffix = f" and <= {maximum}" if maximum is not None else ""
        comparator = ">" if strict_minimum else ">="
        raise EdgeContractError(
            f"{field} must be finite and {comparator} {minimum}{suffix}"
        )
    return selected


def _boolean(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise EdgeContractError(f"{field} must be boolean")
    return value


def _path(
    value: object, field: str, root: Path, *, directory: bool = False
) -> Path:
    selected = Path(_string(value, field)).expanduser()
    if not selected.is_absolute():
        selected = root / selected
    try:
        resolved = selected.resolve(strict=True)
    except OSError as error:
        raise EdgeContractError(f"{field} does not exist: {selected}") from error
    if resolved.is_dir() != directory:
        expected = "directory" if directory else "file"
        raise EdgeContractError(f"{field} must be a {expected}: {resolved}")
    return resolved


def _policy(value: object, field: str, allowed: frozenset[str]) -> str:
    selected = _string(value, field)
    if selected not in allowed:
        raise EdgeContractError(f"{field} must be one of {sorted(allowed)}")
    return selected


def _nodes(raw: object) -> tuple[EdgeNode, ...]:
    rows: list[EdgeNode] = []
    node_ids: set[str] = set()
    device_ids: set[str] = set()
    cuda_devices: set[int] = set()
    for index, item in enumerate(_list(raw, "nodes")):
        row = _object(item, f"nodes[{index}]")
        _strict(
            row,
            {
                "node_id",
                "device_id",
                "cuda_device",
                "physical_sm",
                "memory_mb",
                "architecture",
            },
            f"nodes[{index}]",
        )
        node = EdgeNode(
            node_id=_string(row["node_id"], f"nodes[{index}].node_id"),
            device_id=_string(row["device_id"], f"nodes[{index}].device_id"),
            cuda_device=_integer(row["cuda_device"], f"nodes[{index}].cuda_device"),
            physical_sm=_integer(row["physical_sm"], f"nodes[{index}].physical_sm", 1),
            memory_mb=_integer(row["memory_mb"], f"nodes[{index}].memory_mb", 1),
            architecture=_string(row["architecture"], f"nodes[{index}].architecture"),
        )
        if node.node_id in node_ids or node.device_id in device_ids:
            raise EdgeContractError("node_id and device_id must be unique")
        if node.cuda_device in cuda_devices:
            raise EdgeContractError("every node must map to a unique CUDA device")
        node_ids.add(node.node_id)
        device_ids.add(node.device_id)
        cuda_devices.add(node.cuda_device)
        rows.append(node)
    if len(rows) != 8:
        raise EdgeContractError("edge contract must contain exactly eight nodes")
    if cuda_devices != set(range(8)):
        raise EdgeContractError("CUDA devices must be exactly 0 through 7")
    if len({row.physical_sm for row in rows}) != 1:
        raise EdgeContractError("all emulated edge nodes must expose the same SM count")
    return tuple(rows)


def _models(raw: object, root: Path, physical_sm: int) -> tuple[EdgeModel, ...]:
    rows: list[EdgeModel] = []
    seen: set[str] = set()
    for index, item in enumerate(_list(raw, "models")):
        row = _object(item, f"models[{index}]")
        _strict(
            row,
            {
                "model_id",
                "batch_size",
                "core",
                "deadline_ms",
                "memory_mb",
                "sm_choices",
                "artifact",
                "profile",
            },
            f"models[{index}]",
        )
        sm_choices = tuple(
            _integer(value, f"models[{index}].sm_choices[{choice}]", 1)
            for choice, value in enumerate(
                _list(row["sm_choices"], f"models[{index}].sm_choices")
            )
        )
        if (
            tuple(sorted(set(sm_choices))) != sm_choices
            or not 3 <= len(sm_choices) <= 5
            or sm_choices[-1] > physical_sm
        ):
            raise EdgeContractError(
                f"models[{index}].sm_choices must contain 3-5 sorted unique legal values"
            )
        model = EdgeModel(
            model_id=_string(row["model_id"], f"models[{index}].model_id"),
            batch_size=_integer(row["batch_size"], f"models[{index}].batch_size", 1),
            core=_boolean(row["core"], f"models[{index}].core"),
            deadline_ms=_number(
                row["deadline_ms"],
                f"models[{index}].deadline_ms",
                strict_minimum=True,
            ),
            memory_mb=_integer(row["memory_mb"], f"models[{index}].memory_mb", 1),
            sm_choices=sm_choices,
            artifact=_path(
                row["artifact"], f"models[{index}].artifact", root, directory=True
            ),
            profile=_path(row["profile"], f"models[{index}].profile", root),
        )
        if model.model_id in seen:
            raise EdgeContractError(f"duplicate model_id: {model.model_id}")
        seen.add(model.model_id)
        rows.append(model)
    if len(rows) != 16:
        raise EdgeContractError("edge contract must contain exactly sixteen models")
    if sum(model.core for model in rows) != 7:
        raise EdgeContractError("exactly seven models must be marked core")
    return tuple(rows)


def load_edge_contract(path: Path) -> EdgeContract:
    """Load a schema-v4 contract and resolve all persistent evidence paths."""

    try:
        selected = path.expanduser().resolve(strict=True)
        document = json.loads(selected.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise EdgeContractError(f"invalid edge contract {path}: {error}") from error
    root = selected.parent
    document = _object(document, "contract")
    schema_version = document.get("schema_version")
    contract_fields = {
            "schema_version",
            "experiment_id",
            "seed",
            "nodes",
            "models",
            "catalogs",
            "placement",
            "state",
            "network",
            "workload",
            "policies",
            "runtime",
        }
    if schema_version == 5:
        contract_fields.add("scenario")
    _strict(document, contract_fields, "contract")
    if schema_version not in {4, 5}:
        raise EdgeContractError("schema_version must be 4 or 5")
    nodes = _nodes(document["nodes"])
    models = _models(document["models"], root, nodes[0].physical_sm)

    raw_catalogs = _object(document["catalogs"], "catalogs")
    _strict(raw_catalogs, {"capacity", "interference"}, "catalogs")
    catalogs = CatalogSpec(
        capacity=_path(raw_catalogs["capacity"], "catalogs.capacity", root),
        interference=_path(
            raw_catalogs["interference"], "catalogs.interference", root
        ),
    )

    raw_placement = _object(document["placement"], "placement")
    _strict(
        raw_placement,
        {
            "policy",
            "minimum_models",
            "maximum_models",
            "core_replicas",
            "extended_replicas",
            "load_weight",
            "interference_weight",
            "memory_weight",
            "distance_weight",
        },
        "placement",
    )
    placement = PlacementSettings(
        policy=_policy(raw_placement["policy"], "placement.policy", PLACEMENT_POLICIES),
        minimum_models=_integer(raw_placement["minimum_models"], "placement.minimum_models", 1),
        maximum_models=_integer(raw_placement["maximum_models"], "placement.maximum_models", 1),
        core_replicas=_integer(raw_placement["core_replicas"], "placement.core_replicas", 1),
        extended_replicas=_integer(
            raw_placement["extended_replicas"], "placement.extended_replicas", 1
        ),
        load_weight=_number(raw_placement["load_weight"], "placement.load_weight"),
        interference_weight=_number(
            raw_placement["interference_weight"], "placement.interference_weight"
        ),
        memory_weight=_number(raw_placement["memory_weight"], "placement.memory_weight"),
        distance_weight=_number(
            raw_placement["distance_weight"], "placement.distance_weight"
        ),
    )
    if not 3 <= placement.minimum_models <= placement.maximum_models <= 8:
        raise EdgeContractError("placement model bounds must satisfy 3 <= min <= max <= 8")
    if placement.core_replicas > 8 or placement.extended_replicas > 8:
        raise EdgeContractError("replica counts cannot exceed the node count")

    raw_state = _object(document["state"], "state")
    _strict(raw_state, {"policy", "epoch_ms", "dissemination_ms", "validity_ms"}, "state")
    state = StateSettings(
        policy=_policy(raw_state["policy"], "state.policy", STATE_POLICIES),
        epoch_ms=_number(raw_state["epoch_ms"], "state.epoch_ms", strict_minimum=True),
        dissemination_ms=_number(raw_state["dissemination_ms"], "state.dissemination_ms"),
        validity_ms=_number(raw_state["validity_ms"], "state.validity_ms", strict_minimum=True),
    )
    if state.validity_ms < state.dissemination_ms:
        raise EdgeContractError("state validity must cover dissemination delay")

    raw_network = _object(document["network"], "network")
    _strict(
        raw_network,
        {"kind", "total_ms", "ddl_ratio", "request_fraction", "jitter_ms"},
        "network",
    )
    network_kind = _policy(raw_network["kind"], "network.kind", NETWORK_KINDS)
    total_ms = (
        None
        if raw_network["total_ms"] is None
        else _number(raw_network["total_ms"], "network.total_ms", strict_minimum=True)
    )
    ddl_ratio = (
        None
        if raw_network["ddl_ratio"] is None
        else _number(raw_network["ddl_ratio"], "network.ddl_ratio", strict_minimum=True)
    )
    if (network_kind == "constant") != (total_ms is not None) or (
        network_kind == "ddl_ratio"
    ) != (ddl_ratio is not None):
        raise EdgeContractError("network kind must select exactly one delay value")
    network = NetworkSettings(
        kind=network_kind,
        total_ms=total_ms,
        ddl_ratio=ddl_ratio,
        request_fraction=_number(
            raw_network["request_fraction"],
            "network.request_fraction",
            maximum=1.0,
        ),
        jitter_ms=_number(raw_network["jitter_ms"], "network.jitter_ms"),
    )

    raw_workload = _object(document["workload"], "workload")
    _strict(
        raw_workload,
        {
            "duration_seconds",
            "load_tiers",
            "core_weight",
            "extended_weight",
            "node_multipliers",
            "minimum_models_per_ingress",
            "maximum_models_per_ingress",
            "seed",
        },
        "workload",
    )
    load_tiers = tuple(
        _number(value, f"workload.load_tiers[{index}]", strict_minimum=True)
        for index, value in enumerate(_list(raw_workload["load_tiers"], "workload.load_tiers"))
    )
    multipliers = tuple(
        _number(value, f"workload.node_multipliers[{index}]", strict_minimum=True)
        for index, value in enumerate(
            _list(raw_workload["node_multipliers"], "workload.node_multipliers")
        )
    )
    if len(multipliers) != len(nodes):
        raise EdgeContractError("workload must provide one multiplier per node")
    workload = WorkloadSettings(
        duration_seconds=_number(
            raw_workload["duration_seconds"],
            "workload.duration_seconds",
            strict_minimum=True,
        ),
        load_tiers=load_tiers,
        core_weight=_number(raw_workload["core_weight"], "workload.core_weight", strict_minimum=True),
        extended_weight=_number(
            raw_workload["extended_weight"], "workload.extended_weight", strict_minimum=True
        ),
        node_multipliers=multipliers,
        minimum_models_per_ingress=_integer(
            raw_workload["minimum_models_per_ingress"],
            "workload.minimum_models_per_ingress",
            1,
        ),
        maximum_models_per_ingress=_integer(
            raw_workload["maximum_models_per_ingress"],
            "workload.maximum_models_per_ingress",
            1,
        ),
        seed=_integer(raw_workload["seed"], "workload.seed"),
    )
    if not (
        placement.maximum_models < workload.minimum_models_per_ingress
        <= workload.maximum_models_per_ingress
        < len(models)
    ):
        raise EdgeContractError(
            "ingress model bounds must exceed placement max and remain below catalog size"
        )

    if schema_version == 5:
        raw_scenario = _object(document["scenario"], "scenario")
        _strict(
            raw_scenario,
            {
                "load_tiers",
                "default_rho",
                "default_network_total_ms",
                "default_ingress_cv",
                "ddl_rule_id",
                "pilot_seed",
                "preliminary_seed",
            },
            "scenario",
        )
        scenario_load_tiers = tuple(
            _number(value, f"scenario.load_tiers[{index}]", strict_minimum=True)
            for index, value in enumerate(
                _list(raw_scenario["load_tiers"], "scenario.load_tiers")
            )
        )
        scenario = ScenarioSettings(
            load_tiers=scenario_load_tiers,
            default_rho=_number(
                raw_scenario["default_rho"], "scenario.default_rho", strict_minimum=True
            ),
            default_network_total_ms=_number(
                raw_scenario["default_network_total_ms"],
                "scenario.default_network_total_ms",
                strict_minimum=True,
            ),
            default_ingress_cv=_number(
                raw_scenario["default_ingress_cv"], "scenario.default_ingress_cv"
            ),
            ddl_rule_id=_string(raw_scenario["ddl_rule_id"], "scenario.ddl_rule_id"),
            pilot_seed=_integer(raw_scenario["pilot_seed"], "scenario.pilot_seed"),
            preliminary_seed=_integer(
                raw_scenario["preliminary_seed"], "scenario.preliminary_seed"
            ),
        )
        if scenario.load_tiers != workload.load_tiers:
            raise EdgeContractError("scenario and workload load tiers differ")
        if scenario.default_rho not in scenario.load_tiers:
            raise EdgeContractError("scenario default rho is outside the load grid")
        if scenario.pilot_seed == scenario.preliminary_seed:
            raise EdgeContractError("pilot and preliminary seeds must differ")
    else:
        scenario = ScenarioSettings(
            load_tiers=workload.load_tiers,
            default_rho=(0.6 if 0.6 in workload.load_tiers else workload.load_tiers[0]),
            default_network_total_ms=network.offload_total_ms(
                min(model.deadline_ms for model in models)
            ),
            default_ingress_cv=0.0,
            ddl_rule_id="legacy_unspecified",
            pilot_seed=workload.seed,
            preliminary_seed=workload.seed,
        )

    raw_policies = _object(document["policies"], "policies")
    policy_fields = {
        "placement",
        "state",
        "interference",
        "routing",
        "batching",
        "resource",
        "slo",
        "admission",
    }
    _strict(raw_policies, policy_fields, "policies")
    policies = PolicySettings(
        placement=_policy(raw_policies["placement"], "policies.placement", PLACEMENT_POLICIES),
        state=_policy(raw_policies["state"], "policies.state", STATE_POLICIES),
        interference=_policy(
            raw_policies["interference"], "policies.interference", INTERFERENCE_POLICIES
        ),
        routing=_policy(raw_policies["routing"], "policies.routing", ROUTING_POLICIES),
        batching=_policy(raw_policies["batching"], "policies.batching", BATCHING_POLICIES),
        resource=_policy(raw_policies["resource"], "policies.resource", RESOURCE_POLICIES),
        slo=_policy(raw_policies["slo"], "policies.slo", SLO_POLICIES),
        admission=_policy(raw_policies["admission"], "policies.admission", ADMISSION_POLICIES),
    )
    if policies.placement != placement.policy or policies.state != state.policy:
        raise EdgeContractError("placement/state policy selectors must agree across sections")

    raw_runtime = _object(document["runtime"], "runtime")
    _strict(
        raw_runtime,
        {
            "sm_choices",
            "max_batch_wait_ms",
            "hold_limit_ms",
            "context_switch_ms",
            "min_offload_gain_ms",
            "slo_penalty",
            "interference_cap",
            "capacity_target",
            "capacity_probe_seconds",
            "capacity_probe_iterations",
        },
        "runtime",
    )
    sm_choices = tuple(
        _integer(value, f"runtime.sm_choices[{index}]", 1)
        for index, value in enumerate(_list(raw_runtime["sm_choices"], "runtime.sm_choices"))
    )
    if tuple(sorted(set(sm_choices))) != sm_choices:
        raise EdgeContractError("runtime.sm_choices must be sorted and unique")
    physical_sm = nodes[0].physical_sm
    if sm_choices[-1] != physical_sm or any(value > physical_sm for value in sm_choices):
        raise EdgeContractError("SM choices must terminate at the physical SM count")
    runtime = RuntimeSettings(
        sm_choices=sm_choices,
        max_batch_wait_ms=_number(
            raw_runtime["max_batch_wait_ms"], "runtime.max_batch_wait_ms", strict_minimum=True
        ),
        hold_limit_ms=_number(
            raw_runtime["hold_limit_ms"], "runtime.hold_limit_ms", strict_minimum=True
        ),
        context_switch_ms=_number(raw_runtime["context_switch_ms"], "runtime.context_switch_ms"),
        min_offload_gain_ms=_number(
            raw_runtime["min_offload_gain_ms"], "runtime.min_offload_gain_ms"
        ),
        slo_penalty=_number(raw_runtime["slo_penalty"], "runtime.slo_penalty"),
        interference_cap=_number(
            raw_runtime["interference_cap"],
            "runtime.interference_cap",
            minimum=1.0,
        ),
        capacity_target=_number(
            raw_runtime["capacity_target"],
            "runtime.capacity_target",
            maximum=1.0,
            strict_minimum=True,
        ),
        capacity_probe_seconds=_number(
            raw_runtime["capacity_probe_seconds"],
            "runtime.capacity_probe_seconds",
            strict_minimum=True,
        ),
        capacity_probe_iterations=_integer(
            raw_runtime["capacity_probe_iterations"],
            "runtime.capacity_probe_iterations",
            1,
        ),
    )
    candidate_set = set(runtime.sm_choices)
    for model in models:
        if not set(model.sm_choices) <= candidate_set:
            raise EdgeContractError(
                f"model SM choices are outside runtime candidates for {model.model_id}"
            )

    return EdgeContract(
        path=selected,
        experiment_id=_string(document["experiment_id"], "experiment_id"),
        seed=_integer(document["seed"], "seed"),
        nodes=nodes,
        models=models,
        catalogs=catalogs,
        placement=placement,
        state=state,
        network=network,
        workload=workload,
        policies=policies,
        runtime=runtime,
        scenario=scenario,
    )


__all__ = (
    "ADMISSION_POLICIES",
    "BATCHING_POLICIES",
    "CatalogSpec",
    "EdgeContract",
    "EdgeContractError",
    "EdgeModel",
    "EdgeNode",
    "INTERFERENCE_POLICIES",
    "NETWORK_KINDS",
    "NetworkSettings",
    "PLACEMENT_POLICIES",
    "PlacementSettings",
    "PolicySettings",
    "RESOURCE_POLICIES",
    "ROUTING_POLICIES",
    "RuntimeSettings",
    "ScenarioSettings",
    "SLO_POLICIES",
    "STATE_POLICIES",
    "StateSettings",
    "WorkloadSettings",
    "load_edge_contract",
)
