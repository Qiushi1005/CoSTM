"""Pure-data contract for the continuous N=3 v3 experiment."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence, TypeVar


FULL_SM_COUNT = 80
GROUPS = ("group_a", "group_b")
PHASES = ("phase_a", "phase_b", "phase_c")
CLIENT_CONTRACT = (
    (0, "mobilenet_v2", "BE", 4),
    (1, "resnet101", "BE", 4),
    (2, "resnet50", "HP", 4),
)
LOAD_CONTRACT = (
    ("cool", (5.0, 5.0, 10.0)),
    ("hot", (15.0, 15.0, 30.0)),
)
PHASE_LOAD_CONTRACT = (
    ("phase_a", ("hot", "cool")),
    ("phase_b", ("cool", "hot")),
    ("phase_c", ("hot", "cool")),
)
POLICY_CONTRACT = (
    ("fixed40_calibrated", "calibrated", ((40, 40), (40, 40), (40, 40))),
    (
        "dynamic56_24_uncalibrated",
        "uncalibrated",
        ((56, 24), (24, 56), (56, 24)),
    ),
    (
        "dynamic56_24_calibrated",
        "calibrated",
        ((56, 24), (24, 56), (56, 24)),
    ),
)


class ContinuousV3Error(ValueError):
    """Raised when the fixed continuous-v3 contract is violated."""


@dataclass(frozen=True)
class ClientSpec:
    client_id: int
    model: str
    role: str
    batch_size: int
    source_profile: str


@dataclass(frozen=True)
class LoadSpec:
    name: str
    rps_by_client: tuple[float, ...]


@dataclass(frozen=True)
class PhaseSpec:
    name: str
    load_by_group: tuple[str, str]

    def load_for(self, group: str) -> str:
        return self.load_by_group[_index(GROUPS, group, "group")]


@dataclass(frozen=True)
class PolicySpec:
    name: str
    profile_mode: str
    sm_by_phase: tuple[tuple[int, int], ...]

    def requested_sm(self, group: str, phase: str) -> int:
        phase_index = _index(PHASES, phase, "phase")
        group_index = _index(GROUPS, group, "group")
        return self.sm_by_phase[phase_index][group_index]


@dataclass(frozen=True)
class ManifestKey:
    group: str
    phase: str
    repeat: int


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    policy: PolicySpec
    repeat: int
    seed: int
    manifest_keys: tuple[ManifestKey, ...]

    def requested_sm(self, group: str, phase: str) -> int:
        return self.policy.requested_sm(group, phase)

    def profile_mode(self, group: str, phase: str) -> str:
        self.requested_sm(group, phase)
        return self.policy.profile_mode


@dataclass(frozen=True)
class ContinuousV3Manifest:
    name: str
    clients: tuple[ClientSpec, ...]
    loads: tuple[LoadSpec, ...]
    groups: tuple[str, str]
    phases: tuple[PhaseSpec, ...]
    policies: tuple[PolicySpec, ...]
    repeats: tuple[int, ...]
    seeds: tuple[int, ...]
    phase_seconds: float

    def phase(self, name: str) -> PhaseSpec:
        return _named(self.phases, name, "phase")

    def policy(self, name: str) -> PolicySpec:
        return _named(self.policies, name, "policy")

    def requested_sm(self, policy: str, group: str, phase: str) -> int:
        return self.policy(policy).requested_sm(group, phase)

    def profile_mode(self, policy: str, group: str, phase: str) -> str:
        selected = self.policy(policy)
        selected.requested_sm(group, phase)
        return selected.profile_mode


T = TypeVar("T")


def _index(values: tuple[str, ...], value: str, field: str) -> int:
    try:
        return values.index(value)
    except ValueError as error:
        raise ContinuousV3Error(f"unknown {field}: {value}") from error


def _named(items: Sequence[T], name: str, field: str) -> T:
    for item in items:
        if getattr(item, "name") == name:
            return item
    raise ContinuousV3Error(f"unknown {field}: {name}")


def _object(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContinuousV3Error(f"{field} must be an object")
    return value


def _list(value: object, field: str) -> Sequence[object]:
    if not isinstance(value, list):
        raise ContinuousV3Error(f"{field} must be a list")
    return value


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContinuousV3Error(f"{field} must be a non-empty string")
    return value


def _positive_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContinuousV3Error(f"{field} must be a positive integer")
    return value


def _client_id(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContinuousV3Error(f"{field} must be a nonnegative integer")
    return value


def _rates(value: object, field: str) -> tuple[float, ...]:
    rates: list[float] = []
    for item in _list(value, field):
        if isinstance(item, bool) or not isinstance(item, (int, float)) or item <= 0:
            raise ContinuousV3Error(f"{field} must contain positive rates")
        rates.append(float(item))
    return tuple(rates)


def _exact_keys(raw: Mapping[str, Any], expected: tuple[str, ...], field: str) -> None:
    if set(raw) != set(expected):
        raise ContinuousV3Error(f"{field} keys must be exactly {expected}")


def _parse_clients(document: Mapping[str, Any]) -> tuple[ClientSpec, ...]:
    clients = tuple(
        ClientSpec(
            client_id=_client_id(raw.get("client_id"), f"client {index} id"),
            model=_text(raw.get("model"), f"client {index} model"),
            role=_text(raw.get("role"), f"client {index} role"),
            batch_size=_positive_int(
                raw.get("batch_size"), f"client {index} batch_size"
            ),
            source_profile=_text(
                raw.get("source_profile"), f"client {index} source_profile"
            ),
        )
        for index, value in enumerate(_list(document.get("clients"), "clients"))
        for raw in (_object(value, f"client {index}"),)
    )
    actual = tuple(
        (client.client_id, client.model, client.role, client.batch_size)
        for client in clients
    )
    if actual != CLIENT_CONTRACT:
        raise ContinuousV3Error(f"clients must be exactly {CLIENT_CONTRACT}")
    return clients


def _parse_loads(document: Mapping[str, Any]) -> tuple[LoadSpec, ...]:
    loads = tuple(
        LoadSpec(
            name=_text(raw.get("name"), f"load {index} name"),
            rps_by_client=_rates(
                raw.get("rps_by_client"), f"load {index} rps_by_client"
            ),
        )
        for index, value in enumerate(_list(document.get("loads"), "loads"))
        for raw in (_object(value, f"load {index}"),)
    )
    if tuple((load.name, load.rps_by_client) for load in loads) != LOAD_CONTRACT:
        raise ContinuousV3Error(f"loads must be exactly {LOAD_CONTRACT}")
    return loads


def _parse_phases(document: Mapping[str, Any]) -> tuple[PhaseSpec, ...]:
    phases: list[PhaseSpec] = []
    for index, value in enumerate(_list(document.get("phases"), "phases")):
        raw = _object(value, f"phase {index}")
        name = _text(raw.get("name"), f"phase {index} name")
        load_by_group = _object(raw.get("load_by_group"), f"phase {name} loads")
        _exact_keys(load_by_group, GROUPS, f"phase {name} load_by_group")
        phases.append(
            PhaseSpec(
                name=name,
                load_by_group=tuple(
                    _text(load_by_group[group], f"phase {name} {group}")
                    for group in GROUPS
                ),
            )
        )
    result = tuple(phases)
    if tuple((phase.name, phase.load_by_group) for phase in result) != PHASE_LOAD_CONTRACT:
        raise ContinuousV3Error(f"phase loads must be exactly {PHASE_LOAD_CONTRACT}")
    return result


def _parse_policies(document: Mapping[str, Any]) -> tuple[PolicySpec, ...]:
    policies: list[PolicySpec] = []
    for index, value in enumerate(_list(document.get("policies"), "policies")):
        raw = _object(value, f"policy {index}")
        name = _text(raw.get("name"), f"policy {index} name")
        mode = _text(raw.get("profile_mode"), f"policy {name} profile_mode")
        sm_by_phase = _object(raw.get("sm_by_phase"), f"policy {name} sm_by_phase")
        _exact_keys(sm_by_phase, PHASES, f"policy {name} sm_by_phase")
        layout: list[tuple[int, int]] = []
        for phase in PHASES:
            by_group = _object(sm_by_phase[phase], f"policy {name} {phase}")
            _exact_keys(by_group, GROUPS, f"policy {name} {phase}")
            counts = tuple(
                _positive_int(by_group[group], f"policy {name} {phase} {group}")
                for group in GROUPS
            )
            if sum(counts) != FULL_SM_COUNT:
                raise ContinuousV3Error(
                    f"policy {name} {phase} SM counts must sum to {FULL_SM_COUNT}"
                )
            layout.append(counts)
        policies.append(PolicySpec(name, mode, tuple(layout)))
    result = tuple(policies)
    actual = tuple(
        (policy.name, policy.profile_mode, policy.sm_by_phase) for policy in result
    )
    if actual != POLICY_CONTRACT:
        raise ContinuousV3Error(f"policies must be exactly {POLICY_CONTRACT}")
    return result


def load_manifest(path: Path, *, phase_seconds: float | None = None) -> ContinuousV3Manifest:
    """Load and validate the fixed continuous-v3 manifest."""

    selected = path.expanduser().resolve(strict=True)
    try:
        document = json.loads(selected.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContinuousV3Error(f"invalid manifest {selected}: {error}") from error
    document = _object(document, "manifest")
    if isinstance(document.get("schema_version"), bool) or document.get(
        "schema_version"
    ) != 1:
        raise ContinuousV3Error("schema_version must be 1")
    groups = tuple(
        _text(value, "group") for value in _list(document.get("groups"), "groups")
    )
    if groups != GROUPS:
        raise ContinuousV3Error(f"groups must be exactly {GROUPS}")
    repeats = tuple(
        _positive_int(value, "repeat")
        for value in _list(document.get("repeats"), "repeats")
    )
    seeds = tuple(
        _positive_int(value, "seed")
        for value in _list(document.get("seeds"), "seeds")
    )
    if repeats != (1, 2, 3) or seeds != (1701, 1702, 1703):
        raise ContinuousV3Error("repeats/seeds must be 1..3 paired with 1701..1703")
    configured_phase_seconds = document.get("phase_seconds")
    if isinstance(configured_phase_seconds, bool) or configured_phase_seconds != 30:
        raise ContinuousV3Error("phase_seconds must be 30")
    selected_phase_seconds = (
        float(configured_phase_seconds) if phase_seconds is None else phase_seconds
    )
    if (
        isinstance(selected_phase_seconds, bool)
        or not isinstance(selected_phase_seconds, (int, float))
        or selected_phase_seconds <= 0
        or selected_phase_seconds > configured_phase_seconds
    ):
        raise ContinuousV3Error("phase_seconds override must be within (0, 30]")
    return ContinuousV3Manifest(
        name=_text(document.get("name"), "name"),
        clients=_parse_clients(document),
        loads=_parse_loads(document),
        groups=(groups[0], groups[1]),
        phases=_parse_phases(document),
        policies=_parse_policies(document),
        repeats=repeats,
        seeds=seeds,
        phase_seconds=float(selected_phase_seconds),
    )


def build_run_plan(manifest: ContinuousV3Manifest) -> tuple[RunSpec, ...]:
    """Expand nine paired runs with identity-shared arrival keys."""

    keys = {
        (group, phase.name, repeat): ManifestKey(group, phase.name, repeat)
        for repeat in manifest.repeats
        for phase in manifest.phases
        for group in manifest.groups
    }
    runs = tuple(
        RunSpec(
            run_id=f"continuous-{policy.name}-r{repeat:02d}",
            policy=policy,
            repeat=repeat,
            seed=seed,
            manifest_keys=tuple(
                keys[group, phase.name, repeat]
                for phase in manifest.phases
                for group in manifest.groups
            ),
        )
        for repeat, seed in zip(manifest.repeats, manifest.seeds, strict=True)
        for policy in manifest.policies
    )
    if len(runs) != 9 or len({run.run_id for run in runs}) != 9:
        raise ContinuousV3Error("continuous v3 must expand to nine unique runs")
    return runs
