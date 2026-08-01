"""Typed, fail-closed manifests for N-way concurrency experiments."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from costm.naming import canonical_name


FULL_SM_COUNT = 80
KNOWN_LOADS = {"low", "nominal", "high", "overload"}
DEFAULT_UNDERCOMMIT_FLOOR_FRACTION = 0.70
MIN_UNDERCOMMIT_FLOOR_FRACTION = 0.40


class CaseManifestError(ValueError):
    """Raised when an experiment manifest is incomplete or inconsistent."""


@dataclass(frozen=True)
class ClientSpec:
    client_id: int
    arch: str
    role: str
    batchsize: int
    profile: str


@dataclass(frozen=True)
class LoadSpec:
    name: str
    rps_by_client: tuple[float, ...]


@dataclass(frozen=True)
class MechanismSpec:
    name: str
    kind: str
    sm_counts: tuple[int, ...]
    allow_bounded_oversubscription: bool = False
    allow_bounded_undercommit: bool = False
    undercommit_floor_fraction: float = DEFAULT_UNDERCOMMIT_FLOOR_FRACTION


@dataclass(frozen=True)
class MatrixManifest:
    name: str
    clients: tuple[ClientSpec, ...]
    loads: tuple[LoadSpec, ...]
    mechanisms: tuple[MechanismSpec, ...]
    repeats: tuple[int, ...]
    seeds: tuple[int, ...]
    warmup_requests: int
    measurement_seconds: float
    drain_seconds: float
    full_sm_count: int = FULL_SM_COUNT


@dataclass(frozen=True)
class SpatialPhase:
    name: str
    loads: tuple[str, str]
    sm_counts: tuple[int, int]


@dataclass(frozen=True)
class SpatialManifest:
    name: str
    policy: str
    groups: tuple[str, str]
    phases: tuple[SpatialPhase, ...]
    repeats: tuple[int, ...]
    seeds: tuple[int, ...]
    phase_seconds: float


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    suite: str
    mechanism: str
    load: str
    repeat: int
    seed: int
    output_relative: Path


def _read_object(path: Path) -> Mapping[str, Any]:
    selected = path.expanduser().resolve(strict=True)
    try:
        document = json.loads(selected.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CaseManifestError(f"invalid JSON manifest {selected}: {error}") from error
    if not isinstance(document, Mapping):
        raise CaseManifestError(f"manifest must be a JSON object: {selected}")
    if document.get("schema_version") != 1:
        raise CaseManifestError("manifest schema_version must be 1")
    return document


def _positive_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CaseManifestError(f"{field} must be a positive integer")
    return value


def _positive_float(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise CaseManifestError(f"{field} must be positive")
    return float(value)


def _string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CaseManifestError(f"{field} must be a non-empty string")
    return value


def _boolean(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise CaseManifestError(f"{field} must be a boolean")
    return value


def _sequence(value: object, field: str) -> Sequence[object]:
    if not isinstance(value, list) or not value:
        raise CaseManifestError(f"{field} must be a non-empty list")
    return value


def _repeats_and_seeds(document: Mapping[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    repeats = tuple(_positive_int(value, "repeat") for value in _sequence(document.get("repeats"), "repeats"))
    seeds = tuple(_positive_int(value, "seed") for value in _sequence(document.get("seeds"), "seeds"))
    if len(repeats) != len(seeds) or len(set(repeats)) != len(repeats):
        raise CaseManifestError("repeats and seeds must be unique aligned lists")
    if repeats != tuple(range(1, len(repeats) + 1)):
        raise CaseManifestError("repeats must be contiguous starting at 1")
    return repeats, seeds


def _sm_counts(
    value: object,
    field: str,
    *,
    full_sm_count: int = FULL_SM_COUNT,
    require_total: bool = True,
    require_integral_percentage: bool = True,
) -> tuple[int, ...]:
    counts = tuple(_positive_int(item, field) for item in _sequence(value, field))
    if any(count > full_sm_count for count in counts):
        raise CaseManifestError(f"{field} exceeds the {full_sm_count}-SM GPU")
    if require_integral_percentage and any(
        (count * 100) % full_sm_count != 0 for count in counts
    ):
        raise CaseManifestError(f"{field} contains a count without an integral MPS percentage")
    if require_total and sum(counts) != full_sm_count:
        raise CaseManifestError(f"{field} must sum to {full_sm_count}")
    return counts


def load_matrix_manifest(path: Path) -> MatrixManifest:
    document = _read_object(path)
    has_explicit_full_sm = "full_sm_count" in document
    full_sm_count = _positive_int(
        document.get("full_sm_count", FULL_SM_COUNT), "full_sm_count"
    )
    raw_clients = _sequence(document.get("clients"), "clients")
    clients: list[ClientSpec] = []
    for index, raw in enumerate(raw_clients):
        if not isinstance(raw, Mapping):
            raise CaseManifestError(f"client {index} must be an object")
        client_id = raw.get("client_id")
        if client_id != index:
            raise CaseManifestError("client IDs must be contiguous and ordered")
        clients.append(
            ClientSpec(
                client_id=index,
                arch=_string(raw.get("arch"), f"client {index} arch"),
                role=_string(raw.get("role"), f"client {index} role"),
                batchsize=_positive_int(raw.get("batchsize"), f"client {index} batchsize"),
                profile=_string(raw.get("profile"), f"client {index} profile"),
            )
        )
    expected_roles = ["BE"] * (len(clients) - 1) + ["HP"]
    if [client.role for client in clients] != expected_roles:
        raise CaseManifestError(f"client roles must be ordered {expected_roles}")

    loads: list[LoadSpec] = []
    for index, raw in enumerate(_sequence(document.get("loads"), "loads")):
        if not isinstance(raw, Mapping):
            raise CaseManifestError(f"load {index} must be an object")
        name = _string(raw.get("name"), f"load {index} name")
        if name not in KNOWN_LOADS or name in {load.name for load in loads}:
            raise CaseManifestError(f"unsupported or duplicate load name: {name}")
        raw_rates = _sequence(raw.get("rps_by_client"), f"load {name} rates")
        if len(raw_rates) != len(clients):
            raise CaseManifestError(f"load {name} must contain one rate per client")
        rates = tuple(_positive_float(value, f"load {name} rate") for value in raw_rates)
        loads.append(LoadSpec(name=name, rps_by_client=rates))

    mechanisms: list[MechanismSpec] = []
    for index, raw in enumerate(_sequence(document.get("mechanisms"), "mechanisms")):
        if not isinstance(raw, Mapping):
            raise CaseManifestError(f"mechanism {index} must be an object")
        name = canonical_name(_string(raw.get("name"), f"mechanism {index} name"))
        kind = canonical_name(_string(raw.get("kind"), f"mechanism {name} kind"))
        if name in {mechanism.name for mechanism in mechanisms}:
            raise CaseManifestError(f"duplicate mechanism name: {name}")
        allow_bounded_oversubscription = _boolean(
            raw.get("allow_bounded_oversubscription", False),
            f"mechanism {name} allow_bounded_oversubscription",
        )
        allow_bounded_undercommit = _boolean(
            raw.get("allow_bounded_undercommit", False),
            f"mechanism {name} allow_bounded_undercommit",
        )
        undercommit_floor_fraction = _positive_float(
            raw.get(
                "undercommit_floor_fraction",
                DEFAULT_UNDERCOMMIT_FLOOR_FRACTION,
            ),
            f"mechanism {name} undercommit_floor_fraction",
        )
        if (
            not math.isfinite(undercommit_floor_fraction)
            or not MIN_UNDERCOMMIT_FLOOR_FRACTION
            <= undercommit_floor_fraction
            <= DEFAULT_UNDERCOMMIT_FLOOR_FRACTION
        ):
            raise CaseManifestError(
                "undercommit_floor_fraction must be between "
                f"{MIN_UNDERCOMMIT_FLOOR_FRACTION:g} and "
                f"{DEFAULT_UNDERCOMMIT_FLOOR_FRACTION:g}"
            )
        if (
            "undercommit_floor_fraction" in raw
            and not allow_bounded_undercommit
        ):
            raise CaseManifestError(
                "undercommit_floor_fraction requires bounded MPS undercommit"
            )
        if allow_bounded_oversubscription and allow_bounded_undercommit:
            raise CaseManifestError(
                "bounded oversubscription and undercommit cannot be enabled together"
            )
        counts = _sm_counts(
            raw.get("sm_counts"),
            f"mechanism {name} sm_counts",
            full_sm_count=full_sm_count,
            require_total=not (
                allow_bounded_oversubscription or allow_bounded_undercommit
            ),
            # Legacy V100 manifests retain their strict integral-percentage gate.
            # Explicit non-80-SM matrices are certified against the actual SM
            # count by the MPS worker after CUDA context creation.
            require_integral_percentage=not has_explicit_full_sm,
        )
        if kind == "traditional-mps" and len(counts) != len(clients):
            raise CaseManifestError("traditional MPS requires one quota per client")
        if kind == "traditional-mps" and allow_bounded_oversubscription:
            total = sum(counts)
            maximum = int(full_sm_count * 1.05)
            if not full_sm_count < total <= maximum:
                raise CaseManifestError(
                    "bounded traditional MPS oversubscription must sum above "
                    f"{full_sm_count} and at most {maximum}"
                )
        if kind == "traditional-mps" and allow_bounded_undercommit:
            total = sum(counts)
            minimum = math.ceil(full_sm_count * undercommit_floor_fraction)
            if not minimum <= total < full_sm_count:
                raise CaseManifestError(
                    f"bounded traditional MPS undercommit must sum to at least {minimum} "
                    f"and below {full_sm_count}"
                )
        if kind != "traditional-mps":
            if allow_bounded_oversubscription or allow_bounded_undercommit:
                raise CaseManifestError(
                    "bounded over/undercommit is only supported for traditional MPS"
                )
            if len(counts) != 1:
                raise CaseManifestError(f"mechanism {name} requires one process-level quota")
        mechanisms.append(
            MechanismSpec(
                name=name,
                kind=kind,
                sm_counts=counts,
                allow_bounded_oversubscription=allow_bounded_oversubscription,
                allow_bounded_undercommit=allow_bounded_undercommit,
                undercommit_floor_fraction=undercommit_floor_fraction,
            )
        )

    repeats, seeds = _repeats_and_seeds(document)
    return MatrixManifest(
        name=canonical_name(_string(document.get("name"), "name")),
        clients=tuple(clients),
        loads=tuple(loads),
        mechanisms=tuple(mechanisms),
        repeats=repeats,
        seeds=seeds,
        warmup_requests=_positive_int(document.get("warmup_requests"), "warmup_requests"),
        measurement_seconds=_positive_float(document.get("measurement_seconds"), "measurement_seconds"),
        drain_seconds=_positive_float(document.get("drain_seconds"), "drain_seconds"),
        full_sm_count=full_sm_count,
    )


def load_spatial_manifest(path: Path) -> SpatialManifest:
    document = _read_object(path)
    raw_groups = _sequence(document.get("groups"), "groups")
    if len(raw_groups) != 2:
        raise CaseManifestError("spatial manifest requires exactly two groups")
    groups = tuple(_string(value, "group") for value in raw_groups)
    if len(set(groups)) != 2:
        raise CaseManifestError("spatial group IDs must be unique")
    phases: list[SpatialPhase] = []
    for index, raw in enumerate(_sequence(document.get("phases"), "phases")):
        if not isinstance(raw, Mapping):
            raise CaseManifestError(f"phase {index} must be an object")
        name = _string(raw.get("name"), f"phase {index} name")
        if name in {phase.name for phase in phases}:
            raise CaseManifestError(f"duplicate phase name: {name}")
        raw_loads = _sequence(raw.get("loads"), f"phase {name} loads")
        if len(raw_loads) != 2:
            raise CaseManifestError(f"phase {name} requires two loads")
        loads = tuple(_string(value, f"phase {name} load") for value in raw_loads)
        if any(load not in KNOWN_LOADS for load in loads):
            raise CaseManifestError(f"phase {name} contains an unsupported load")
        counts = _sm_counts(raw.get("sm_counts"), f"phase {name} sm_counts")
        if len(counts) != 2:
            raise CaseManifestError(f"phase {name} requires two SM counts")
        phases.append(
            SpatialPhase(
                name=name,
                loads=(loads[0], loads[1]),
                sm_counts=(counts[0], counts[1]),
            )
        )
    repeats, seeds = _repeats_and_seeds(document)
    return SpatialManifest(
        name=_string(document.get("name"), "name"),
        policy=_string(document.get("policy"), "policy"),
        groups=(groups[0], groups[1]),
        phases=tuple(phases),
        repeats=repeats,
        seeds=seeds,
        phase_seconds=_positive_float(document.get("phase_seconds"), "phase_seconds"),
    )


def build_run_plan(
    matrix: MatrixManifest, spatial_manifests: Sequence[SpatialManifest]
) -> tuple[RunSpec, ...]:
    """Expand a deterministic set of immutable output paths for all runs."""

    seed_by_repeat = dict(zip(matrix.repeats, matrix.seeds, strict=True))
    runs: list[RunSpec] = []
    nominal = next((load for load in matrix.loads if load.name == "nominal"), None)
    if nominal is None:
        raise CaseManifestError("matrix requires the nominal load for calibration")
    for client in matrix.clients:
        for repeat in matrix.repeats:
            run_id = f"calibration-{client.client_id}-{client.arch}-r{repeat:02d}"
            runs.append(
                RunSpec(
                    run_id=run_id,
                    suite="calibration",
                    mechanism="solo",
                    load="nominal",
                    repeat=repeat,
                    seed=seed_by_repeat[repeat],
                    output_relative=Path("calibration") / run_id,
                )
            )
    for mechanism in matrix.mechanisms:
        for load in matrix.loads:
            for repeat in matrix.repeats:
                run_id = f"static-{mechanism.name}-{load.name}-r{repeat:02d}"
                runs.append(
                    RunSpec(
                        run_id=run_id,
                        suite="static",
                        mechanism=mechanism.name,
                        load=load.name,
                        repeat=repeat,
                        seed=seed_by_repeat[repeat],
                        output_relative=Path("static") / run_id,
                    )
                )
    for manifest in spatial_manifests:
        if manifest.repeats != matrix.repeats or manifest.seeds != matrix.seeds:
            raise CaseManifestError(
                f"spatial manifest {manifest.name} repeat seeds differ from matrix"
            )
        for repeat in manifest.repeats:
            run_id = f"spatial-{manifest.policy}-r{repeat:02d}"
            runs.append(
                RunSpec(
                    run_id=run_id,
                    suite="spatial",
                    mechanism="costm",
                    load=manifest.policy,
                    repeat=repeat,
                    seed=seed_by_repeat[repeat],
                    output_relative=Path("spatial") / run_id,
                )
            )
    run_ids = [run.run_id for run in runs]
    outputs = [os.fspath(run.output_relative) for run in runs]
    if len(run_ids) != len(set(run_ids)) or len(outputs) != len(set(outputs)):
        raise CaseManifestError("expanded run IDs and output paths must be unique")
    return tuple(runs)
