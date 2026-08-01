"""Validated capacity and directional-interference evidence for edge scheduling."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import fmean
from typing import Iterable, Mapping, Sequence

from costm.experiments.metrics import percentile

from .contracts import EdgeContract, EdgeModel


PROVENANCE = frozenset(("measured", "interpolated", "modeled"))
MEASURED_INTERFERENCE_FIELDS = (
    "victim_model",
    "corunner_model",
    "victim_sm",
    "corunner_sm",
    "samples",
    "mean_slowdown",
    "p95_slowdown",
)


class EdgeProfileError(ValueError):
    """Raised when profile evidence cannot support an experiment."""


@dataclass(frozen=True)
class CapacityContext:
    sm: int
    samples_ms: tuple[float, ...]
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    raw_capacity_rps: float


@dataclass(frozen=True)
class ModelCapacity:
    model_id: str
    batch_size: int
    core: bool
    deadline_ms: float
    memory_mb: int
    slo_capacity_rps: float
    contexts: tuple[CapacityContext, ...]

    def context(self, sm: int) -> CapacityContext:
        try:
            return next(row for row in self.contexts if row.sm == sm)
        except StopIteration as error:
            raise EdgeProfileError(f"{self.model_id} has no {sm}-SM capacity") from error


@dataclass(frozen=True)
class CapacityCatalog:
    path: Path
    architecture: str
    physical_sm: int
    target_attainment: float
    probe_seconds: float
    models: tuple[ModelCapacity, ...]

    def model(self, model_id: str) -> ModelCapacity:
        try:
            return next(row for row in self.models if row.model_id == model_id)
        except StopIteration as error:
            raise EdgeProfileError(f"capacity has no model {model_id}") from error


@dataclass(frozen=True)
class InterferenceCell:
    victim_model: str
    corunner_model: str
    victim_sm: int
    corunner_sm: int
    samples: int
    mean_slowdown: float
    p95_slowdown: float
    provenance: str


@dataclass(frozen=True)
class InterferenceEstimate:
    mean_slowdown: float
    tail_slowdown: float
    provenance: str

    @property
    def slowdown(self) -> float:
        return self.tail_slowdown


@dataclass(frozen=True)
class InterferenceCatalog:
    path: Path
    architecture: str
    physical_sm: int
    cap: float
    cells: tuple[InterferenceCell, ...]

    def _exact(
        self, victim_model: str, corunner_model: str, victim_sm: int, corunner_sm: int
    ) -> InterferenceCell | None:
        return next(
            (
                row
                for row in self.cells
                if row.victim_model == victim_model
                and row.corunner_model == corunner_model
                and row.victim_sm == victim_sm
                and row.corunner_sm == corunner_sm
            ),
            None,
        )

    def estimate(
        self,
        victim_model: str,
        corunner_model: str,
        victim_sm: int,
        corunner_sm: int,
        policy: str = "directional",
    ) -> InterferenceEstimate:
        if policy == "none" or victim_model == corunner_model:
            return InterferenceEstimate(1.0, 1.0, "disabled")
        if policy not in {"directional", "confidence_aware", "symmetric"}:
            raise EdgeProfileError(f"unknown interference policy: {policy}")
        direct = self._exact(victim_model, corunner_model, victim_sm, corunner_sm)
        if direct is None:
            raise EdgeProfileError(
                "interference catalog lacks "
                f"{victim_model}<-{corunner_model}@{victim_sm}+{corunner_sm}"
            )
        if policy in {"directional", "confidence_aware"}:
            tail = direct.p95_slowdown
            if policy == "confidence_aware" and direct.provenance != "measured":
                margin = 1.12 if direct.provenance == "modeled" else 1.06
                tail = min(self.cap, 1.0 + (tail - 1.0) * margin)
            return InterferenceEstimate(
                direct.mean_slowdown,
                tail,
                direct.provenance,
            )
        reverse = self._exact(corunner_model, victim_model, corunner_sm, victim_sm)
        if reverse is None:
            raise EdgeProfileError("symmetric policy requires the reverse interference cell")
        provenance = (
            direct.provenance
            if direct.provenance == reverse.provenance
            else "interpolated"
        )
        return InterferenceEstimate(
            min(self.cap, (direct.mean_slowdown + reverse.mean_slowdown) / 2.0),
            min(self.cap, (direct.p95_slowdown + reverse.p95_slowdown) / 2.0),
            provenance,
        )


def _json(path: Path, name: str) -> tuple[Path, Mapping[str, object]]:
    try:
        selected = path.expanduser().resolve(strict=True)
        document = json.loads(selected.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise EdgeProfileError(f"invalid {name} {path}: {error}") from error
    if not isinstance(document, Mapping):
        raise EdgeProfileError(f"{name} root must be an object")
    return selected, document


def _strict(value: Mapping[str, object], fields: set[str], name: str) -> None:
    if set(value) != fields:
        raise EdgeProfileError(
            f"{name} fields differ; missing={sorted(fields - set(value))}, "
            f"extra={sorted(set(value) - fields)}"
        )


def _list(value: object, field: str) -> list[object]:
    if not isinstance(value, list) or not value:
        raise EdgeProfileError(f"{field} must be a non-empty list")
    return value


def _string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EdgeProfileError(f"{field} must be a non-empty string")
    return value.strip()


def _integer(value: object, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise EdgeProfileError(f"{field} must be an integer >= {minimum}")
    return value


def _number(
    value: object,
    field: str,
    *,
    minimum: float = 0.0,
    maximum: float | None = None,
    strict: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EdgeProfileError(f"{field} must be a finite number")
    selected = float(value)
    below = selected <= minimum if strict else selected < minimum
    if not math.isfinite(selected) or below or (
        maximum is not None and selected > maximum
    ):
        raise EdgeProfileError(f"{field} is outside its valid range")
    return selected


def _boolean(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise EdgeProfileError(f"{field} must be boolean")
    return value


def _positive_samples(value: object, field: str) -> tuple[float, ...]:
    rows = _list(value, field)
    return tuple(_number(item, field, strict=True) for item in rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_capacity_catalog(path: Path, contract: EdgeContract | None = None) -> CapacityCatalog:
    selected, document = _json(path, "capacity catalog")
    _strict(
        document,
        {
            "schema_version",
            "kind",
            "architecture",
            "physical_sm",
            "target_attainment",
            "probe_seconds",
            "models",
        },
        "capacity catalog",
    )
    if document["schema_version"] != 1 or document["kind"] != "costm_edge_capacity":
        raise EdgeProfileError("unsupported capacity catalog identity")
    physical_sm = _integer(document["physical_sm"], "physical_sm", 1)
    models: list[ModelCapacity] = []
    seen_models: set[str] = set()
    for index, raw_model in enumerate(_list(document["models"], "models")):
        row = raw_model if isinstance(raw_model, Mapping) else {}
        _strict(
            row,
            {
                "model_id",
                "batch_size",
                "core",
                "deadline_ms",
                "memory_mb",
                "slo_capacity_rps",
                "profile_sha256",
                "contexts",
            },
            f"models[{index}]",
        )
        model_id = _string(row["model_id"], f"models[{index}].model_id")
        if model_id in seen_models:
            raise EdgeProfileError(f"duplicate capacity model {model_id}")
        seen_models.add(model_id)
        contexts: list[CapacityContext] = []
        seen_sm: set[int] = set()
        batch_size = _integer(row["batch_size"], f"models[{index}].batch_size", 1)
        for context_index, raw_context in enumerate(
            _list(row["contexts"], f"models[{index}].contexts")
        ):
            context = raw_context if isinstance(raw_context, Mapping) else {}
            _strict(
                context,
                {
                    "sm",
                    "samples_ms",
                    "mean_ms",
                    "p50_ms",
                    "p95_ms",
                    "p99_ms",
                    "raw_capacity_rps",
                },
                f"models[{index}].contexts[{context_index}]",
            )
            sm = _integer(context["sm"], "sm", 1)
            if sm in seen_sm or sm > physical_sm:
                raise EdgeProfileError(f"invalid duplicate/out-of-range SM for {model_id}")
            seen_sm.add(sm)
            samples = _positive_samples(context["samples_ms"], "samples_ms")
            expected = {
                "mean_ms": fmean(samples),
                "p50_ms": percentile(samples, 0.50),
                "p95_ms": percentile(samples, 0.95),
                "p99_ms": percentile(samples, 0.99),
                "raw_capacity_rps": batch_size * 1000.0 / percentile(samples, 0.95),
            }
            values = {
                key: _number(context[key], key, strict=True) for key in expected
            }
            if any(
                not math.isclose(values[key], expected[key], rel_tol=1e-6, abs_tol=1e-9)
                for key in expected
            ):
                raise EdgeProfileError(f"derived capacity statistics differ for {model_id}@{sm}")
            contexts.append(
                CapacityContext(
                    sm=sm,
                    samples_ms=samples,
                    mean_ms=values["mean_ms"],
                    p50_ms=values["p50_ms"],
                    p95_ms=values["p95_ms"],
                    p99_ms=values["p99_ms"],
                    raw_capacity_rps=values["raw_capacity_rps"],
                )
            )
        models.append(
            ModelCapacity(
                model_id=model_id,
                batch_size=batch_size,
                core=_boolean(row["core"], f"models[{index}].core"),
                deadline_ms=_number(row["deadline_ms"], "deadline_ms", strict=True),
                memory_mb=_integer(row["memory_mb"], "memory_mb", 1),
                slo_capacity_rps=_number(
                    row["slo_capacity_rps"], "slo_capacity_rps", strict=True
                ),
                contexts=tuple(sorted(contexts, key=lambda item: item.sm)),
            )
        )
    catalog = CapacityCatalog(
        path=selected,
        architecture=_string(document["architecture"], "architecture"),
        physical_sm=physical_sm,
        target_attainment=_number(
            document["target_attainment"], "target_attainment", maximum=1.0, strict=True
        ),
        probe_seconds=_number(document["probe_seconds"], "probe_seconds", strict=True),
        models=tuple(models),
    )
    if contract is not None:
        expected_models = {model.model_id for model in contract.models}
        if {model.model_id for model in catalog.models} != expected_models:
            raise EdgeProfileError("capacity catalog model set differs from contract")
        if catalog.physical_sm != contract.nodes[0].physical_sm:
            raise EdgeProfileError("capacity catalog physical SM differs from contract")
        if catalog.architecture != contract.nodes[0].architecture:
            raise EdgeProfileError("capacity catalog architecture differs from contract")
        for model in contract.models:
            row = catalog.model(model.model_id)
            if (
                row.batch_size != model.batch_size
                or row.core != model.core
                or row.deadline_ms != model.deadline_ms
                or {context.sm for context in row.contexts} != set(model.sm_choices)
            ):
                raise EdgeProfileError(f"capacity metadata differs for {model.model_id}")
    return catalog


def load_interference_catalog(
    path: Path,
    contract: EdgeContract | None = None,
) -> InterferenceCatalog:
    selected, document = _json(path, "interference catalog")
    _strict(
        document,
        {
            "schema_version",
            "kind",
            "architecture",
            "physical_sm",
            "cap",
            "cells",
        },
        "interference catalog",
    )
    if document["schema_version"] != 1 or document["kind"] != "costm_edge_interference":
        raise EdgeProfileError("unsupported interference catalog identity")
    physical_sm = _integer(document["physical_sm"], "physical_sm", 1)
    cap = _number(document["cap"], "cap", minimum=1.0)
    cells: list[InterferenceCell] = []
    keys: set[tuple[str, str, int, int]] = set()
    for index, raw_cell in enumerate(_list(document["cells"], "cells")):
        row = raw_cell if isinstance(raw_cell, Mapping) else {}
        _strict(
            row,
            {
                "victim_model",
                "corunner_model",
                "victim_sm",
                "corunner_sm",
                "samples",
                "mean_slowdown",
                "p95_slowdown",
                "provenance",
            },
            f"cells[{index}]",
        )
        victim = _string(row["victim_model"], "victim_model")
        corunner = _string(row["corunner_model"], "corunner_model")
        victim_sm = _integer(row["victim_sm"], "victim_sm", 1)
        corunner_sm = _integer(row["corunner_sm"], "corunner_sm", 1)
        key = (victim, corunner, victim_sm, corunner_sm)
        if key in keys or victim == corunner or victim_sm + corunner_sm > physical_sm:
            raise EdgeProfileError(f"invalid or duplicate interference cell: {key}")
        keys.add(key)
        provenance = _string(row["provenance"], "provenance")
        if provenance not in PROVENANCE:
            raise EdgeProfileError(f"unknown interference provenance: {provenance}")
        samples = _integer(row["samples"], "samples", 0)
        if (provenance == "measured") != (samples > 0):
            raise EdgeProfileError("only measured interference cells may contain samples")
        mean_slowdown = _number(
            row["mean_slowdown"], "mean_slowdown", minimum=1.0, maximum=cap
        )
        p95_slowdown = _number(
            row["p95_slowdown"], "p95_slowdown", minimum=1.0, maximum=cap
        )
        if p95_slowdown < mean_slowdown:
            raise EdgeProfileError("P95 interference slowdown cannot be below mean")
        cells.append(
            InterferenceCell(
                victim_model=victim,
                corunner_model=corunner,
                victim_sm=victim_sm,
                corunner_sm=corunner_sm,
                samples=samples,
                mean_slowdown=mean_slowdown,
                p95_slowdown=p95_slowdown,
                provenance=provenance,
            )
        )
    catalog = InterferenceCatalog(
        path=selected,
        architecture=_string(document["architecture"], "architecture"),
        physical_sm=physical_sm,
        cap=cap,
        cells=tuple(cells),
    )
    if contract is not None:
        models = {model.model_id for model in contract.models}
        expected = {
            (victim, corunner, victim_sm, corunner_sm)
            for victim in models
            for corunner in models
            if victim != corunner
            for victim_sm in contract.model(victim).sm_choices
            for corunner_sm in contract.model(corunner).sm_choices
            if victim_sm + corunner_sm <= physical_sm
        }
        if keys != expected:
            raise EdgeProfileError(
                f"interference grid is incomplete; missing={len(expected - keys)}, "
                f"extra={len(keys - expected)}"
            )
        if catalog.architecture != contract.nodes[0].architecture:
            raise EdgeProfileError("interference architecture differs from contract")
        if catalog.cap != contract.runtime.interference_cap:
            raise EdgeProfileError("interference cap differs from contract")
    return catalog


def isolated_batch_attainment(
    *,
    rate_rps: float,
    batch_size: int,
    service_ms: float,
    deadline_ms: float,
    max_batch_wait_ms: float,
    duration_seconds: float,
    seed: int,
) -> float:
    """Simulate one fixed-artifact batching queue and return offered attainment."""

    if rate_rps <= 0.0:
        return 1.0
    rng = random.Random(seed)
    arrivals: list[float] = []
    now = 0.0
    duration_ms = duration_seconds * 1000.0
    while True:
        now += rng.expovariate(rate_rps) * 1000.0
        if now >= duration_ms:
            break
        arrivals.append(now)
    if not arrivals:
        return 1.0
    waiting: list[float] = []
    cursor = 0
    server_free = 0.0
    met = 0
    while cursor < len(arrivals) or waiting:
        if not waiting:
            server_free = max(server_free, arrivals[cursor])
        while cursor < len(arrivals) and arrivals[cursor] <= server_free:
            waiting.append(arrivals[cursor])
            cursor += 1
        if len(waiting) < batch_size:
            flush = max(
                server_free,
                min(
                    waiting[0] + max_batch_wait_ms,
                    waiting[0] + deadline_ms - service_ms,
                ),
            )
            next_arrival = arrivals[cursor] if cursor < len(arrivals) else math.inf
            if next_arrival <= flush:
                server_free = next_arrival
                continue
            server_free = flush
        selected = waiting[:batch_size]
        waiting = waiting[batch_size:]
        finish = server_free + service_ms
        met += sum(finish - arrival <= deadline_ms for arrival in selected)
        server_free = finish
    return met / len(arrivals)


def probe_slo_capacity(
    *,
    batch_size: int,
    service_ms: float,
    deadline_ms: float,
    max_batch_wait_ms: float,
    duration_seconds: float,
    target_attainment: float,
    iterations: int,
    seed: int,
) -> float:
    """Binary-search the deterministic Poisson SLO-preserving item rate."""

    raw = batch_size * 1000.0 / service_ms
    low = 0.0
    high = raw * 1.25
    seeds = tuple(seed + offset * 104729 for offset in range(3))
    for _ in range(iterations):
        middle = (low + high) / 2.0
        attainment = min(
            isolated_batch_attainment(
                rate_rps=middle,
                batch_size=batch_size,
                service_ms=service_ms,
                deadline_ms=deadline_ms,
                max_batch_wait_ms=max_batch_wait_ms,
                duration_seconds=duration_seconds,
                seed=selected_seed,
            )
            for selected_seed in seeds
        )
        if attainment >= target_attainment:
            low = middle
        else:
            high = middle
    return low


def capacity_document(contract: EdgeContract) -> Mapping[str, object]:
    """Build a capacity catalog document from native profile samples."""

    model_rows: list[Mapping[str, object]] = []
    for model_index, model in enumerate(contract.models):
        _, profile = _json(model.profile, f"profile for {model.model_id}")
        if profile.get("model_id") != model.model_id or profile.get("correctness") is not True:
            raise EdgeProfileError(f"profile identity/correctness failed for {model.model_id}")
        raw_contexts = _list(profile.get("contexts"), f"{model.model_id}.contexts")
        contexts_by_sm: dict[int, Mapping[str, object]] = {}
        for raw_context in raw_contexts:
            context = raw_context if isinstance(raw_context, Mapping) else {}
            sm = _integer(context.get("actual_sm"), "actual_sm", 1)
            if context.get("correctness") is not True or sm in contexts_by_sm:
                raise EdgeProfileError(f"invalid profile context for {model.model_id}@{sm}")
            contexts_by_sm[sm] = context
        context_rows: list[Mapping[str, object]] = []
        for sm in model.sm_choices:
            if sm not in contexts_by_sm:
                raise EdgeProfileError(f"profile lacks {model.model_id}@{sm}")
            samples_ms = tuple(
                value / 1000.0
                for value in _positive_samples(
                    contexts_by_sm[sm].get("full_request_samples_us"),
                    "full_request_samples_us",
                )
            )
            p95_ms = percentile(samples_ms, 0.95)
            context_rows.append(
                {
                    "sm": sm,
                    "samples_ms": list(samples_ms),
                    "mean_ms": fmean(samples_ms),
                    "p50_ms": percentile(samples_ms, 0.50),
                    "p95_ms": p95_ms,
                    "p99_ms": percentile(samples_ms, 0.99),
                    "raw_capacity_rps": model.batch_size * 1000.0 / p95_ms,
                }
            )
        physical_sm = contract.nodes[0].physical_sm
        if physical_sm not in contexts_by_sm:
            raise EdgeProfileError(
                f"profile lacks unrestricted {model.model_id}@{physical_sm}"
            )
        full_samples_ms = tuple(
            value / 1000.0
            for value in _positive_samples(
                contexts_by_sm[physical_sm].get("full_request_samples_us"),
                "full_request_samples_us",
            )
        )
        slo_capacity = probe_slo_capacity(
            batch_size=model.batch_size,
            service_ms=percentile(full_samples_ms, 0.95),
            deadline_ms=model.deadline_ms,
            max_batch_wait_ms=contract.runtime.max_batch_wait_ms,
            duration_seconds=contract.runtime.capacity_probe_seconds,
            target_attainment=contract.runtime.capacity_target,
            iterations=contract.runtime.capacity_probe_iterations,
            seed=contract.seed + model_index * 8191,
        )
        model_rows.append(
            {
                "model_id": model.model_id,
                "batch_size": model.batch_size,
                "core": model.core,
                "deadline_ms": model.deadline_ms,
                "memory_mb": model.memory_mb,
                "slo_capacity_rps": slo_capacity,
                "profile_sha256": _sha256(model.profile),
                "contexts": context_rows,
            }
        )
    return {
        "schema_version": 1,
        "kind": "costm_edge_capacity",
        "architecture": contract.nodes[0].architecture,
        "physical_sm": contract.nodes[0].physical_sm,
        "target_attainment": contract.runtime.capacity_target,
        "probe_seconds": contract.runtime.capacity_probe_seconds,
        "models": model_rows,
    }


def modeled_interference_document(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    measured_cells: Sequence[Mapping[str, object]] = (),
) -> Mapping[str, object]:
    """Complete the legal directional grid while preserving measured cells."""

    measured: dict[tuple[str, str, int, int], Mapping[str, object]] = {}
    for row in measured_cells:
        key = (
            str(row["victim_model"]),
            str(row["corunner_model"]),
            int(row["victim_sm"]),
            int(row["corunner_sm"]),
        )
        if key in measured:
            raise EdgeProfileError(f"duplicate measured interference cell: {key}")
        measured[key] = row
    cells: list[Mapping[str, object]] = []
    physical_sm = capacity.physical_sm
    used_measured: set[tuple[str, str, int, int]] = set()
    for victim in contract.models:
        victim_capacity = capacity.model(victim.model_id)
        victim_full = victim_capacity.context(max(victim.sm_choices)).p95_ms
        for corunner in contract.models:
            if victim.model_id == corunner.model_id:
                continue
            runner_capacity = capacity.model(corunner.model_id)
            runner_full = runner_capacity.context(max(corunner.sm_choices)).p95_ms
            for victim_sm in victim.sm_choices:
                for corunner_sm in corunner.sm_choices:
                    if victim_sm + corunner_sm > physical_sm:
                        continue
                    key = (victim.model_id, corunner.model_id, victim_sm, corunner_sm)
                    if key in measured:
                        row = measured[key]
                        used_measured.add(key)
                        cells.append(
                            {
                                "victim_model": key[0],
                                "corunner_model": key[1],
                                "victim_sm": key[2],
                                "corunner_sm": key[3],
                                "samples": _integer(row.get("samples"), "samples", 1),
                                "mean_slowdown": min(
                                    contract.runtime.interference_cap,
                                    _number(row.get("mean_slowdown"), "mean_slowdown", minimum=1.0),
                                ),
                                "p95_slowdown": min(
                                    contract.runtime.interference_cap,
                                    _number(row.get("p95_slowdown"), "p95_slowdown", minimum=1.0),
                                ),
                                "provenance": "measured",
                            }
                        )
                        continue
                    victim_scaling = (
                        victim_capacity.context(victim_sm).p95_ms / victim_full
                    )
                    runner_scaling = (
                        runner_capacity.context(corunner_sm).p95_ms / runner_full
                    )
                    runner_pressure = corunner_sm / physical_sm
                    sensitivity = 0.55 + 0.25 * min(2.0, victim_scaling - 1.0)
                    aggressor = 0.85 + 0.15 * min(2.0, runner_scaling)
                    mean = min(
                        contract.runtime.interference_cap,
                        1.0 + 0.28 * runner_pressure * sensitivity * aggressor,
                    )
                    p95 = min(contract.runtime.interference_cap, 1.0 + (mean - 1.0) * 1.35)
                    cells.append(
                        {
                            "victim_model": key[0],
                            "corunner_model": key[1],
                            "victim_sm": key[2],
                            "corunner_sm": key[3],
                            "samples": 0,
                            "mean_slowdown": mean,
                            "p95_slowdown": p95,
                            "provenance": "modeled",
                        }
                    )
    if set(measured) != used_measured:
        raise EdgeProfileError(
            f"measured interference contains illegal cells: {sorted(set(measured) - used_measured)}"
        )
    return {
        "schema_version": 1,
        "kind": "costm_edge_interference",
        "architecture": contract.nodes[0].architecture,
        "physical_sm": physical_sm,
        "cap": contract.runtime.interference_cap,
        "cells": cells,
    }


def load_measured_interference_csv(path: Path) -> tuple[Mapping[str, object], ...]:
    """Read the strict directional-pair evidence table used by preparation."""

    try:
        selected = path.expanduser().resolve(strict=True)
        with selected.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) != MEASURED_INTERFERENCE_FIELDS:
                raise EdgeProfileError("paired evidence columns differ from the contract")
            raw_rows = tuple(reader)
    except OSError as error:
        raise EdgeProfileError(f"cannot read paired evidence {path}: {error}") from error
    rows = []
    for index, row in enumerate(raw_rows):
        try:
            rows.append(
                {
                    "victim_model": row["victim_model"],
                    "corunner_model": row["corunner_model"],
                    "victim_sm": int(row["victim_sm"]),
                    "corunner_sm": int(row["corunner_sm"]),
                    "samples": int(row["samples"]),
                    "mean_slowdown": float(row["mean_slowdown"]),
                    "p95_slowdown": float(row["p95_slowdown"]),
                }
            )
        except (KeyError, TypeError, ValueError) as error:
            raise EdgeProfileError(f"invalid paired evidence row {index}") from error
    return tuple(rows)


def write_json(path: Path, document: object, *, replace: bool = False) -> Path:
    selected = path.expanduser().resolve(strict=False)
    if selected.exists() and not replace:
        raise EdgeProfileError(f"refusing to replace existing evidence: {selected}")
    selected.parent.mkdir(parents=True, exist_ok=True)
    temporary = selected.with_suffix(selected.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(selected)
    return selected


__all__ = (
    "CapacityCatalog",
    "CapacityContext",
    "EdgeProfileError",
    "InterferenceCatalog",
    "InterferenceCell",
    "InterferenceEstimate",
    "ModelCapacity",
    "capacity_document",
    "isolated_batch_attainment",
    "load_capacity_catalog",
    "load_interference_catalog",
    "load_measured_interference_csv",
    "modeled_interference_document",
    "probe_slo_capacity",
    "write_json",
)
