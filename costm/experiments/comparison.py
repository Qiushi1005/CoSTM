"""Fail-closed comparison of MPS, Orion, and model-owned Context pools."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Iterable, Mapping, Sequence


MECHANISM_ORDER = (
    "traditional_mps",
    "clean_orion",
    "costm_bless_transition",
)
LOAD_ORDER = ("nominal", "high", "overload")
BACKENDS = {
    "traditional_mps": "pytorch_eager_orion",
    "clean_orion": "pytorch_eager_orion",
    "costm_bless_transition": "tvm_relax_compiled",
}
TERMINAL_STATUSES = frozenset(("completed", "timed_out", "rejected", "failed"))
REQUEST_FIELDS = frozenset(
    (
        "request_id",
        "client",
        "status",
        "scheduled_ns",
        "queue_wait_ms",
        "service_ms",
        "e2e_ms",
    )
)
RESOURCE_FIELDS = frozenset(
    ("gpu_util_percent", "memory_used_mib", "power_watts", "sample_status")
)
METRIC_FIELDS = (
    "request_rps",
    "sample_rps",
    "effective_request_rps",
    "effective_sample_rps",
    "drain_tail_ms",
    "completed_ratio",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "e2e_p99_ms",
    "service_p50_ms",
    "queue_p50_ms",
    "peak_memory_mib",
    "mean_gpu_util_percent",
    "mean_power_watts",
    "peak_power_watts",
    "vmm_handoff_p50_ms",
)
RESOURCE_METRIC_FIELDS = frozenset(
    (
        "peak_memory_mib",
        "mean_gpu_util_percent",
        "mean_power_watts",
        "peak_power_watts",
    )
)
CLIENT_METRIC_FIELDS = tuple(
    field for field in METRIC_FIELDS if field not in RESOURCE_METRIC_FIELDS
)
RUN_FIELDS = (
    "run_id",
    "mechanism",
    "backend",
    "load",
    "repeat",
    "measurement_seconds",
    "client_count",
    "models",
    "batch_size",
    "arrival_contract_sha256",
    "offered_requests",
    "completed_requests",
    *METRIC_FIELDS,
)
CLIENT_FIELDS = (
    "run_id",
    "mechanism",
    "backend",
    "load",
    "repeat",
    "client",
    "role",
    "model",
    "bundle_model",
    "bundle_id",
    "batch_size",
    "measurement_seconds",
    "offered_requests",
    "completed_requests",
    *CLIENT_METRIC_FIELDS,
)
AGGREGATE_FIELDS = (
    "mechanism",
    "backend",
    "load",
    "repeat_count",
    "client_count",
    "models",
    "batch_size",
    *METRIC_FIELDS,
)
MODEL_AGGREGATE_FIELDS = (
    "mechanism",
    "backend",
    "load",
    "repeat_count",
    "client",
    "role",
    "model",
    "bundle_model",
    "bundle_id",
    "batch_size",
    *CLIENT_METRIC_FIELDS,
)


class ComparisonError(RuntimeError):
    """Raised when comparison evidence is missing or ambiguous."""


def _read_json(path: Path) -> Mapping[str, object]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ComparisonError(f"invalid JSON evidence {path}: {error}") from error
    if not isinstance(document, Mapping):
        raise ComparisonError(f"JSON evidence must be an object: {path}")
    return document


def _read_csv(path: Path, required: Iterable[str]) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or ())
            missing = sorted(set(required) - fields)
            if missing:
                raise ComparisonError(
                    f"{path} is missing required fields: {', '.join(missing)}"
                )
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as error:
        raise ComparisonError(f"invalid CSV evidence {path}: {error}") from error
    if not rows:
        raise ComparisonError(f"CSV evidence is empty: {path}")
    return rows


def _required_string(document: Mapping[str, object], field: str, source: Path) -> str:
    value = document.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ComparisonError(f"{source} requires non-empty {field}")
    return value.strip()


def _finite(value: object, field: str, source: Path) -> float:
    if isinstance(value, bool):
        raise ComparisonError(f"{source} field {field} must be finite")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ComparisonError(f"{source} field {field} must be finite") from error
    if not math.isfinite(number):
        raise ComparisonError(f"{source} field {field} must be finite")
    return number


def _positive_float(value: object, field: str, source: Path) -> float:
    number = _finite(value, field, source)
    if number <= 0:
        raise ComparisonError(f"{source} field {field} must be positive")
    return number


def _positive_int(value: object, field: str, source: Path) -> int:
    if isinstance(value, bool):
        raise ComparisonError(f"{source} field {field} must be a positive integer")
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise ComparisonError(
            f"{source} field {field} must be a positive integer"
        ) from error
    if number <= 0 or str(value).strip() not in {str(number), f"{number}.0"}:
        raise ComparisonError(f"{source} field {field} must be a positive integer")
    return number


def _nonnegative_int(value: object, field: str, source: Path) -> int:
    if isinstance(value, bool):
        raise ComparisonError(f"{source} field {field} must be a nonnegative integer")
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise ComparisonError(
            f"{source} field {field} must be a nonnegative integer"
        ) from error
    if number < 0 or str(value).strip() not in {str(number), f"{number}.0"}:
        raise ComparisonError(
            f"{source} field {field} must be a nonnegative integer"
        )
    return number


def _boolean(value: object, field: str, source: Path) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ComparisonError(f"{source} field {field} must be boolean")


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise ComparisonError("latency percentile requires completed requests")
    ordered = sorted(values)
    rank = fraction * (len(ordered) - 1)
    lower = int(math.floor(rank))
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def _client_specs(
    document: Mapping[str, object],
    source: Path,
    *,
    baseline: bool,
) -> dict[int, dict[str, object]]:
    clients = document.get("clients")
    if not isinstance(clients, list) or not clients:
        raise ComparisonError(f"{source} requires a non-empty clients list")
    result: dict[int, dict[str, object]] = {}
    for position, raw in enumerate(clients):
        if not isinstance(raw, Mapping):
            raise ComparisonError(f"{source} clients[{position}] must be an object")
        client_id = _nonnegative_int(raw.get("client_id"), "client_id", source)
        if client_id in result:
            raise ComparisonError(f"{source} has duplicate client_id {client_id}")
        model = _required_string(raw, "model", source)
        role = _required_string(raw, "role", source)
        batch_size = _positive_int(raw.get("batch_size"), "batch_size", source)
        if baseline and batch_size != 4:
            raise ComparisonError(
                f"{source} baseline client {client_id} batch_size must be 4"
            )
        result[client_id] = {
            "client": client_id,
            "model": model,
            "role": role,
            "batch_size": batch_size,
            "bundle_model": (
                ""
                if baseline
                else _required_string(raw, "bundle_model", source)
            ),
            "bundle_id": (
                "" if baseline else _required_string(raw, "bundle_id", source)
            ),
        }
    return result


def _validate_completion(
    mechanism: str,
    summary: Mapping[str, object],
    source: Path,
) -> None:
    if mechanism == "traditional_mps":
        passed = summary.get("success") is True
    elif mechanism == "clean_orion":
        passed = summary.get("status") in {"pass", "passed"}
    else:
        offered = _nonnegative_int(summary.get("offered"), "offered", source)
        completed = _nonnegative_int(
            summary.get("completed"), "completed", source
        )
        timed_out = _nonnegative_int(
            summary.get("timed_out"), "timed_out", source
        )
        passed = (
            summary.get("all_outputs_match") is True
            and offered == completed + timed_out
        )
    if not passed:
        raise ComparisonError(f"run is not successful according to {source}")


def _request_rows(
    path: Path,
    clients: Mapping[int, Mapping[str, object]],
    *,
    require_switch: bool,
    require_warmup: bool,
    require_bundle_evidence: bool,
) -> list[dict[str, object]]:
    required = set(REQUEST_FIELDS)
    if require_switch:
        required.add("switch_overhead_ms")
    if require_warmup:
        required.add("warmup")
    if require_bundle_evidence:
        required.update(("model", "batch_size", "bundle_model", "bundle_id"))
    rows = _read_csv(path, required)
    normalized: list[dict[str, object]] = []
    request_ids: set[str] = set()
    for position, raw in enumerate(rows):
        request_id = raw["request_id"].strip()
        if not request_id:
            raise ComparisonError(f"{path} row {position} has empty request_id")
        if request_id in request_ids:
            raise ComparisonError(f"{path} has duplicate request_id {request_id}")
        request_ids.add(request_id)
        if require_warmup and _boolean(raw["warmup"], "warmup", path):
            continue
        client_id = _nonnegative_int(raw["client"], "client", path)
        if client_id not in clients:
            raise ComparisonError(
                f"{path} request {request_id} has unknown client {client_id}"
            )
        client = clients[client_id]
        if raw.get("model") and raw["model"].strip() != client["model"]:
            raise ComparisonError(
                f"{path} request {request_id} model conflicts with clients metadata"
            )
        if raw.get("batch_size"):
            row_batch = _positive_int(raw["batch_size"], "batch_size", path)
            if row_batch != client["batch_size"]:
                raise ComparisonError(
                    f"{path} request {request_id} batch_size conflicts with clients metadata"
                )
        if require_bundle_evidence:
            for field in ("bundle_model", "bundle_id"):
                value = raw[field].strip()
                if not value or value != client[field]:
                    raise ComparisonError(
                        f"{path} request {request_id} {field} conflicts with clients metadata"
                    )
        status = raw["status"].strip()
        if status not in TERMINAL_STATUSES:
            raise ComparisonError(
                f"{path} request {request_id} has unknown terminal status {status}"
            )
        row: dict[str, object] = {
            "request_id": request_id,
            "client": client_id,
            "status": status,
            "scheduled_ns": _nonnegative_int(
                raw["scheduled_ns"], "scheduled_ns", path
            ),
        }
        if status == "completed":
            for field in ("queue_wait_ms", "service_ms", "e2e_ms"):
                value = _finite(raw[field], field, path)
                if value < 0:
                    raise ComparisonError(
                        f"{path} request {request_id} field {field} must be nonnegative"
                    )
                row[field] = value
            if require_switch:
                switch = _finite(
                    raw["switch_overhead_ms"], "switch_overhead_ms", path
                )
                if switch < 0:
                    raise ComparisonError(
                        f"{path} request {request_id} switch_overhead_ms must be nonnegative"
                    )
                row["switch_overhead_ms"] = switch
        normalized.append(row)
    if not normalized:
        raise ComparisonError(f"{path} contains no measured requests")
    if not any(row["status"] == "completed" for row in normalized):
        raise ComparisonError(f"{path} contains no completed measured requests")
    return normalized


def _resource_metrics(
    path: Path,
    *,
    start_ns: int,
    end_ns: int,
) -> tuple[float, float, float, float]:
    rows = _read_csv(path, {*RESOURCE_FIELDS, "timestamp_ns"})
    utilization: list[float] = []
    memory: list[float] = []
    power: list[float] = []
    for position, row in enumerate(rows):
        timestamp_ns = _nonnegative_int(row["timestamp_ns"], "timestamp_ns", path)
        if timestamp_ns < start_ns or timestamp_ns > end_ns:
            continue
        status = row["sample_status"].strip()
        if status not in {"ok", "partial"}:
            continue
        util = _finite(row["gpu_util_percent"], "gpu_util_percent", path)
        used = _finite(row["memory_used_mib"], "memory_used_mib", path)
        watts = _finite(row["power_watts"], "power_watts", path)
        if not 0 <= util <= 100 or used < 0 or watts < 0:
            raise ComparisonError(f"{path} row {position} has invalid resource values")
        utilization.append(util)
        memory.append(used)
        power.append(watts)
    if not utilization:
        raise ComparisonError(f"{path} contains no usable resource samples")
    return (
        max(memory),
        statistics.fmean(utilization),
        statistics.fmean(power),
        max(power),
    )


def _metric_row(
    rows: Sequence[Mapping[str, object]],
    clients: Mapping[int, Mapping[str, object]],
    duration: float,
    *,
    switch_expected: bool,
) -> dict[str, object]:
    offered = len(rows)
    completed = [row for row in rows if row["status"] == "completed"]
    e2e = [float(row["e2e_ms"]) for row in completed]
    service = [float(row["service_ms"]) for row in completed]
    queue = [float(row["queue_wait_ms"]) for row in completed]
    switches = (
        [float(row["switch_overhead_ms"]) for row in completed]
        if switch_expected
        else []
    )
    measurement_start_ns = min(int(row["scheduled_ns"]) for row in rows)
    measurement_end_ns = measurement_start_ns + int(duration * 1e9)
    last_complete_ns = max(
        int(row["scheduled_ns"]) + int(float(row["e2e_ms"]) * 1e6)
        for row in completed
    )
    effective_end_ns = max(measurement_end_ns, last_complete_ns)
    effective_duration = (effective_end_ns - measurement_start_ns) / 1e9
    completed_samples = sum(
        int(clients[int(row["client"])]["batch_size"]) for row in completed
    )
    return {
        "offered_requests": offered,
        "completed_requests": len(completed),
        "request_rps": len(completed) / duration,
        "sample_rps": sum(
            int(clients[int(row["client"])]["batch_size"]) for row in completed
        )
        / duration,
        "effective_request_rps": len(completed) / effective_duration,
        "effective_sample_rps": completed_samples / effective_duration,
        "drain_tail_ms": max(0.0, (last_complete_ns - measurement_end_ns) / 1e6),
        "completed_ratio": len(completed) / offered,
        "e2e_p50_ms": _percentile(e2e, 0.50),
        "e2e_p95_ms": _percentile(e2e, 0.95),
        "e2e_p99_ms": _percentile(e2e, 0.99),
        "service_p50_ms": _percentile(service, 0.50),
        "queue_p50_ms": _percentile(queue, 0.50),
        "vmm_handoff_p50_ms": _percentile(switches, 0.50)
        if switch_expected
        else "",
    }


def _arrival_contract_sha256(rows: Sequence[Mapping[str, object]]) -> str:
    anchor = min(int(row["scheduled_ns"]) for row in rows)
    schedule = sorted(
        (int(row["scheduled_ns"]) - anchor, int(row["client"])) for row in rows
    )
    payload = json.dumps(schedule, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _batch_label(clients: Iterable[Mapping[str, object]]) -> str:
    values = sorted({int(row["batch_size"]) for row in clients})
    return "|".join(str(value) for value in values)


def _model_label(clients: Iterable[Mapping[str, object]]) -> str:
    ordered = sorted(clients, key=lambda item: int(item["client"]))
    return "|".join(str(row["model"]) for row in ordered)


def _parse_run(
    run_dir: Path,
    metadata: Mapping[str, object],
    *,
    mechanism: str,
    baseline: bool,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    metadata_path = (
        run_dir / "run_descriptor.json" if baseline else run_dir / "summary.json"
    )
    if baseline:
        run_id = _required_string(metadata, "run_id", metadata_path)
    else:
        scale = _required_string(metadata, "scale", metadata_path)
        if run_dir.parent.parent.name != scale:
            raise ComparisonError(
                f"{metadata_path} scale conflicts with its run directory"
            )
        run_id = (
            f"costm_bless_transition-{scale}-{run_dir.parent.name}-"
            f"r{_positive_int(metadata.get('repeat'), 'repeat', metadata_path):02d}"
        )
    load = _required_string(metadata, "load", metadata_path)
    repeat = _positive_int(metadata.get("repeat"), "repeat", metadata_path)
    duration = _positive_float(
        metadata.get("measurement_seconds"), "measurement_seconds", metadata_path
    )
    clients = _client_specs(metadata, metadata_path, baseline=baseline)
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise ComparisonError(f"run lacks summary.json: {run_dir}")
    summary = _read_json(summary_path)
    _validate_completion(mechanism, summary, summary_path)
    request_path = run_dir / "request_latency.csv"
    if not request_path.is_file():
        raise ComparisonError(f"run lacks request_latency.csv: {run_dir}")
    requests = _request_rows(
        request_path,
        clients,
        require_switch=mechanism == "costm_bless_transition",
        require_warmup=mechanism != "clean_orion",
        require_bundle_evidence=not baseline,
    )
    if not baseline:
        offered = len(requests)
        completed = sum(row["status"] == "completed" for row in requests)
        if (
            offered
            != _nonnegative_int(
                metadata.get("offered"), "offered", metadata_path
            )
            or completed
            != _nonnegative_int(
                metadata.get("completed"), "completed", metadata_path
            )
        ):
            raise ComparisonError(
                f"{metadata_path} request counts conflict with request_latency.csv"
            )
    measurement_start_ns = min(int(row["scheduled_ns"]) for row in requests)
    measurement_end_ns = measurement_start_ns + int(duration * 1e9)
    candidates = (
        (run_dir / "resource_timeseries.csv", run_dir / "resources.csv")
        if baseline
        else (run_dir / "resources.csv",)
    )
    resource_path = next((path for path in candidates if path.is_file()), None)
    if resource_path is None:
        raise ComparisonError(f"run lacks resource evidence: {run_dir}")
    peak_memory, mean_utilization, mean_power, peak_power = _resource_metrics(
        resource_path,
        start_ns=measurement_start_ns,
        end_ns=measurement_end_ns,
    )
    common = {
        "run_id": run_id,
        "mechanism": mechanism,
        "backend": BACKENDS[mechanism],
        "load": load,
        "repeat": repeat,
        "measurement_seconds": duration,
        "peak_memory_mib": peak_memory,
        "mean_gpu_util_percent": mean_utilization,
        "mean_power_watts": mean_power,
        "peak_power_watts": peak_power,
    }
    metrics = _metric_row(
        requests,
        clients,
        duration,
        switch_expected=mechanism == "costm_bless_transition",
    )
    run_row = {
        **common,
        "client_count": len(clients),
        "models": _model_label(clients.values()),
        "batch_size": _batch_label(clients.values()),
        "arrival_contract_sha256": _arrival_contract_sha256(requests),
        **metrics,
    }
    client_rows: list[dict[str, object]] = []
    for client_id, spec in sorted(clients.items()):
        selected = [row for row in requests if row["client"] == client_id]
        if not selected:
            raise ComparisonError(
                f"{request_path} contains no measured requests for client {client_id}"
            )
        client_metrics = _metric_row(
            selected,
            clients,
            duration,
            switch_expected=mechanism == "costm_bless_transition",
        )
        client_rows.append(
            {
                **common,
                "client": client_id,
                "role": spec["role"],
                "model": spec["model"],
                "bundle_model": spec["bundle_model"],
                "bundle_id": spec["bundle_id"],
                "batch_size": spec["batch_size"],
                **client_metrics,
            }
        )
    return run_row, client_rows


def _baseline_runs(root: Path) -> list[tuple[Path, Mapping[str, object], str]]:
    selected: list[tuple[Path, Mapping[str, object], str]] = []
    for path in sorted(root.rglob("run_descriptor.json")):
        descriptor = _read_json(path)
        mechanism = descriptor.get("mechanism")
        if mechanism not in {"traditional_mps", "clean_orion"}:
            continue
        selected.append((path.parent, descriptor, str(mechanism)))
    if not selected:
        raise ComparisonError(
            f"baseline root contains no traditional_mps or clean_orion runs: {root}"
        )
    return selected


def _context_runs(
    root: Path, scale: str
) -> list[tuple[Path, Mapping[str, object], str]]:
    selected: list[tuple[Path, Mapping[str, object], str]] = []
    for path in sorted((root / scale).glob("*/repeat_*/summary.json")):
        summary = _read_json(path)
        mechanism = summary.get("mechanism")
        if mechanism == "context_pool_vmm":
            continue
        if mechanism != "costm_bless_transition":
            raise ComparisonError(
                f"context summary mechanism must be costm_bless_transition: {path}"
            )
        selected.append((path.parent, summary, "costm_bless_transition"))
    if not selected:
        raise ComparisonError(
            f"context root contains no costm_bless_transition "
            f"{scale}/<load>/repeat_*/summary.json runs: {root}"
        )
    return selected


def _sort_key(row: Mapping[str, object]) -> tuple[int, int, int]:
    mechanism = str(row["mechanism"])
    load = str(row["load"])
    return (
        LOAD_ORDER.index(load) if load in LOAD_ORDER else len(LOAD_ORDER),
        MECHANISM_ORDER.index(mechanism),
        int(row.get("repeat", 0)),
    )


def _aggregate(
    run_rows: Sequence[Mapping[str, object]], expected_repeats: Sequence[int]
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[Mapping[str, object]]] = {}
    for row in run_rows:
        grouped.setdefault((str(row["mechanism"]), str(row["load"])), []).append(row)
    result: list[dict[str, object]] = []
    for (mechanism, load), rows in grouped.items():
        repeats = sorted(int(row["repeat"]) for row in rows)
        if repeats != list(expected_repeats):
            raise ComparisonError(
                f"{mechanism}/{load} requires repeats {list(expected_repeats)}; found {repeats}"
            )
        stable_fields = ("backend", "client_count", "models", "batch_size")
        for field in stable_fields:
            if len({str(row[field]) for row in rows}) != 1:
                raise ComparisonError(
                    f"{mechanism}/{load} field {field} differs across repeats"
                )
        aggregate: dict[str, object] = {
            "mechanism": mechanism,
            "backend": rows[0]["backend"],
            "load": load,
            "repeat_count": len(rows),
            "client_count": rows[0]["client_count"],
            "models": rows[0]["models"],
            "batch_size": rows[0]["batch_size"],
        }
        for field in METRIC_FIELDS:
            values = [row[field] for row in rows if row[field] != ""]
            aggregate[field] = (
                statistics.median(float(value) for value in values) if values else ""
            )
        result.append(aggregate)
    return sorted(result, key=_sort_key)


def _aggregate_clients(
    client_rows: Sequence[Mapping[str, object]], expected_repeats: Sequence[int]
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, int], list[Mapping[str, object]]] = {}
    for row in client_rows:
        key = (str(row["mechanism"]), str(row["load"]), int(row["client"]))
        grouped.setdefault(key, []).append(row)

    result: list[dict[str, object]] = []
    stable_fields = (
        "backend",
        "role",
        "model",
        "bundle_model",
        "bundle_id",
        "batch_size",
    )
    for (mechanism, load, client), rows in grouped.items():
        repeats = sorted(int(row["repeat"]) for row in rows)
        if repeats != list(expected_repeats):
            raise ComparisonError(
                f"{mechanism}/{load}/client {client} requires repeats "
                f"{list(expected_repeats)}; found {repeats}"
            )
        for field in stable_fields:
            if len({str(row[field]) for row in rows}) != 1:
                raise ComparisonError(
                    f"{mechanism}/{load}/client {client} field {field} "
                    "differs across repeats"
                )
        aggregate: dict[str, object] = {
            "mechanism": mechanism,
            "backend": rows[0]["backend"],
            "load": load,
            "repeat_count": len(rows),
            "client": client,
            "role": rows[0]["role"],
            "model": rows[0]["model"],
            "bundle_model": rows[0]["bundle_model"],
            "bundle_id": rows[0]["bundle_id"],
            "batch_size": rows[0]["batch_size"],
        }
        for field in CLIENT_METRIC_FIELDS:
            values = [row[field] for row in rows if row[field] != ""]
            aggregate[field] = (
                statistics.median(float(value) for value in values) if values else ""
            )
        result.append(aggregate)
    return sorted(result, key=lambda row: (*_sort_key(row), int(row["client"])))


def _validate_matched_workloads(
    run_rows: Sequence[Mapping[str, object]],
    client_rows: Sequence[Mapping[str, object]],
    expected_repeats: Sequence[int],
) -> None:
    """Require an identical logical client workload for every mechanism/case."""

    runs_by_case: dict[tuple[str, int], dict[str, Mapping[str, object]]] = {}
    clients_by_run: dict[str, list[Mapping[str, object]]] = {}
    for row in client_rows:
        clients_by_run.setdefault(str(row["run_id"]), []).append(row)
    for row in run_rows:
        case = (str(row["load"]), int(row["repeat"]))
        mechanism = str(row["mechanism"])
        mechanisms = runs_by_case.setdefault(case, {})
        if mechanism in mechanisms:
            raise ComparisonError(
                f"duplicate {mechanism} run for {case[0]}/repeat {case[1]}"
            )
        mechanisms[mechanism] = row

    loads = sorted({str(row["load"]) for row in run_rows})
    expected_mechanisms = set(MECHANISM_ORDER)
    for load in loads:
        for repeat in expected_repeats:
            case = (load, int(repeat))
            mechanisms = runs_by_case.get(case, {})
            if set(mechanisms) != expected_mechanisms:
                missing = sorted(expected_mechanisms - set(mechanisms))
                extra = sorted(set(mechanisms) - expected_mechanisms)
                detail = []
                if missing:
                    detail.append("missing " + ", ".join(missing))
                if extra:
                    detail.append("unexpected " + ", ".join(extra))
                raise ComparisonError(
                    f"{load}/repeat {repeat} mechanism set differs: {'; '.join(detail)}"
                )

            counts = {
                mechanism: int(row["client_count"])
                for mechanism, row in mechanisms.items()
            }
            if len(set(counts.values())) != 1:
                raise ComparisonError(
                    f"{load}/repeat {repeat} client_count differs across mechanisms: {counts}"
                )

            durations = {
                mechanism: float(row["measurement_seconds"])
                for mechanism, row in mechanisms.items()
            }
            if len(set(durations.values())) != 1:
                raise ComparisonError(
                    f"{load}/repeat {repeat} measurement duration differs across "
                    f"mechanisms: {durations}"
                )
            offered = {
                mechanism: int(row["offered_requests"])
                for mechanism, row in mechanisms.items()
            }
            if len(set(offered.values())) != 1:
                raise ComparisonError(
                    f"{load}/repeat {repeat} offered request count differs across "
                    f"mechanisms: {offered}"
                )
            arrivals = {
                mechanism: str(row["arrival_contract_sha256"])
                for mechanism, row in mechanisms.items()
            }
            if len(set(arrivals.values())) != 1:
                raise ComparisonError(
                    f"{load}/repeat {repeat} relative arrival schedule differs across "
                    f"mechanisms: {arrivals}"
                )

            model_contracts: dict[str, tuple[tuple[int, str], ...]] = {}
            batch_contracts: dict[str, tuple[tuple[int, int], ...]] = {}
            for mechanism, row in mechanisms.items():
                clients = sorted(
                    clients_by_run.get(str(row["run_id"]), ()),
                    key=lambda item: int(item["client"]),
                )
                if len(clients) != int(row["client_count"]):
                    raise ComparisonError(
                        f"{row['run_id']} client rows conflict with client_count"
                    )
                model_contracts[mechanism] = tuple(
                    (int(client["client"]), str(client["model"]))
                    for client in clients
                )
                batch_contracts[mechanism] = tuple(
                    (int(client["client"]), int(client["batch_size"]))
                    for client in clients
                )
            if len(set(model_contracts.values())) != 1:
                raise ComparisonError(
                    f"{load}/repeat {repeat} logical model order differs across mechanisms: "
                    f"{model_contracts}"
                )
            if len(set(batch_contracts.values())) != 1:
                raise ComparisonError(
                    f"{load}/repeat {repeat} batch contract differs across mechanisms: "
                    f"{batch_contracts}"
                )


def _write_csv(
    path: Path,
    fields: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _display(value: object, digits: int = 2) -> str:
    if value == "" or value is None:
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _markdown(rows: Sequence[Mapping[str, object]], *, scale: str) -> str:
    repeat_counts = {int(row["repeat_count"]) for row in rows}
    repeat_note = (
        "- 本表是单次门禁实验，不提供重复实验统计；超时、拒绝和失败请求计入完成率分母，"
        "但仅完成请求进入时延分位数。"
        if repeat_counts == {1}
        else "- 每个单元格为重复实验的中位数；超时、拒绝和失败请求计入完成率分母，"
        "但仅完成请求进入时延分位数。"
    )
    lines = [
        "# 三机制多模型并发对比",
        "",
        "## 公平性边界",
        "",
        "- 三种机制的 client 数、按 client 排列的逻辑模型和 batch 已由比较器逐组硬校验；当前公平矩阵三者均为 batch 4。",
        "- 测量时长、请求总数以及相对首个请求的逐纳秒到达序列也逐组硬校验；同一负载/重复必须完全一致。",
        "- traditional_mps 与 clean_orion 使用 **PyTorch eager/Orion** 后端，costm_bless_transition 使用 **TVM Relax compiled** 后端。",
        "- 两条后端的权重数值尚未证明逐参数严格相同，因此本表控制了模型结构、输入形状和 batch，但仍不是纯调度机制消融。",
        "- 旧 context_pool_vmm 仅是 **restricted 24↔56** Context 切换诊断，不属于本表第三机制，已排除。",
        "- 本表第三机制标记为 costm_bless_transition；其 profile/SM 实际值必须以运行摘要和 SM 预算证据为准。",
        "- 配置窗 RPS = 完成数/配置测量时长，会把排空阶段完成的请求计入分子；排空后有效 RPS 把最后一个请求完成前的尾部也计入分母，高压时应以后者判断真实处理能力。",
        "- Historical static-lane results are excluded because they do not use the model-owned Context pool.",
        "- comparison_by_model.csv 只包含可归属到 client 的请求指标；显存、GPU 利用率和功耗是整卡采样，不会复制成伪逐模型资源数据。",
        repeat_note,
        "",
        "## 结果",
        "",
        "| 负载 | 机制 | 后端 | Batch | 完成率 | 配置窗请求 RPS | 排空后请求/样本 RPS | "
        "E2E P50/P95/P99 (ms) | 排空尾部 (ms) | Queue P50 (ms) | Service P50 (ms) | "
        "峰值显存 (MiB) | 平均 GPU 利用率 (%) | 平均/峰值功耗 (W) | VMM handoff P50 (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        latency = "/".join(
            _display(row[field])
            for field in ("e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms")
        )
        lines.append(
            "| "
            + " | ".join(
                (
                    str(row["load"]),
                    str(row["mechanism"]),
                    str(row["backend"]),
                    str(row["batch_size"]),
                    _display(100 * float(row["completed_ratio"])) + "%",
                    _display(row["request_rps"]),
                    _display(row["effective_request_rps"])
                    + "/"
                    + _display(row["effective_sample_rps"]),
                    latency,
                    _display(row["drain_tail_ms"]),
                    _display(row["queue_p50_ms"]),
                    _display(row["service_p50_ms"]),
                    _display(row["peak_memory_mib"]),
                    _display(row["mean_gpu_util_percent"]),
                    _display(row["mean_power_watts"])
                    + "/"
                    + _display(row["peak_power_watts"]),
                    _display(row["vmm_handoff_p50_ms"]),
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def _plot(rows: Sequence[Mapping[str, object]], output: Path) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as error:
        raise ComparisonError(
            "matplotlib and numpy are required to write PNG plots"
        ) from error

    mechanisms = [
        item
        for item in MECHANISM_ORDER
        if any(row["mechanism"] == item for row in rows)
    ]
    loads = [item for item in LOAD_ORDER if any(row["load"] == item for row in rows)]
    loads.extend(sorted({str(row["load"]) for row in rows} - set(loads)))
    colors = {
        "traditional_mps": "#147D92",
        "clean_orion": "#58636B",
        "costm_bless_transition": "#D65A4A",
    }
    labels = {
        "traditional_mps": "Traditional MPS",
        "clean_orion": "Clean Orion",
        "costm_bless_transition": "CoSTM BLESS transition",
    }
    lookup = {(str(row["mechanism"]), str(row["load"])): row for row in rows}

    def grouped(
        path: Path,
        metrics: Sequence[tuple[str, str]],
        ylabel: str,
        *,
        log_scale: bool = False,
    ) -> None:
        fig, axes = plt.subplots(
            1, len(metrics), figsize=(6 * len(metrics), 4.2), squeeze=False
        )
        positions = np.arange(len(loads))
        width = 0.8 / len(mechanisms)
        for axis, (field, title) in zip(axes[0], metrics):
            for index, mechanism in enumerate(mechanisms):
                values = [
                    float(lookup[(mechanism, load)][field])
                    if (mechanism, load) in lookup
                    and lookup[(mechanism, load)][field] != ""
                    else np.nan
                    for load in loads
                ]
                axis.bar(
                    positions + (index - (len(mechanisms) - 1) / 2) * width,
                    values,
                    width,
                    label=labels[mechanism],
                    color=colors[mechanism],
                )
            axis.set_title(title)
            axis.set_xticks(positions, loads)
            axis.set_ylabel(ylabel)
            if log_scale:
                axis.set_yscale("log")
            axis.grid(axis="y", alpha=0.25)
        axes[0][0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)

    latency = output / "latency_comparison.png"
    throughput = output / "throughput_comparison.png"
    resource = output / "resource_comparison.png"
    switch = output / "vmm_handoff.png"
    grouped(
        latency,
        (
            ("e2e_p50_ms", "E2E P50"),
            ("e2e_p95_ms", "E2E P95"),
            ("e2e_p99_ms", "E2E P99"),
        ),
        "Latency (ms)",
        log_scale=True,
    )
    grouped(
        throughput,
        (
            ("request_rps", "Completed / configured window"),
            ("effective_request_rps", "Drain-adjusted request throughput"),
            ("effective_sample_rps", "Drain-adjusted sample throughput"),
        ),
        "Throughput / second",
    )
    grouped(
        resource,
        (
            ("peak_memory_mib", "Peak GPU memory"),
            ("mean_gpu_util_percent", "Mean GPU utilization"),
            ("mean_power_watts", "Mean GPU power"),
        ),
        "Measured value",
    )
    context_rows = [
        row for row in rows if row["mechanism"] == "costm_bless_transition"
    ]
    fig, axis = plt.subplots(figsize=(6, 4.2))
    values = [
        float(
            next(row for row in context_rows if row["load"] == load)[
                "vmm_handoff_p50_ms"
            ]
        )
        if any(row["load"] == load for row in context_rows)
        else np.nan
        for load in loads
    ]
    axis.bar(loads, values, color=colors["costm_bless_transition"])
    axis.set_title("CoSTM VMM handoff")
    axis.set_ylabel("P50 publish + consume (ms)")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(switch, dpi=180)
    plt.close(fig)
    return [latency, throughput, resource, switch]


def build_comparison(
    baseline_root: Path,
    context_root: Path,
    output_dir: Path,
    *,
    scale: str = "n3",
    expected_repeats: Sequence[int] = (1, 2, 3),
) -> dict[str, object]:
    """Build strict chart-ready evidence and a Chinese three-mechanism report."""

    baseline = Path(baseline_root).expanduser().resolve(strict=True)
    context = Path(context_root).expanduser().resolve(strict=True)
    output = Path(output_dir).expanduser().resolve(strict=False)
    run_rows: list[dict[str, object]] = []
    client_rows: list[dict[str, object]] = []
    seen_run_ids: set[str] = set()
    sources = [
        (*entry, True) for entry in _baseline_runs(baseline)
    ] + [
        (*entry, False) for entry in _context_runs(context, scale)
    ]
    for run_dir, metadata, mechanism, is_baseline in sources:
        run, clients = _parse_run(
            run_dir,
            metadata,
            mechanism=mechanism,
            baseline=is_baseline,
        )
        run_id = str(run["run_id"])
        if run_id in seen_run_ids:
            raise ComparisonError(f"duplicate run_id across inputs: {run_id}")
        seen_run_ids.add(run_id)
        run_rows.append(run)
        client_rows.extend(clients)
    run_rows.sort(key=_sort_key)
    client_rows.sort(key=lambda row: (*_sort_key(row), int(row["client"])))
    repeats = tuple(int(value) for value in expected_repeats)
    if not repeats or len(set(repeats)) != len(repeats):
        raise ComparisonError("expected_repeats must be a non-empty unique sequence")
    present = {str(row["mechanism"]) for row in run_rows}
    missing = [
        mechanism for mechanism in MECHANISM_ORDER if mechanism not in present
    ]
    if missing:
        raise ComparisonError(f"comparison is missing mechanisms: {', '.join(missing)}")
    _validate_matched_workloads(run_rows, client_rows, repeats)
    aggregate = _aggregate(run_rows, repeats)
    model_aggregate = _aggregate_clients(client_rows, repeats)

    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "run_metrics.csv", RUN_FIELDS, run_rows)
    _write_csv(output / "client_metrics.csv", CLIENT_FIELDS, client_rows)
    _write_csv(output / "comparison_by_load.csv", AGGREGATE_FIELDS, aggregate)
    _write_csv(
        output / "comparison_by_model.csv",
        MODEL_AGGREGATE_FIELDS,
        model_aggregate,
    )
    (output / "comparison.md").write_text(
        _markdown(aggregate, scale=scale), encoding="utf-8"
    )
    plot_paths = _plot(aggregate, output)
    summary = {
        "schema_version": 1,
        "baseline_root": str(baseline),
        "context_root": str(context),
        "scale": scale,
        "output_dir": str(output),
        "run_count": len(run_rows),
        "client_row_count": len(client_rows),
        "mechanisms": list(MECHANISM_ORDER),
        "loads": list(dict.fromkeys(str(row["load"]) for row in aggregate)),
        "repeat_reduction": (
            "median_of_repeats_" + "_".join(str(value) for value in repeats)
            if len(repeats) > 1
            else f"single_gate_repeat_{repeats[0]}"
        ),
        "backend_limit": "logical_models_input_shapes_and_batch_match_but_backend_and_numerical_weights_are_not_strictly_identical",
        "batch_contract": "exact_match_across_mechanisms",
        "arrival_contract": "exact_relative_nanosecond_schedule_across_mechanisms",
        "costm_scope": "profile_values_require_run_summary_and_sm_budget_evidence",
        "excluded_historical_mechanisms": ["static_lane", "context_pool_vmm"],
        "outputs": [
            str(output / "run_metrics.csv"),
            str(output / "client_metrics.csv"),
            str(output / "comparison_by_load.csv"),
            str(output / "comparison_by_model.csv"),
            str(output / "comparison.md"),
            *(str(path) for path in plot_paths),
        ],
    }
    summary_path = output / "comparison_summary.json"
    summary["outputs"].append(str(summary_path))
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


__all__ = ("ComparisonError", "build_comparison")
