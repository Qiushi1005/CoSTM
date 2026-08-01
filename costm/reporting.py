"""Dependency-free validation and text reporting for CoSTM native runs."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
from typing import Mapping, Sequence

from .experiments.metrics import percentile


class ReportError(ValueError):
    """Raised when native result evidence is incomplete or inconsistent."""


@dataclass(frozen=True)
class ModelMetrics:
    model_id: str
    offered: int
    completed: int
    mean_ms: float | None
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    throughput_rps: float
    completion_pct: float


@dataclass(frozen=True)
class NativeRunReport:
    result_dir: Path
    models: tuple[ModelMetrics, ...]
    overall: ModelMetrics


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ReportError(f"{label} must be an object")
    return value


def _number(value: object, label: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool):
        raise ReportError(f"{label} must be a finite number")
    try:
        selected = float(value)
    except (TypeError, ValueError) as error:
        raise ReportError(f"{label} must be a finite number") from error
    if not math.isfinite(selected) or selected < minimum:
        raise ReportError(f"{label} must be at least {minimum}")
    return selected


def _count(value: object, label: str) -> int:
    selected = _number(value, label)
    integer = int(selected)
    if selected != integer:
        raise ReportError(f"{label} must be an integer")
    return integer


def _load_json(path: Path) -> Mapping[str, object]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ReportError(f"cannot read native summary {path}: {error}") from error
    return _object(document, "native summary")


def _result_dir(path: Path) -> Path:
    selected = path.expanduser().resolve(strict=True)
    if selected.is_file():
        if selected.name != "summary.json":
            raise ReportError("summary input must be a result directory or summary.json")
        return selected.parent
    if (selected / "summary.json").is_file():
        return selected
    nested = selected / "run"
    if (nested / "summary.json").is_file():
        return nested
    raise ReportError(f"native summary is missing below {selected}")


def _request_rows(path: Path) -> tuple[dict[str, str], ...]:
    try:
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            required = {"request_id", "model", "e2e_ms", "status", "warmup"}
            missing = sorted(required - set(reader.fieldnames or ()))
            if missing:
                raise ReportError(
                    f"request evidence is missing columns: {', '.join(missing)}"
                )
            rows = tuple(dict(row) for row in reader)
    except (OSError, UnicodeError, csv.Error) as error:
        raise ReportError(f"cannot read request evidence {path}: {error}") from error
    if not rows:
        raise ReportError("request evidence is empty")
    request_ids = [row["request_id"] for row in rows]
    if any(not request_id for request_id in request_ids):
        raise ReportError("request evidence contains an empty request ID")
    if len(request_ids) != len(set(request_ids)):
        raise ReportError("request evidence contains duplicate request IDs")
    return tuple(
        row for row in rows if row["warmup"].strip().lower() not in {"1", "true", "yes"}
    )


def _latencies(rows: Sequence[Mapping[str, str]], model_id: str | None) -> tuple[float, ...]:
    values = []
    for row in rows:
        if model_id is not None and row["model"] != model_id:
            continue
        if row["status"] != "completed":
            continue
        values.append(_number(row["e2e_ms"], f"{row['request_id']} e2e_ms"))
    return tuple(values)


def _close(actual: float, expected: float, label: str) -> None:
    tolerance = max(1e-4, abs(expected) * 1e-7)
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance):
        raise ReportError(
            f"{label} differs between summary and request evidence: "
            f"summary={actual}, requests={expected}"
        )


def _metrics(
    model_id: str,
    summary: Mapping[str, object],
    rows: Sequence[Mapping[str, str]],
    selected_model: str | None,
) -> ModelMetrics:
    offered = _count(summary.get("offered"), f"{model_id} offered")
    completed = _count(summary.get("completed"), f"{model_id} completed")
    selected_rows = [
        row for row in rows if selected_model is None or row["model"] == selected_model
    ]
    if len(selected_rows) != offered:
        raise ReportError(
            f"{model_id} offered count differs: summary={offered}, requests={len(selected_rows)}"
        )
    values = _latencies(selected_rows, None)
    if len(values) != completed:
        raise ReportError(
            f"{model_id} completed count differs: summary={completed}, requests={len(values)}"
        )
    latency_summary = _object(summary.get("e2e_ms"), f"{model_id} e2e_ms")
    if _count(latency_summary.get("count"), f"{model_id} latency count") != completed:
        raise ReportError(f"{model_id} latency count differs from completed count")
    if values:
        computed = {
            "p50": percentile(values, 0.50),
            "p95": percentile(values, 0.95),
            "p99": percentile(values, 0.99),
        }
        for field, expected in computed.items():
            _close(
                _number(latency_summary.get(field), f"{model_id} {field}"),
                expected,
                f"{model_id} {field}",
            )
        mean_ms = statistics.fmean(values)
        p50_ms, p95_ms, p99_ms = (
            computed["p50"],
            computed["p95"],
            computed["p99"],
        )
    else:
        for field in ("p50", "p95", "p99"):
            if latency_summary.get(field) is not None:
                raise ReportError(f"{model_id} {field} must be null without completions")
        mean_ms = p50_ms = p95_ms = p99_ms = None
    completion_rate = _number(
        summary.get("completion_rate"), f"{model_id} completion_rate"
    )
    expected_rate = completed / offered if offered else 0.0
    _close(completion_rate, expected_rate, f"{model_id} completion rate")
    return ModelMetrics(
        model_id=model_id,
        offered=offered,
        completed=completed,
        mean_ms=mean_ms,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        p99_ms=p99_ms,
        throughput_rps=_number(
            summary.get("throughput_rps"), f"{model_id} throughput_rps"
        ),
        completion_pct=completion_rate * 100.0,
    )


def load_native_report(path: Path) -> NativeRunReport:
    """Load and cross-check one native result directory."""

    result_dir = _result_dir(path)
    summary = _load_json(result_dir / "summary.json")
    if summary.get("schema_version") != 1:
        raise ReportError("unsupported native summary schema")
    if summary.get("run_failed") is not False:
        raise ReportError(f"native run failed: {summary.get('failure', '')}")
    raw_models = summary.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise ReportError("native summary has no models")
    rows = _request_rows(result_dir / "request_latency.csv")
    models = []
    seen = set()
    for index, raw in enumerate(raw_models):
        model = _object(raw, f"models[{index}]")
        model_id = model.get("model_id")
        if not isinstance(model_id, str) or not model_id or model_id in seen:
            raise ReportError("native summary has an invalid or duplicate model ID")
        seen.add(model_id)
        models.append(
            _metrics(model_id, _object(model.get("metrics"), f"{model_id} metrics"), rows, model_id)
        )
    request_models = {row["model"] for row in rows}
    unknown_models = request_models - seen
    if unknown_models:
        raise ReportError(
            "request evidence contains models absent from the summary: "
            f"{sorted(unknown_models)}"
        )
    overall = _metrics(
        "Overall", _object(summary.get("aggregate"), "aggregate"), rows, None
    )
    return NativeRunReport(result_dir=result_dir, models=tuple(models), overall=overall)


def _latency(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def format_native_report(report: NativeRunReport) -> str:
    """Render one native report as a stable plain-text table."""

    headers = (
        "Model",
        "Offered",
        "Done",
        "Mean ms",
        "P50 ms",
        "P95 ms",
        "P99 ms",
        "Throughput",
        "Complete",
    )
    values = [
        (
            row.model_id,
            str(row.offered),
            str(row.completed),
            _latency(row.mean_ms),
            _latency(row.p50_ms),
            _latency(row.p95_ms),
            _latency(row.p99_ms),
            f"{row.throughput_rps:.2f} rps",
            f"{row.completion_pct:.1f}%",
        )
        for row in (*report.models, report.overall)
    ]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in values))
        for index in range(len(headers))
    ]

    def line(character: str = "-") -> str:
        return "+" + "+".join(character * (width + 2) for width in widths) + "+"

    def row(values: Sequence[str]) -> str:
        return "| " + " | ".join(
            value.ljust(widths[index]) if index == 0 else value.rjust(widths[index])
            for index, value in enumerate(values)
        ) + " |"

    return "\n".join((line(), row(headers), line("="), *(row(item) for item in values), line()))
