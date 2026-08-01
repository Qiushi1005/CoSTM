"""Offered-load metrics for edge request, batch and resource evidence."""

from __future__ import annotations

import math
from statistics import fmean
from typing import Iterable, Mapping, Sequence

from costm.experiments.metrics import jain_fairness, summarize_latencies

from .contracts import EdgeContract


class EdgeMetricsError(ValueError):
    """Raised when terminal edge evidence cannot be reconciled."""


def _number(value: object, field: str) -> float:
    if isinstance(value, bool):
        raise EdgeMetricsError(f"{field} must be numeric")
    try:
        selected = float(value)
    except (TypeError, ValueError) as error:
        raise EdgeMetricsError(f"{field} must be numeric") from error
    if not math.isfinite(selected):
        raise EdgeMetricsError(f"{field} must be finite")
    return selected


def _latency(values: Iterable[float]) -> Mapping[str, float | int | None]:
    selected = tuple(values)
    if not selected:
        return {
            "count": 0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "maximum_ms": None,
        }
    summary = summarize_latencies(selected)
    return {
        "count": summary["count"],
        "mean_ms": summary["mean"],
        "p50_ms": summary["p50"],
        "p95_ms": summary["p95"],
        "p99_ms": summary["p99"],
        "maximum_ms": summary["maximum"],
    }


def _mean(rows: Sequence[Mapping[str, object]], field: str) -> float | None:
    values = [
        _number(row[field], field)
        for row in rows
        if row.get(field, "") not in ("", None)
    ]
    return None if not values else fmean(values)


def _request_metrics(
    rows: Sequence[Mapping[str, object]], duration_seconds: float
) -> Mapping[str, object]:
    if not rows:
        raise EdgeMetricsError("request metrics require offered requests")
    seen: set[str] = set()
    statuses = {"completed": 0, "rejected": 0, "timed_out": 0}
    completed: list[Mapping[str, object]] = []
    met = 0
    offloaded = 0
    for row in rows:
        request_id = str(row.get("request_id", ""))
        status = str(row.get("status", ""))
        if not request_id or request_id in seen or status not in statuses:
            raise EdgeMetricsError("request IDs/statuses do not reconcile")
        seen.add(request_id)
        statuses[status] += 1
        offloaded += bool(row.get("offloaded"))
        if status == "completed":
            completed.append(row)
            met += bool(row.get("within_slo"))
    offered = len(rows)
    latency = _latency(_number(row["e2e_ms"], "e2e_ms") for row in completed)
    prediction_errors = [
        abs(
            _number(row["e2e_ms"], "e2e_ms")
            - _number(row["predicted_e2e_ms"], "predicted_e2e_ms")
        )
        for row in completed
        if row.get("predicted_e2e_ms", "") not in ("", None)
    ]
    service_ms = [
        _number(row["gpu_complete_ms"], "gpu_complete_ms")
        - _number(row["batch_start_ms"], "batch_start_ms")
        for row in completed
    ]
    return {
        "offered": offered,
        "completed": statuses["completed"],
        "rejected": statuses["rejected"],
        "timed_out": statuses["timed_out"],
        "completion_rate": statuses["completed"] / offered,
        "slo_met": met,
        "offered_slo_attainment": met / offered,
        "slo_goodput_rps": met / duration_seconds,
        "throughput_rps": statuses["completed"] / duration_seconds,
        "offloaded": offloaded,
        "offload_rate": offloaded / offered,
        "latency": latency,
        "decomposition_mean_ms": {
            "network_request": _mean(completed, "network_request_ms"),
            "batch_wait": _mean(completed, "batch_wait_ms"),
            "queue_wait": _mean(completed, "queue_wait_ms"),
            "gpu_service": None if not service_ms else fmean(service_ms),
            "network_response": _mean(completed, "network_response_ms"),
        },
        "prediction_mae_ms": None if not prediction_errors else fmean(prediction_errors),
    }


def _groups(
    rows: Sequence[Mapping[str, object]], field: str
) -> Mapping[str, tuple[Mapping[str, object], ...]]:
    keys = sorted({str(row[field]) for row in rows})
    return {key: tuple(row for row in rows if str(row[field]) == key) for key in keys}


def _resource_utilization(
    rows: Sequence[Mapping[str, object]],
    contract: EdgeContract,
    duration_seconds: float,
) -> Mapping[str, object]:
    horizon_ms = duration_seconds * 1000.0
    by_node = _groups(rows, "node_id") if rows else {}
    utilization: dict[str, float] = {}
    for node in contract.nodes:
        events = sorted(
            by_node.get(node.node_id, ()),
            key=lambda row: (_number(row["time_ms"], "time_ms"), str(row["event"])),
        )
        active = 0.0
        previous = 0.0
        area = 0.0
        for row in events:
            now = min(horizon_ms, _number(row["time_ms"], "time_ms"))
            if now < previous:
                raise EdgeMetricsError("resource events are not monotonic")
            area += active * (now - previous)
            active = _number(row["active_sm"], "active_sm")
            if active < 0.0 or active > node.physical_sm:
                raise EdgeMetricsError("resource event exceeds physical SMs")
            previous = now
            if previous >= horizon_ms:
                break
        if previous < horizon_ms:
            area += active * (horizon_ms - previous)
        utilization[node.node_id] = area / (horizon_ms * node.physical_sm)
    return {
        "per_node": utilization,
        "mean": fmean(utilization.values()),
    }


def summarize_edge_result(
    contract: EdgeContract,
    request_rows: Sequence[Mapping[str, object]],
    batch_rows: Sequence[Mapping[str, object]],
    resource_rows: Sequence[Mapping[str, object]],
    routing_rows: Sequence[Mapping[str, object]],
    *,
    duration_seconds: float,
    wall_time_seconds: float,
) -> Mapping[str, object]:
    overall = _request_metrics(request_rows, duration_seconds)
    per_model = {
        key: _request_metrics(rows, duration_seconds)
        for key, rows in _groups(request_rows, "model_id").items()
    }
    per_ingress = {
        key: _request_metrics(rows, duration_seconds)
        for key, rows in _groups(request_rows, "ingress_node").items()
    }
    targeted = [row for row in request_rows if row.get("target_node")]
    per_target = {
        key: _request_metrics(rows, duration_seconds)
        for key, rows in _groups(targeted, "target_node").items()
    }
    class_rows = {
        "core": tuple(
            row for row in request_rows if contract.model(str(row["model_id"])).core
        ),
        "extended": tuple(
            row for row in request_rows if not contract.model(str(row["model_id"])).core
        ),
    }
    per_class = {
        key: _request_metrics(rows, duration_seconds)
        for key, rows in class_rows.items()
        if rows
    }
    model_attainment = [
        float(metrics["offered_slo_attainment"]) for metrics in per_model.values()
    ]
    fills = [_number(row["fill_ratio"], "fill_ratio") for row in batch_rows]
    selected_remote_ages = [
        _number(row["snapshot_age_ms"], "snapshot_age_ms")
        for row in routing_rows
        if row.get("selected") and not row.get("local")
    ]
    return {
        "schema_version": 1,
        "experiment_id": contract.experiment_id,
        "duration_seconds": duration_seconds,
        "simulation_wall_time_seconds": wall_time_seconds,
        "policies": contract.policies.__dict__,
        "overall": overall,
        "per_model": per_model,
        "per_ingress_node": per_ingress,
        "per_target_node": per_target,
        "per_model_class": per_class,
        "model_slo_fairness": jain_fairness(model_attainment),
        "batching": {
            "batches": len(batch_rows),
            "mean_fill_ratio": None if not fills else fmean(fills),
            "partial_batch_rate": None
            if not fills
            else sum(value < 1.0 for value in fills) / len(fills),
            "deadline_flushes": sum(row.get("dispatch_reason") == "deadline" for row in batch_rows),
            "timeout_flushes": sum(row.get("dispatch_reason") == "timeout" for row in batch_rows),
        },
        "resource": {
            "utilization": _resource_utilization(resource_rows, contract, duration_seconds),
            "reconfiguration_starts": sum(row.get("event") == "start" for row in resource_rows),
        },
        "state": {
            "selected_remote_snapshot_age_mean_ms": None
            if not selected_remote_ages
            else fmean(selected_remote_ages),
        },
    }


__all__ = (
    "EdgeMetricsError",
    "summarize_edge_result",
)
