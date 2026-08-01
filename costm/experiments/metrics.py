"""Metric reduction with explicit overload and phase semantics."""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Iterable, Mapping, Sequence


REQUEST_STATUSES = ("completed", "timed_out", "rejected", "failed")


class MetricsError(ValueError):
    """Raised when raw metric evidence cannot be reconciled."""


@dataclass(frozen=True)
class RequestReconciliation:
    counts: Mapping[str, int]
    completed_latencies_ms: tuple[float, ...]


def percentile(values: Iterable[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise MetricsError("percentile requires at least one value")
    if not 0.0 <= fraction <= 1.0:
        raise MetricsError("percentile fraction must be within [0, 1]")
    if len(ordered) == 1:
        return ordered[0]
    rank = fraction * (len(ordered) - 1)
    lower = int(math.floor(rank))
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] + weight * (ordered[upper] - ordered[lower])


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool):
        raise MetricsError(f"{field} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise MetricsError(f"{field} must be a finite number") from error
    if not math.isfinite(number):
        raise MetricsError(f"{field} must be a finite number")
    return number


def summarize_latencies(values: Iterable[float]) -> dict[str, float | int]:
    selected = tuple(_finite_number(value, "latency") for value in values)
    if not selected or any(value < 0 for value in selected):
        raise MetricsError("latencies must contain nonnegative values")
    mean = statistics.fmean(selected)
    standard_deviation = statistics.pstdev(selected)
    return {
        "count": len(selected),
        "mean": mean,
        "p50": percentile(selected, 0.5),
        "p90": percentile(selected, 0.9),
        "p95": percentile(selected, 0.95),
        "p99": percentile(selected, 0.99),
        "p99_9": percentile(selected, 0.999),
        "maximum": max(selected),
        "standard_deviation": standard_deviation,
        "coefficient_of_variation": standard_deviation / mean if mean else 0.0,
    }


def reduce_repeat_values(values: Iterable[float]) -> dict[str, float | int]:
    selected = tuple(_finite_number(value, "repeat metric") for value in values)
    if not selected:
        raise MetricsError("repeat reduction requires at least one value")
    mean = statistics.fmean(selected)
    standard_deviation = statistics.stdev(selected) if len(selected) > 1 else 0.0
    return {
        "repeat_count": len(selected),
        "mean": mean,
        "median": statistics.median(selected),
        "minimum": min(selected),
        "maximum": max(selected),
        "standard_deviation": standard_deviation,
        "coefficient_of_variation": standard_deviation / mean if mean else 0.0,
    }


def reconcile_requests(rows: Iterable[Mapping[str, object]]) -> RequestReconciliation:
    counts = {status: 0 for status in REQUEST_STATUSES}
    seen: set[str] = set()
    completed: list[float] = []
    for position, row in enumerate(rows):
        request_id = str(row.get("request_id", ""))
        if not request_id:
            raise MetricsError(f"request at position {position} has no ID")
        if request_id in seen:
            raise MetricsError(f"duplicate request ID: {request_id}")
        seen.add(request_id)
        status = str(row.get("status", ""))
        if status not in counts:
            raise MetricsError(f"unknown request status for {request_id}: {status}")
        counts[status] += 1
        if status == "completed":
            latency = _finite_number(row.get("e2e_ms"), f"{request_id} e2e_ms")
            if latency < 0:
                raise MetricsError(f"{request_id} e2e_ms must be nonnegative")
            completed.append(latency)
    counts["offered"] = len(seen)
    if counts["offered"] != sum(counts[status] for status in REQUEST_STATUSES):
        raise MetricsError("offered requests do not reconcile with terminal statuses")
    return RequestReconciliation(
        counts=counts,
        completed_latencies_ms=tuple(completed),
    )


def jain_fairness(values: Iterable[float]) -> float:
    selected = tuple(_finite_number(value, "fairness value") for value in values)
    if not selected:
        raise MetricsError("fairness requires at least one value")
    if any(value < 0 for value in selected):
        raise MetricsError("fairness values must be nonnegative")
    denominator = len(selected) * sum(value * value for value in selected)
    if denominator == 0:
        return 1.0
    return sum(selected) ** 2 / denominator


def recovery_latency_ms(
    throughput_bins: Sequence[tuple[int, int, float]],
    *,
    command_ns: int,
    stable_throughput: float,
    required_seconds: float = 2.0,
    target_ratio: float = 0.9,
) -> float | None:
    if command_ns < 0 or stable_throughput <= 0 or required_seconds <= 0:
        raise MetricsError("recovery inputs must be positive")
    threshold = stable_throughput * target_ratio
    qualifying_start: int | None = None
    qualifying_end: int | None = None
    for start_ns, end_ns, throughput in sorted(throughput_bins):
        if end_ns <= start_ns or start_ns < command_ns:
            continue
        value = _finite_number(throughput, "throughput")
        if value >= threshold:
            if qualifying_end is None or start_ns != qualifying_end:
                qualifying_start = start_ns
            qualifying_end = end_ns
            assert qualifying_start is not None
            if (qualifying_end - qualifying_start) / 1e9 >= required_seconds:
                return (qualifying_end - command_ns) / 1e6
        else:
            qualifying_start = None
            qualifying_end = None
    return None


def transition_metrics(
    *,
    command_ns: int,
    ack_ns: int,
    request_rows: Iterable[Mapping[str, object]],
    throughput_bins: Sequence[tuple[int, int, float]],
    stable_throughput: float,
) -> dict[str, float | None]:
    if ack_ns < command_ns:
        raise MetricsError("transition ACK precedes its command")
    completions = [
        int(row["complete_ns"])
        for row in request_rows
        if row.get("status") == "completed"
        and isinstance(row.get("complete_ns"), int)
        and int(row["complete_ns"]) >= command_ns
    ]
    first_completion_ms = (
        (min(completions) - command_ns) / 1e6 if completions else None
    )
    return {
        "command_to_ack_ms": (ack_ns - command_ns) / 1e6,
        "command_to_first_completion_ms": first_completion_ms,
        "recovery_ms": recovery_latency_ms(
            throughput_bins,
            command_ns=command_ns,
            stable_throughput=stable_throughput,
        ),
    }
