"""Select a bounded per-model set of pre-created SM contexts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping, Sequence

from costm.experiments.metrics import percentile


class ContextSelectionError(ValueError):
    """Raised when native profile points cannot support context selection."""


@dataclass(frozen=True)
class ContextPoint:
    sm: int
    p95_ms: float


@dataclass(frozen=True)
class ContextSelection:
    selected_sm: tuple[int, ...]
    minimum_count: int
    maximum_count: int
    service_budget_ms: float
    plateau_gain: float
    curve_span: float
    target_count: int
    low_cutoff_sm: int
    high_cutoff_sm: int
    concurrency_fallback_sm: int | None
    rejected_low_sm: tuple[int, ...]
    rejected_plateau_sm: tuple[int, ...]
    compressed_sm: tuple[int, ...]

    def document(self) -> Mapping[str, object]:
        return asdict(self)


def profile_points(document: Mapping[str, object]) -> tuple[ContextPoint, ...]:
    """Extract unique actual-SM P95 points from a native profile document."""

    contexts = document.get("contexts")
    if not isinstance(contexts, list) or not contexts:
        raise ContextSelectionError("profile lacks contexts")
    points = []
    for index, raw in enumerate(contexts):
        if not isinstance(raw, Mapping) or raw.get("correctness") is not True:
            raise ContextSelectionError(f"invalid profile context {index}")
        try:
            sm = int(raw["actual_sm"])
            samples = tuple(float(value) / 1000.0 for value in raw["full_request_samples_us"])
        except (KeyError, TypeError, ValueError) as error:
            raise ContextSelectionError(f"invalid profile samples at context {index}") from error
        if (
            sm <= 0
            or not samples
            or any(not math.isfinite(value) or value <= 0.0 for value in samples)
        ):
            raise ContextSelectionError(f"invalid profile values at context {index}")
        points.append(ContextPoint(sm=sm, p95_ms=percentile(samples, 0.95)))
    points.sort(key=lambda row: row.sm)
    if len({row.sm for row in points}) != len(points):
        raise ContextSelectionError("profile actual SM points are not unique")
    if any(
        right.p95_ms > left.p95_ms * 1.10
        for left, right in zip(points, points[1:])
    ):
        raise ContextSelectionError("profile latency is materially non-monotonic")
    return tuple(points)


def _farthest_points(
    points: Sequence[ContextPoint], selected: set[int], target: int
) -> set[int]:
    if len(points) <= target:
        return set(range(len(points)))
    sm_low = math.log(float(points[0].sm))
    sm_span = max(1e-12, math.log(float(points[-1].sm)) - sm_low)
    latency_low = math.log(points[-1].p95_ms)
    latency_span = max(1e-12, math.log(points[0].p95_ms) - latency_low)

    def coordinate(index: int) -> tuple[float, float]:
        point = points[index]
        return (
            (math.log(float(point.sm)) - sm_low) / sm_span,
            (math.log(point.p95_ms) - latency_low) / latency_span,
        )

    while len(selected) < target:
        best_index = -1
        best_distance = -1.0
        for index in range(len(points)):
            if index in selected:
                continue
            x, y = coordinate(index)
            distance = min(
                (x - coordinate(other)[0]) ** 2 + (y - coordinate(other)[1]) ** 2
                for other in selected
            )
            if distance > best_distance + 1e-15:
                best_distance = distance
                best_index = index
        if best_index < 0:
            break
        selected.add(best_index)
    return selected


def select_model_contexts(
    points: Sequence[ContextPoint],
    *,
    deadline_ms: float,
    physical_sm: int,
    minimum_count: int = 3,
    maximum_count: int = 5,
    service_budget_fraction: float = 0.80,
    plateau_gain: float = 0.05,
) -> ContextSelection:
    """Choose 3-5 resident contexts while preserving DDL and load coverage."""

    ordered = tuple(sorted(points, key=lambda row: row.sm))
    if (
        not math.isfinite(deadline_ms)
        or deadline_ms <= 0.0
        or physical_sm <= 0
        or not 3 <= minimum_count <= maximum_count <= 6
        or not 0.5 <= service_budget_fraction < 1.0
        or not 0.0 <= plateau_gain < 0.25
        or len(ordered) < minimum_count
        or len({row.sm for row in ordered}) != len(ordered)
        or ordered[-1].sm != physical_sm
        or any(
            row.sm <= 0
            or row.sm > physical_sm
            or not math.isfinite(row.p95_ms)
            or row.p95_ms <= 0.0
            for row in ordered
        )
    ):
        raise ContextSelectionError("invalid context-selection inputs")
    service_budget = deadline_ms * service_budget_fraction
    low_index = next(
        (index for index, row in enumerate(ordered) if row.p95_ms <= service_budget),
        None,
    )
    if low_index is None:
        raise ContextSelectionError("no context leaves the configured DDL service budget")
    fallback_indices = [
        index
        for index, row in enumerate(ordered)
        if row.sm <= physical_sm // 2 and row.p95_ms <= deadline_ms
    ]
    # Keep the smallest concurrent tier that can still finish inside the DDL;
    # lower tiers are discarded because they cannot be rescued by scheduling.
    fallback_index = fallback_indices[0] if fallback_indices else None
    if fallback_index is not None:
        low_index = min(low_index, fallback_index)
    if len(ordered) - low_index < minimum_count:
        raise ContextSelectionError(
            "fewer than the minimum contexts meet the configured DDL budget"
        )

    window = ordered[low_index:]
    curve_span = window[0].p95_ms / window[-1].p95_ms
    desired = 5 if curve_span >= 2.0 else 4
    target = min(maximum_count, max(minimum_count, desired), len(window))
    selected_indices = {0, len(window) - 1}
    concurrent = [index for index, row in enumerate(window) if row.sm <= physical_sm // 2]
    if concurrent:
        selected_indices.add(concurrent[-1])
    selected_indices = _farthest_points(window, selected_indices, target)
    selected = tuple(window[index].sm for index in sorted(selected_indices))
    if not minimum_count <= len(selected) <= maximum_count:
        raise ContextSelectionError("selected context count is outside its hard bounds")
    selected_set = set(selected)
    rejected_plateau = []
    for lower, higher in zip(window, window[1:]):
        gain = max(0.0, (lower.p95_ms - higher.p95_ms) / lower.p95_ms)
        if (
            lower.sm not in selected_set
            and gain < plateau_gain
            and lower.p95_ms <= deadline_ms * 0.65
        ):
            rejected_plateau.append(lower.sm)
    return ContextSelection(
        selected_sm=selected,
        minimum_count=minimum_count,
        maximum_count=maximum_count,
        service_budget_ms=service_budget,
        plateau_gain=plateau_gain,
        curve_span=curve_span,
        target_count=target,
        low_cutoff_sm=window[0].sm,
        high_cutoff_sm=physical_sm,
        concurrency_fallback_sm=(
            None if fallback_index is None else ordered[fallback_index].sm
        ),
        rejected_low_sm=tuple(row.sm for row in ordered[:low_index]),
        rejected_plateau_sm=tuple(rejected_plateau),
        compressed_sm=tuple(
            row.sm for row in window if row.sm not in selected_set
        ),
    )


__all__ = (
    "ContextPoint",
    "ContextSelection",
    "ContextSelectionError",
    "profile_points",
    "select_model_contexts",
)
