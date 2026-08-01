"""Pure target-local batching time calculations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


class TargetBatchingError(ValueError):
    """Raised when target-local batch timing is internally inconsistent."""


@dataclass(frozen=True)
class TargetQueuedRequest:
    target_arrival_ns: int
    absolute_deadline_ns: int
    response_network_ms: float


def target_flush_due_ns(
    requests: Sequence[TargetQueuedRequest],
    *,
    now_ns: int,
    maximum_wait_ms: float,
    predicted_service_ms: float,
) -> int:
    """Return the next target-local flush time without request-network coupling."""

    if (
        not requests
        or now_ns < 0
        or not math.isfinite(maximum_wait_ms)
        or maximum_wait_ms <= 0.0
        or not math.isfinite(predicted_service_ms)
        or predicted_service_ms < 0.0
    ):
        raise TargetBatchingError("invalid target batch timing inputs")
    for request in requests:
        if (
            request.target_arrival_ns < 0
            or request.absolute_deadline_ns < 0
            or not math.isfinite(request.response_network_ms)
            or request.response_network_ms < 0.0
        ):
            raise TargetBatchingError("invalid target queued request")
    oldest_target_arrival = min(row.target_arrival_ns for row in requests)
    latest_safe_flush = min(
        row.absolute_deadline_ns
        - int((predicted_service_ms + row.response_network_ms) * 1_000_000)
        for row in requests
    )
    timeout = oldest_target_arrival + int(maximum_wait_ms * 1_000_000)
    # A request may legitimately reach the target after its DDL under overload.
    # It must be flushed immediately and recorded as a miss, not treated as a
    # malformed timestamp that aborts the complete measurement cell.
    return max(now_ns, min(timeout, latest_safe_flush))


__all__ = (
    "TargetBatchingError",
    "TargetQueuedRequest",
    "target_flush_due_ns",
)
