"""Immutable local and exported state views for decentralized edge decisions."""

from __future__ import annotations

from dataclasses import dataclass
import math


class EdgeStateError(ValueError):
    """Raised when a resource-state snapshot violates its visibility contract."""


@dataclass(frozen=True)
class RunningView:
    batch_id: str
    model_id: str
    sm: int
    remaining_ms: float
    slowdown: float
    earliest_deadline_ms: float


@dataclass(frozen=True)
class LocalModelView:
    model_id: str
    queue_items: int
    oldest_arrival_ms: float | None
    earliest_deadline_ms: float | None
    current_sm: int | None
    temporal_debt: float


@dataclass(frozen=True)
class LocalNodeView:
    node_id: str
    now_ms: float
    physical_sm: int
    free_sm: int
    residual_memory_mb: int
    models: tuple[LocalModelView, ...]
    running: tuple[RunningView, ...]

    def model(self, model_id: str) -> LocalModelView:
        try:
            return next(row for row in self.models if row.model_id == model_id)
        except StopIteration as error:
            raise EdgeStateError(f"local node {self.node_id} has no model {model_id}") from error


@dataclass(frozen=True)
class ExportedModelState:
    model_id: str
    queue_band: int
    batch_fill_ratio: float
    predicted_batch_wait_ms: float
    predicted_queue_wait_ms: float
    predicted_service_ms: float
    predicted_interference: float
    predicted_externality: float
    temporal_pressure: float
    current_sm: int | None
    insertion_cost: float
    service_debt: float = 0.0
    recent_miss_debt: float = 0.0


@dataclass(frozen=True)
class NodeSnapshot:
    node_id: str
    sequence: int
    exported_ms: float
    valid_until_ms: float
    physical_sm: int
    free_sm: int
    residual_memory_mb: int
    active_sm: int
    context_switch_ms: float
    deployed_models: tuple[str, ...]
    models: tuple[ExportedModelState, ...]

    def model(self, model_id: str) -> ExportedModelState:
        try:
            return next(row for row in self.models if row.model_id == model_id)
        except StopIteration as error:
            raise EdgeStateError(f"snapshot {self.node_id} has no model {model_id}") from error


@dataclass(frozen=True)
class DeliveredSnapshot:
    snapshot: NodeSnapshot
    delivered_ms: float

    def age_ms(self, now_ms: float) -> float:
        return max(0.0, now_ms - self.snapshot.exported_ms)

    def valid(self, now_ms: float) -> bool:
        return now_ms <= self.snapshot.valid_until_ms


class PeerStateCache:
    """Holds only snapshots delivered to one node, never peer private state."""

    def __init__(self, owner_node: str) -> None:
        self.owner_node = owner_node
        self._delivered: dict[str, DeliveredSnapshot] = {}

    def deliver(self, snapshot: NodeSnapshot, delivered_ms: float) -> bool:
        if snapshot.node_id == self.owner_node:
            raise EdgeStateError("a peer cache cannot contain its owner's state")
        if not math.isfinite(delivered_ms) or delivered_ms < snapshot.exported_ms:
            raise EdgeStateError("snapshot delivery precedes export")
        previous = self._delivered.get(snapshot.node_id)
        if previous is not None and snapshot.sequence <= previous.snapshot.sequence:
            return False
        self._delivered[snapshot.node_id] = DeliveredSnapshot(snapshot, delivered_ms)
        return True

    def visible(self, now_ms: float, policy: str) -> tuple[DeliveredSnapshot, ...]:
        if policy == "local_only":
            return ()
        if policy not in {"partial_stale", "oracle_state"}:
            raise EdgeStateError(f"unknown state policy: {policy}")
        return tuple(
            row
            for _, row in sorted(self._delivered.items())
            if policy == "oracle_state" or row.valid(now_ms)
        )


__all__ = (
    "DeliveredSnapshot",
    "EdgeStateError",
    "ExportedModelState",
    "LocalModelView",
    "LocalNodeView",
    "NodeSnapshot",
    "PeerStateCache",
    "RunningView",
)
