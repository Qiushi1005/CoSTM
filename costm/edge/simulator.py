"""Causal discrete-event execution for eight independent edge controllers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import hashlib
import heapq
import json
import math
import random
from statistics import median
from typing import Any, Mapping, Sequence

from .contracts import EdgeContract, EdgeNode
from .placement import PlacementPlan, validate_placement
from .policies import (
    BatchView,
    DispatchAction,
    RouteCandidate,
    SPATIAL_SERVICE_HEADROOM,
    admit,
    batch_reason,
    next_batch_flush_ms,
    select_dispatch,
    select_route,
    should_defer_inss_coarse,
    should_defer_risk,
    should_defer_spatial,
)
from .profiles import CapacityCatalog, InterferenceCatalog
from .resources import EdgeResourcePlan
from .state import (
    ExportedModelState,
    LocalModelView,
    LocalNodeView,
    NodeSnapshot,
    PeerStateCache,
    RunningView,
)
from .workload import EdgeRequest


EPSILON_MS = 1e-8
EVENT_PRIORITY = {
    "batch_complete": 0,
    "response_complete": 1,
    "state_delivery": 2,
    "request_arrival": 3,
    "transfer_arrival": 3,
    "batch_flush": 4,
    "dispatch": 5,
    "state_publish": 6,
}


class EdgeSimulationError(RuntimeError):
    """Raised when the event engine cannot preserve a serving invariant."""


@dataclass(order=True)
class _Event:
    time_ms: float
    priority: int
    sequence: int
    kind: str = field(compare=False)
    payload: Any = field(compare=False)


@dataclass
class _RequestLife:
    request: EdgeRequest
    status: str = "offered"
    target_node: str | None = None
    route_reason: str | None = None
    predicted_e2e_ms: float | None = None
    route_snapshot_age_ms: float | None = None
    network_request_ms: float = 0.0
    network_response_ms: float = 0.0
    enqueue_ms: float | None = None
    batch_ready_ms: float | None = None
    batch_id: str | None = None
    batch_start_ms: float | None = None
    gpu_complete_ms: float | None = None
    response_ms: float | None = None
    sm: int | None = None
    actual_slowdown: float | None = None


@dataclass
class _QueuedRequest:
    request_id: str
    enqueued_ms: float
    response_ms: float
    ready_ms: float | None = None
    ready_reason: str | None = None


@dataclass
class _RunningBatch:
    batch_id: str
    model_id: str
    request_ids: tuple[str, ...]
    sm: int
    start_ms: float
    dispatch_reason: str
    isolated_service_ms: float
    context_switch_ms: float
    remaining_work_ms: float
    slowdown: float
    generation: int
    earliest_deadline_ms: float
    overlap_integral_ms: float = 0.0
    last_progress_ms: float = 0.0


@dataclass(frozen=True)
class EdgeSimulationResult:
    request_rows: tuple[Mapping[str, object], ...]
    routing_rows: tuple[Mapping[str, object], ...]
    batch_rows: tuple[Mapping[str, object], ...]
    resource_rows: tuple[Mapping[str, object], ...]
    state_rows: tuple[Mapping[str, object], ...]


def _combine_slowdowns(values: Sequence[float], cap: float) -> float:
    return min(cap, 1.0 + sum(max(0.0, value - 1.0) for value in values))


def _interference_provenance(values: Sequence[str]) -> str:
    selected = set(values)
    if not selected or selected == {"disabled"}:
        return "disabled"
    if "modeled" in selected:
        return "modeled"
    if "interpolated" in selected or len(selected) > 1:
        return "interpolated"
    return "measured"


def _deterministic_rng(seed: int, *parts: object) -> random.Random:
    material = ":".join(("costm-edge-sim", str(seed), *(str(item) for item in parts)))
    value = int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big")
    return random.Random(value)


class _NodeController:
    """Owns one node's exact state; peer controllers only see exported snapshots."""

    def __init__(
        self,
        contract: EdgeContract,
        node: EdgeNode,
        deployed_models: Sequence[str],
        capacity: CapacityCatalog,
        interference: InterferenceCatalog,
        resource_plan: EdgeResourcePlan | None,
    ) -> None:
        self.contract = contract
        self.node = node
        self.capacity = capacity
        self.interference = interference
        self.resource_plan = resource_plan
        self.deployed_models = tuple(sorted(deployed_models))
        self.peer_cache = PeerStateCache(node.node_id)
        self._queues = {model_id: deque() for model_id in self.deployed_models}
        self._queue_generation = {model_id: 0 for model_id in self.deployed_models}
        self._running: dict[str, _RunningBatch] = {}
        self._temporal_debt = {model_id: 0.0 for model_id in self.deployed_models}
        self._service_debt = {model_id: 0.0 for model_id in self.deployed_models}
        self._recent_miss_debt = {model_id: 0.0 for model_id in self.deployed_models}
        self._full_service_ms = {
            model_id: self.capacity.model(model_id)
            .context(max(self.contract.model(model_id).sm_choices))
            .p95_ms
            for model_id in self.deployed_models
        }
        self._work_reference_ms = median(self._full_service_ms.values())
        self._last_sm: dict[str, int] = {}
        self._last_update_ms = 0.0
        self._snapshot_sequence = 0
        self._batch_sequence = 0
        self._planned_pair: tuple[DispatchAction, ...] = ()
        self._quota_sm: dict[str, int] = {}
        if self.contract.policies.resource in {"static_mps", "inss_coarse"}:
            if resource_plan is None or resource_plan.mode in {"adaptive", "exclusive"}:
                raise EdgeSimulationError(
                    f"{self.contract.policies.resource} requires a coarse resource plan"
                )
            self._quota_sm = {
                model_id: resource_plan.quota(node.node_id, model_id)
                for model_id in self.deployed_models
            }

    @property
    def free_sm(self) -> int:
        return self.node.physical_sm - sum(row.sm for row in self._running.values())

    @property
    def residual_memory_mb(self) -> int:
        used = sum(self.contract.model(model_id).memory_mb for model_id in self.deployed_models)
        return self.node.memory_mb - used

    def has_model(self, model_id: str) -> bool:
        return model_id in self._queues

    def queue_generation(self, model_id: str) -> int:
        return self._queue_generation[model_id]

    def has_pending(self) -> bool:
        return bool(self._running) or any(self._queues.values())

    def reprovision(self) -> tuple[tuple[str, int, int], ...]:
        """Update coarse quotas at an epoch; running batches retain their context."""

        if self.resource_plan is None or not self.resource_plan.dynamic:
            return ()
        changes = []
        for model_id in self.deployed_models:
            choices = self.contract.model(model_id).sm_choices
            base = self.resource_plan.quota(self.node.node_id, model_id)
            base_index = choices.index(base)
            batch_size = self.contract.model(model_id).batch_size
            pressure = len(self._queues[model_id]) / batch_size + sum(
                batch.model_id == model_id for batch in self._running.values()
            )
            promotion = 2 if pressure >= 3.0 else 1 if pressure >= 1.5 else 0
            selected = choices[min(len(choices) - 1, base_index + promotion)]
            previous = self._quota_sm[model_id]
            if selected != previous:
                self._quota_sm[model_id] = selected
                changes.append((model_id, previous, selected))
        return tuple(changes)

    def advance(self, now_ms: float) -> None:
        elapsed = now_ms - self._last_update_ms
        if elapsed < -EPSILON_MS:
            raise EdgeSimulationError("node time moved backwards")
        if elapsed <= EPSILON_MS:
            self._last_update_ms = max(self._last_update_ms, now_ms)
            return
        for batch in self._running.values():
            completed_work = elapsed / batch.slowdown
            batch.remaining_work_ms = max(0.0, batch.remaining_work_ms - completed_work)
            batch.overlap_integral_ms += elapsed * max(0.0, batch.slowdown - 1.0)
            batch.last_progress_ms = now_ms
            if self.contract.policies.slo == "work_aware":
                self._service_debt[batch.model_id] = max(
                    0.0,
                    self._service_debt[batch.model_id]
                    - completed_work / self._full_service_ms[batch.model_id],
                )
        for model_id, queue in self._queues.items():
            if queue:
                deadline = self.contract.model(model_id).deadline_ms
                self._temporal_debt[model_id] += elapsed * len(queue) / deadline
                if self.contract.policies.slo == "work_aware":
                    batch_size = self.contract.model(model_id).batch_size
                    batch_equivalents = max(1.0, len(queue) / batch_size)
                    work_weight = math.sqrt(
                        self._full_service_ms[model_id] / self._work_reference_ms
                    )
                    self._service_debt[model_id] = min(
                        2.0,
                        self._service_debt[model_id]
                        + elapsed
                        * batch_equivalents
                        * work_weight
                        / deadline,
                    )
        for batch in self._running.values():
            self._temporal_debt[batch.model_id] = max(
                0.0,
                self._temporal_debt[batch.model_id]
                - elapsed / self.contract.model(batch.model_id).deadline_ms,
            )
        self._last_update_ms = now_ms

    def record_outcome(self, model_id: str, within_slo: bool) -> None:
        if self.contract.policies.slo != "work_aware":
            return
        self._recent_miss_debt[model_id] = (
            self._recent_miss_debt[model_id] * 0.9
            + (0.0 if within_slo else 0.1)
        )

    def local_view(self, now_ms: float) -> LocalNodeView:
        models = []
        for model_id in self.deployed_models:
            queue = self._queues[model_id]
            running = next(
                (batch for batch in self._running.values() if batch.model_id == model_id),
                None,
            )
            models.append(
                LocalModelView(
                    model_id=model_id,
                    queue_items=len(queue),
                    oldest_arrival_ms=queue[0].enqueued_ms if queue else None,
                    earliest_deadline_ms=None,
                    current_sm=running.sm if running else self._last_sm.get(model_id),
                    temporal_debt=self._temporal_debt[model_id],
                )
            )
        return LocalNodeView(
            node_id=self.node.node_id,
            now_ms=now_ms,
            physical_sm=self.node.physical_sm,
            free_sm=self.free_sm,
            residual_memory_mb=self.residual_memory_mb,
            models=tuple(models),
            running=tuple(
                RunningView(
                    batch_id=batch.batch_id,
                    model_id=batch.model_id,
                    sm=batch.sm,
                    remaining_ms=batch.remaining_work_ms,
                    slowdown=batch.slowdown,
                    earliest_deadline_ms=batch.earliest_deadline_ms,
                )
                for batch in sorted(self._running.values(), key=lambda row: row.batch_id)
            ),
        )

    def _estimate_contexts(
        self, model_id: str
    ) -> tuple[tuple[int, float, tuple[_RunningBatch, ...]], ...]:
        model_choices = self.contract.model(model_id).sm_choices
        if self.contract.policies.resource in {"temporal_only", "exclusive"}:
            if self._running:
                wait = min(
                    batch.remaining_work_ms * batch.slowdown
                    for batch in self._running.values()
                )
                return ((max(model_choices), wait, ()),)
            return ((max(model_choices), 0.0, ()),)
        choices = (
            (self._quota_sm[model_id],)
            if self.contract.policies.resource in {"static_mps", "inss_coarse"}
            else model_choices
        )
        options: list[tuple[int, float, tuple[_RunningBatch, ...]]] = []
        legal = [sm for sm in choices if sm <= self.free_sm]
        if legal:
            options.append((max(legal), 0.0, tuple(self._running.values())))
        if self._running:
            release_times = sorted(
                {
                    batch.remaining_work_ms * batch.slowdown
                    for batch in self._running.values()
                }
            )
            for wait in release_times:
                survivors = tuple(
                    batch
                    for batch in self._running.values()
                    if batch.remaining_work_ms * batch.slowdown
                    > wait + EPSILON_MS
                )
                future_free_sm = self.node.physical_sm - sum(
                    batch.sm for batch in survivors
                )
                future_legal = [sm for sm in choices if sm <= future_free_sm]
                if future_legal:
                    options.append((max(future_legal), wait, survivors))
        if not options:
            raise EdgeSimulationError(f"no schedulable context estimate for {model_id}")
        return tuple(options)

    def quote_local(
        self,
        model_id: str,
        now_ms: float,
        deadline_ms: float,
        network_request_ms: float = 0.0,
        network_response_ms: float = 0.0,
    ) -> RouteCandidate:
        if not self.has_model(model_id):
            raise EdgeSimulationError(f"{self.node.node_id} cannot quote undeployed {model_id}")
        model = self.contract.model(model_id)
        queue = self._queues[model_id]
        candidates = []
        for sm, resource_wait, active_batches in self._estimate_contexts(model_id):
            context = self.capacity.model(model_id).context(sm)
            interference_values = [
                self.interference.estimate(
                    model_id,
                    batch.model_id,
                    sm,
                    batch.sm,
                    self.contract.policies.interference,
                ).slowdown
                for batch in active_batches
                if sm + batch.sm <= self.node.physical_sm
            ]
            slowdown = _combine_slowdowns(
                interference_values, self.contract.runtime.interference_cap
            )
            predicted_service = context.p95_ms * slowdown
            if len(queue) + 1 >= model.batch_size:
                batch_wait = 0.0
            elif queue:
                oldest = queue[0].enqueued_ms
                batch_wait = max(
                    0.0,
                    min(
                        oldest + self.contract.runtime.max_batch_wait_ms,
                        oldest
                        + deadline_ms
                        - predicted_service
                        - network_response_ms,
                    )
                    - now_ms,
                )
            else:
                batch_wait = min(
                    self.contract.runtime.max_batch_wait_ms / 2.0,
                    max(
                        0.0,
                        deadline_ms - predicted_service - network_response_ms,
                    )
                    / 2.0,
                )
            queued_batches = len(queue) // model.batch_size
            queue_wait = resource_wait + queued_batches * predicted_service
            externality = 0.0
            for batch in active_batches:
                if sm + batch.sm > self.node.physical_sm:
                    continue
                imposed = self.interference.estimate(
                    batch.model_id,
                    model_id,
                    batch.sm,
                    sm,
                    self.contract.policies.interference,
                ).slowdown
                externality += (
                    (imposed - 1.0)
                    * batch.remaining_work_ms
                    * len(batch.request_ids)
                    / self.contract.model(batch.model_id).deadline_ms
                )
            switch = (
                self.contract.runtime.context_switch_ms
                if model_id in self._last_sm and self._last_sm[model_id] != sm
                else 0.0
            )
            e2e = (
                network_request_ms
                + batch_wait
                + queue_wait
                + switch
                + predicted_service
                + network_response_ms
            )
            candidates.append(
                RouteCandidate(
                    node_id=self.node.node_id,
                    local=network_request_ms == 0.0
                    and network_response_ms == 0.0,
                    snapshot_age_ms=0.0,
                    network_request_ms=network_request_ms,
                    batch_wait_ms=batch_wait,
                    queue_wait_ms=queue_wait,
                    service_ms=context.p95_ms,
                    context_switch_ms=switch,
                    interference=slowdown,
                    externality=externality,
                    network_response_ms=network_response_ms,
                    predicted_e2e_ms=e2e,
                    deadline_ms=deadline_ms,
                )
            )
        if self.contract.policies.routing == "marginal_cost":
            return min(
                candidates,
                key=lambda row: (
                    row.marginal_cost(self.contract.runtime.slo_penalty),
                    row.predicted_e2e_ms,
                ),
            )
        return min(
            candidates,
            key=lambda row: (
                not row.within_slo,
                row.predicted_e2e_ms,
            ),
        )

    def quote_snapshot(
        self,
        snapshot: NodeSnapshot,
        model_id: str,
        now_ms: float,
        deadline_ms: float,
        network_request_ms: float,
        network_response_ms: float,
    ) -> RouteCandidate:
        model = snapshot.model(model_id)
        age = max(0.0, now_ms - snapshot.exported_ms)
        # Other models can consume a node after its last export even when this
        # model's own queue was empty. Use the larger local and node-wide
        # pressure as the uncertainty carried by a stale remote quote.
        stale_pressure = min(
            1.0,
            max(
                model.temporal_pressure,
                snapshot.active_sm / snapshot.physical_sm,
            ),
        )
        stale_penalty = min(age, self.contract.state.validity_ms) * stale_pressure
        queue_wait = model.predicted_queue_wait_ms + stale_penalty
        e2e = (
            network_request_ms
            + model.predicted_batch_wait_ms
            + queue_wait
            + snapshot.context_switch_ms
            + model.predicted_service_ms * model.predicted_interference
            + network_response_ms
        )
        return RouteCandidate(
            node_id=snapshot.node_id,
            local=False,
            snapshot_age_ms=age,
            network_request_ms=network_request_ms,
            batch_wait_ms=model.predicted_batch_wait_ms,
            queue_wait_ms=queue_wait,
            service_ms=model.predicted_service_ms,
            context_switch_ms=snapshot.context_switch_ms,
            interference=model.predicted_interference,
            externality=model.predicted_externality,
            network_response_ms=network_response_ms,
            predicted_e2e_ms=e2e,
            deadline_ms=deadline_ms,
        )

    def export_snapshot(self, now_ms: float, *, exported_ms: float | None = None) -> NodeSnapshot:
        self._snapshot_sequence += 1
        timestamp = now_ms if exported_ms is None else exported_ms
        model_rows = []
        for model_id in self.deployed_models:
            quote = self.quote_local(model_id, now_ms, self.contract.model(model_id).deadline_ms)
            queue = self._queues[model_id]
            batch_size = self.contract.model(model_id).batch_size
            queue_band = 0 if not queue else 1 if len(queue) < batch_size else 2 if len(queue) < 2 * batch_size else 3
            current = next(
                (batch.sm for batch in self._running.values() if batch.model_id == model_id),
                self._last_sm.get(model_id),
            )
            pressure = min(
                4.0,
                len(queue) / batch_size
                + sum(batch.model_id == model_id for batch in self._running.values()),
            )
            model_rows.append(
                ExportedModelState(
                    model_id=model_id,
                    queue_band=queue_band,
                    batch_fill_ratio=(len(queue) % batch_size) / batch_size,
                    predicted_batch_wait_ms=quote.batch_wait_ms,
                    predicted_queue_wait_ms=quote.queue_wait_ms,
                    predicted_service_ms=quote.service_ms,
                    predicted_interference=quote.interference,
                    predicted_externality=quote.externality,
                    temporal_pressure=pressure,
                    current_sm=current,
                    insertion_cost=quote.marginal_cost(self.contract.runtime.slo_penalty),
                    service_debt=self._service_debt[model_id],
                    recent_miss_debt=self._recent_miss_debt[model_id],
                )
            )
        return NodeSnapshot(
            node_id=self.node.node_id,
            sequence=self._snapshot_sequence,
            exported_ms=timestamp,
            valid_until_ms=timestamp + self.contract.state.validity_ms,
            physical_sm=self.node.physical_sm,
            free_sm=self.free_sm,
            residual_memory_mb=self.residual_memory_mb,
            active_sm=self.node.physical_sm - self.free_sm,
            context_switch_ms=self.contract.runtime.context_switch_ms,
            deployed_models=self.deployed_models,
            models=tuple(model_rows),
        )

    def enqueue(self, request_id: str, model_id: str, now_ms: float, response_ms: float) -> None:
        if not self.has_model(model_id):
            raise EdgeSimulationError(f"request reached undeployed {model_id} on {self.node.node_id}")
        self._queues[model_id].append(_QueuedRequest(request_id, now_ms, response_ms))
        self._queue_generation[model_id] += 1

    def batch_view(
        self,
        model_id: str,
        now_ms: float,
        lives: Mapping[str, _RequestLife],
    ) -> BatchView | None:
        queue = self._queues[model_id]
        if not queue:
            return None
        model = self.contract.model(model_id)
        quote = self.quote_local(
            model_id,
            now_ms,
            model.deadline_ms,
        )
        return BatchView(
            model_id=model_id,
            now_ms=now_ms,
            queue_items=len(queue),
            batch_size=model.batch_size,
            oldest_arrival_ms=queue[0].enqueued_ms,
            earliest_deadline_ms=min(
                lives[row.request_id].request.absolute_deadline_ms for row in queue
            ),
            predicted_service_ms=(
                quote.service_ms * quote.interference + quote.context_switch_ms
            ),
            response_ms=max(row.response_ms for row in queue),
            max_wait_ms=self.contract.runtime.max_batch_wait_ms,
            predicted_queue_wait_ms=quote.queue_wait_ms,
        )

    def mark_ready(
        self, model_id: str, now_ms: float, lives: Mapping[str, _RequestLife]
    ) -> str | None:
        queue = self._queues[model_id]
        if queue and queue[0].ready_reason is not None:
            reason = queue[0].ready_reason
            self.force_ready(model_id, now_ms, reason)
            return reason
        view = self.batch_view(model_id, now_ms, lives)
        if view is None:
            return None
        reason = batch_reason(self.contract.policies.batching, view)
        if reason is not None:
            self.force_ready(model_id, now_ms, reason)
        return reason

    def force_ready(self, model_id: str, now_ms: float, reason: str) -> None:
        queue = self._queues[model_id]
        batch_size = self.contract.model(model_id).batch_size
        for row in list(queue)[:batch_size]:
            if row.ready_ms is None:
                row.ready_ms = now_ms
                row.ready_reason = reason

    def next_flush(
        self, model_id: str, now_ms: float, lives: Mapping[str, _RequestLife]
    ) -> tuple[float, str] | None:
        view = self.batch_view(model_id, now_ms, lives)
        if view is None:
            return None
        flush = next_batch_flush_ms(self.contract.policies.batching, view)
        if flush is None:
            return None
        if view.queue_items >= view.batch_size:
            reason = "full"
        elif (
            self.contract.policies.batching == "deadline"
            and flush < view.oldest_arrival_ms + view.max_wait_ms - EPSILON_MS
        ):
            reason = "deadline"
        else:
            reason = "timeout"
        return flush, reason

    def dispatch_actions(
        self, now_ms: float, lives: Mapping[str, _RequestLife]
    ) -> tuple[DispatchAction, ...]:
        free_sm = self.free_sm
        if self._planned_pair:
            pending = tuple(row for row in self._planned_pair if row.sm <= free_sm)
            if len(pending) != len(self._planned_pair):
                raise EdgeSimulationError("planned spatial pair no longer fits")
            return pending
        if free_sm <= 0 or len(self._running) >= 2 or (
            self.contract.policies.resource in {"temporal_only", "exclusive"}
            and self._running
        ):
            return ()
        ready: list[tuple[str, str, BatchView]] = []
        for model_id in self.deployed_models:
            reason = self.mark_ready(model_id, now_ms, lives)
            if reason is not None:
                view = self.batch_view(model_id, now_ms, lives)
                assert view is not None
                ready.append((model_id, reason, view))
        if not ready:
            return ()
        actions = []
        risk_aware = self.contract.policies.resource == "risk_aware"
        for model_id, _, view in ready:
            model_choices = self.contract.model(model_id).sm_choices
            if self.contract.policies.resource in {"temporal_only", "exclusive"}:
                sm_choices = (max(model_choices),)
            elif self.contract.policies.resource in {"static_mps", "inss_coarse"}:
                quota = self._quota_sm[model_id]
                sm_choices = (quota,) if quota <= free_sm else ()
            else:
                sm_choices = tuple(sm for sm in model_choices if sm <= free_sm)
            queue = self._queues[model_id]
            batch_items = min(len(queue), view.batch_size)
            for sm in sm_choices:
                context = self.capacity.model(model_id).context(sm)
                estimates = [
                    self.interference.estimate(
                        model_id,
                        batch.model_id,
                        sm,
                        batch.sm,
                        self.contract.policies.interference,
                    )
                    for batch in self._running.values()
                    if sm + batch.sm <= self.node.physical_sm
                ]
                slowdown = _combine_slowdowns(
                    [
                        estimate.mean_slowdown if risk_aware else estimate.slowdown
                        for estimate in estimates
                    ],
                    self.contract.runtime.interference_cap,
                )
                tail_slowdown = _combine_slowdowns(
                    [estimate.tail_slowdown for estimate in estimates],
                    self.contract.runtime.interference_cap,
                )
                externality = 0.0
                tail_externality = 0.0
                tail_risk_externality = 0.0
                incumbent_slo_losses = 0
                for batch in self._running.values():
                    if sm + batch.sm > self.node.physical_sm:
                        continue
                    imposed_estimate = self.interference.estimate(
                        batch.model_id,
                        model_id,
                        batch.sm,
                        sm,
                        self.contract.policies.interference,
                    )
                    imposed = (
                        imposed_estimate.mean_slowdown
                        if risk_aware
                        else imposed_estimate.slowdown
                    )
                    tail_imposed = imposed_estimate.tail_slowdown
                    concurrent_slowdown = min(
                        self.contract.runtime.interference_cap,
                        batch.slowdown + max(0.0, imposed - 1.0),
                    )
                    added_delay = batch.remaining_work_ms * max(
                        0.0, concurrent_slowdown - batch.slowdown
                    )
                    incumbent_items = len(batch.request_ids)
                    externality += added_delay * incumbent_items
                    tail_concurrent_slowdown = min(
                        self.contract.runtime.interference_cap,
                        batch.slowdown + max(0.0, tail_imposed - 1.0),
                    )
                    tail_added_delay = batch.remaining_work_ms * max(
                        0.0, tail_concurrent_slowdown - batch.slowdown
                    )
                    tail_externality += tail_added_delay * incumbent_items
                    response_ms = max(
                        lives[request_id].network_response_ms
                        for request_id in batch.request_ids
                    )
                    current_finish = (
                        now_ms
                        + batch.remaining_work_ms * batch.slowdown
                        + response_ms
                    )
                    incumbent_deadline = self.contract.model(batch.model_id).deadline_ms
                    if risk_aware:
                        current_risk = max(
                            0.0, current_finish - batch.earliest_deadline_ms
                        ) / incumbent_deadline
                        concurrent_risk = max(
                            0.0,
                            current_finish
                            + tail_added_delay
                            - batch.earliest_deadline_ms,
                        ) / incumbent_deadline
                        tail_risk_externality += (
                            concurrent_risk - current_risk
                        ) * incumbent_items
                        if (
                            current_finish <= batch.earliest_deadline_ms
                            and current_finish + tail_added_delay
                            > batch.earliest_deadline_ms
                        ):
                            incumbent_slo_losses += incumbent_items
                    elif (
                        current_finish <= batch.earliest_deadline_ms
                        and current_finish + added_delay
                        > batch.earliest_deadline_ms
                    ):
                        incumbent_slo_losses += incumbent_items
                switch = (
                    self.contract.runtime.context_switch_ms
                    if model_id in self._last_sm and self._last_sm[model_id] != sm
                    else 0.0
                )
                actions.append(
                    DispatchAction(
                        model_id=model_id,
                        sm=sm,
                        batch_items=batch_items,
                        oldest_arrival_ms=view.oldest_arrival_ms,
                        earliest_deadline_ms=view.earliest_deadline_ms,
                        service_ms=context.p95_ms,
                        tail_service_ms=context.p99_ms,
                        interference=slowdown,
                        tail_interference=tail_slowdown,
                        externality=externality,
                        tail_externality=tail_externality,
                        tail_risk_externality=(
                            tail_risk_externality if risk_aware else 0.0
                        ),
                        context_switch_ms=switch,
                        temporal_debt=self._temporal_debt[model_id],
                        free_sm_after=free_sm - sm,
                        response_ms=view.response_ms,
                        incumbent_slo_losses=incumbent_slo_losses,
                        service_debt=self._service_debt[model_id],
                        recent_miss_debt=self._recent_miss_debt[model_id],
                        backlog_items=len(queue),
                        model_deadline_ms=self.contract.model(model_id).deadline_ms,
                        interference_provenance=_interference_provenance(
                            [estimate.provenance for estimate in estimates]
                        ),
                    )
                )
        if self.contract.policies.resource == "spatial_only" and len(ready) > 1:
            return tuple(
                replace(
                    action,
                    externality=action.externality + action.sm / self.node.physical_sm,
                )
                for action in actions
            )
        if self.contract.policies.resource in {
            "spatiotemporal",
            "risk_aware",
        } and not self._running:
            pair = self._beneficial_initial_pair(actions, now_ms)
            if pair is not None:
                self._planned_pair = pair
                return pair
        return tuple(actions)

    def _beneficial_initial_pair(
        self, actions: Sequence[DispatchAction], now_ms: float
    ) -> tuple[DispatchAction, DispatchAction] | None:
        """Return a legal pair only when it beats the best serial completion plan."""

        risk_aware = self.contract.policies.resource == "risk_aware"
        full = {
            model_id: max(
                (row for row in actions if row.model_id == model_id),
                key=lambda row: row.sm,
            )
            for model_id in {row.model_id for row in actions}
        }
        best: tuple[tuple[float, ...], DispatchAction, DispatchAction] | None = None
        for first in actions:
            for second in actions:
                if first.model_id >= second.model_id or first.sm + second.sm > self.node.physical_sm:
                    continue
                first_estimate = self.interference.estimate(
                    first.model_id,
                    second.model_id,
                    first.sm,
                    second.sm,
                    self.contract.policies.interference,
                )
                second_estimate = self.interference.estimate(
                    second.model_id,
                    first.model_id,
                    second.sm,
                    first.sm,
                    self.contract.policies.interference,
                )
                first_slowdown = (
                    first_estimate.mean_slowdown
                    if risk_aware
                    else first_estimate.slowdown
                )
                second_slowdown = (
                    second_estimate.mean_slowdown
                    if risk_aware
                    else second_estimate.slowdown
                )
                first_tail_slowdown = first_estimate.tail_slowdown
                second_tail_slowdown = second_estimate.tail_slowdown
                first_parallel_gpu = (
                    first.service_ms * first_slowdown + first.context_switch_ms
                )
                second_parallel_gpu = (
                    second.service_ms * second_slowdown + second.context_switch_ms
                )
                first_parallel = (
                    first_parallel_gpu * SPATIAL_SERVICE_HEADROOM
                    + first.response_ms
                )
                second_parallel = (
                    second_parallel_gpu * SPATIAL_SERVICE_HEADROOM
                    + second.response_ms
                )
                first_parallel_tail = (
                    first.tail_service_ms * first_tail_slowdown
                    + first.context_switch_ms
                    + first.response_ms
                )
                second_parallel_tail = (
                    second.tail_service_ms * second_tail_slowdown
                    + second.context_switch_ms
                    + second.response_ms
                )
                first_full = full[first.model_id].predicted_finish_ms
                second_full = full[second.model_id].predicted_finish_ms
                first_full_tail = full[first.model_id].predicted_tail_finish_ms
                second_full_tail = full[second.model_id].predicted_tail_finish_ms
                first_items = first.batch_items
                second_items = second.batch_items
                serial_orders = (
                    (
                        first_items
                        * int(
                            now_ms + first_full + first.response_ms
                            <= first.earliest_deadline_ms
                        )
                        + second_items
                        * int(
                            now_ms
                            + first_full
                            + second_full
                            + second.response_ms
                            <= second.earliest_deadline_ms
                        ),
                        first_items * (first_full + first.response_ms)
                        + second_items
                        * (first_full + second_full + second.response_ms),
                    ),
                    (
                        second_items
                        * int(
                            now_ms + second_full + second.response_ms
                            <= second.earliest_deadline_ms
                        )
                        + first_items
                        * int(
                            now_ms
                            + second_full
                            + first_full
                            + first.response_ms
                            <= first.earliest_deadline_ms
                        ),
                        second_items * (second_full + second.response_ms)
                        + first_items
                        * (second_full + first_full + first.response_ms),
                    ),
                )
                serial_met, serial_sum = max(
                    serial_orders, key=lambda row: (row[0], -row[1])
                )
                if risk_aware:
                    serial_tail_orders = (
                        (
                            first_items
                            * int(
                                now_ms + first_full_tail + first.response_ms
                                <= first.earliest_deadline_ms
                            )
                            + second_items
                            * int(
                                now_ms
                                + first_full_tail
                                + second_full_tail
                                + second.response_ms
                                <= second.earliest_deadline_ms
                            ),
                            first_items
                            * max(
                                0.0,
                                now_ms
                                + first_full_tail
                                + first.response_ms
                                - first.earliest_deadline_ms,
                            )
                            / first.model_deadline_ms
                            + second_items
                            * max(
                                0.0,
                                now_ms
                                + first_full_tail
                                + second_full_tail
                                + second.response_ms
                                - second.earliest_deadline_ms,
                            )
                            / second.model_deadline_ms,
                        ),
                        (
                            second_items
                            * int(
                                now_ms + second_full_tail + second.response_ms
                                <= second.earliest_deadline_ms
                            )
                            + first_items
                            * int(
                                now_ms
                                + second_full_tail
                                + first_full_tail
                                + first.response_ms
                                <= first.earliest_deadline_ms
                            ),
                            second_items
                            * max(
                                0.0,
                                now_ms
                                + second_full_tail
                                + second.response_ms
                                - second.earliest_deadline_ms,
                            )
                            / second.model_deadline_ms
                            + first_items
                            * max(
                                0.0,
                                now_ms
                                + second_full_tail
                                + first_full_tail
                                + first.response_ms
                                - first.earliest_deadline_ms,
                            )
                            / first.model_deadline_ms,
                        ),
                    )
                    serial_tail_met, serial_tail_risk = min(
                        serial_tail_orders, key=lambda row: (-row[0], row[1])
                    )
                parallel_met = first_items * int(
                    now_ms
                    + first_parallel
                    <= first.earliest_deadline_ms
                ) + second_items * int(
                    now_ms
                    + second_parallel
                    <= second.earliest_deadline_ms
                )
                parallel_tail_met = first_items * int(
                    now_ms + first_parallel_tail <= first.earliest_deadline_ms
                ) + second_items * int(
                    now_ms + second_parallel_tail <= second.earliest_deadline_ms
                )
                parallel_sum = (
                    first_items * first_parallel + second_items * second_parallel
                )
                parallel_tail_risk = (
                    first_items
                    * max(
                        0.0,
                        now_ms
                        + first_parallel_tail
                        - first.earliest_deadline_ms,
                    )
                    / first.model_deadline_ms
                    + second_items
                    * max(
                        0.0,
                        now_ms
                        + second_parallel_tail
                        - second.earliest_deadline_ms,
                    )
                    / second.model_deadline_ms
                )
                if parallel_met < serial_met or (
                    parallel_met == serial_met and parallel_sum > serial_sum
                ):
                    continue
                if (
                    risk_aware
                    and parallel_met == serial_met
                    and parallel_tail_met < serial_tail_met
                ):
                    continue
                score = (
                    -float(parallel_met - serial_met),
                    -float(parallel_met),
                    parallel_tail_risk if risk_aware else 0.0,
                    parallel_sum,
                    max(
                        first_parallel_tail if risk_aware else first_parallel,
                        second_parallel_tail if risk_aware else second_parallel,
                    ),
                    float(first.sm + second.sm),
                )
                selected_first = replace(
                    first,
                    interference=first_slowdown,
                    externality=(second_slowdown - 1.0) * second.service_ms,
                    tail_interference=first_tail_slowdown,
                    tail_externality=(second_tail_slowdown - 1.0)
                    * second.tail_service_ms,
                    interference_provenance=first_estimate.provenance,
                )
                selected_second = replace(
                    second,
                    interference=second_slowdown,
                    externality=(first_slowdown - 1.0) * first.service_ms,
                    tail_interference=second_tail_slowdown,
                    tail_externality=(first_tail_slowdown - 1.0)
                    * first.tail_service_ms,
                    interference_provenance=second_estimate.provenance,
                )
                candidate = (score, selected_first, selected_second)
                if best is None or candidate[0] < best[0]:
                    best = candidate
        return None if best is None else (best[1], best[2])

    def should_defer(self, action: DispatchAction, now_ms: float) -> bool:
        if not self._running:
            return False
        if self.contract.policies.resource == "inss_coarse":
            return should_defer_inss_coarse(action, now_ms=now_ms)
        if any(
            row.model_id == action.model_id and row.sm == action.sm
            for row in self._planned_pair
        ):
            return False
        earliest_release = min(
            batch.remaining_work_ms * batch.slowdown
            for batch in self._running.values()
        )
        serial_sm = (
            self._quota_sm[action.model_id]
            if self.contract.policies.resource == "inss_coarse"
            else max(self.contract.model(action.model_id).sm_choices)
        )
        full_context = self.capacity.model(action.model_id).context(serial_sm)
        full_service = full_context.p95_ms
        full_tail_service = full_context.p99_ms
        if action.model_id in self._last_sm and self._last_sm[action.model_id] != serial_sm:
            full_service += self.contract.runtime.context_switch_ms
            full_tail_service += self.contract.runtime.context_switch_ms
        if self.contract.policies.resource == "risk_aware":
            return should_defer_risk(
                action,
                now_ms=now_ms,
                earliest_release_ms=earliest_release,
                serial_service_ms=full_service,
                serial_tail_service_ms=full_tail_service,
                hold_limit_ms=self.contract.runtime.hold_limit_ms,
            )
        return should_defer_spatial(
            action,
            now_ms=now_ms,
            earliest_release_ms=earliest_release,
            serial_service_ms=full_service,
            hold_limit_ms=self.contract.runtime.hold_limit_ms,
        )

    def start_batch(
        self,
        action: DispatchAction,
        reason: str,
        now_ms: float,
        lives: Mapping[str, _RequestLife],
    ) -> _RunningBatch:
        queue = self._queues[action.model_id]
        selected = tuple(queue.popleft() for _ in range(min(action.batch_items, len(queue))))
        if not selected or any(row.ready_ms is None for row in selected):
            raise EdgeSimulationError("dispatch attempted a batch that is not ready")
        if action.sm > self.free_sm:
            raise EdgeSimulationError("dispatch overcommits physical SMs")
        self._queue_generation[action.model_id] += 1
        self._batch_sequence += 1
        batch_id = f"{self.node.node_id}-batch{self._batch_sequence:08d}"
        samples = self.capacity.model(action.model_id).context(action.sm).samples_ms
        rng = _deterministic_rng(self.contract.seed, batch_id, action.model_id, action.sm)
        service = samples[rng.randrange(len(samples))]
        switch = (
            self.contract.runtime.context_switch_ms
            if action.model_id in self._last_sm
            and self._last_sm[action.model_id] != action.sm
            else 0.0
        )
        self._last_sm[action.model_id] = action.sm
        batch = _RunningBatch(
            batch_id=batch_id,
            model_id=action.model_id,
            request_ids=tuple(row.request_id for row in selected),
            sm=action.sm,
            start_ms=now_ms,
            dispatch_reason=reason,
            isolated_service_ms=service,
            context_switch_ms=switch,
            remaining_work_ms=service + switch,
            slowdown=1.0,
            generation=0,
            earliest_deadline_ms=min(
                lives[row.request_id].request.absolute_deadline_ms for row in selected
            ),
            last_progress_ms=now_ms,
        )
        self._running[batch_id] = batch
        if self._planned_pair:
            self._planned_pair = tuple(
                row
                for row in self._planned_pair
                if not (row.model_id == action.model_id and row.sm == action.sm)
            )
        for row in selected:
            life = lives[row.request_id]
            life.batch_ready_ms = row.ready_ms
            life.batch_id = batch_id
            life.batch_start_ms = now_ms
            life.sm = action.sm
            life.status = "running"
        self._temporal_debt[action.model_id] = max(
            0.0,
            self._temporal_debt[action.model_id]
            - len(selected) / self.contract.model(action.model_id).batch_size,
        )
        return batch

    def recompute_running(self) -> tuple[_RunningBatch, ...]:
        for batch in self._running.values():
            slowdowns = [
                self.interference.estimate(
                    batch.model_id,
                    other.model_id,
                    batch.sm,
                    other.sm,
                    "directional",
                ).slowdown
                for other in self._running.values()
                if other.batch_id != batch.batch_id
            ]
            batch.slowdown = _combine_slowdowns(
                slowdowns, self.contract.runtime.interference_cap
            )
            batch.generation += 1
        return tuple(self._running.values())

    def complete_batch(self, batch_id: str, generation: int, now_ms: float) -> _RunningBatch | None:
        batch = self._running.get(batch_id)
        if batch is None or generation != batch.generation:
            return None
        if batch.remaining_work_ms > 1e-6:
            return None
        return self._running.pop(batch_id)

    def running(self, batch_id: str) -> _RunningBatch | None:
        return self._running.get(batch_id)

    def queued_request_ids(self) -> tuple[str, ...]:
        return tuple(row.request_id for queue in self._queues.values() for row in queue)


class _Engine:
    def __init__(
        self,
        contract: EdgeContract,
        capacity: CapacityCatalog,
        interference: InterferenceCatalog,
        placement: PlacementPlan,
        requests: Sequence[EdgeRequest],
        resource_plan: EdgeResourcePlan | None,
    ) -> None:
        validate_placement(contract, placement)
        self.contract = contract
        self.capacity = capacity
        self.interference = interference
        self.placement = placement
        self.requests = tuple(requests)
        self.controllers = {
            node.node_id: _NodeController(
                contract,
                node,
                placement.models_for_node(node.node_id),
                capacity,
                interference,
                resource_plan,
            )
            for node in contract.nodes
        }
        self.lives = {row.request_id: _RequestLife(row) for row in self.requests}
        if len(self.lives) != len(self.requests):
            raise EdgeSimulationError("workload contains duplicate request IDs")
        self._events: list[_Event] = []
        self._sequence = 0
        self.routing_rows: list[dict[str, object]] = []
        self.batch_rows: list[dict[str, object]] = []
        self.batch_index: dict[str, dict[str, object]] = {}
        self.resource_rows: list[dict[str, object]] = []
        self.state_rows: list[dict[str, object]] = []

    def schedule(self, time_ms: float, kind: str, payload: Any = None) -> None:
        if kind not in EVENT_PRIORITY or not math.isfinite(time_ms) or time_ms < -EPSILON_MS:
            raise EdgeSimulationError(f"invalid event {kind}@{time_ms}")
        self._sequence += 1
        heapq.heappush(
            self._events,
            _Event(max(0.0, time_ms), EVENT_PRIORITY[kind], self._sequence, kind, payload),
        )

    def _network(self, request_id: str, target_node: str, local: bool) -> tuple[float, float]:
        if local:
            return 0.0, 0.0
        total = self.contract.offload_total_ms
        if self.contract.network.jitter_ms:
            rng = _deterministic_rng(self.contract.seed, "network", request_id, target_node)
            total = max(0.0, total + rng.uniform(-self.contract.network.jitter_ms, self.contract.network.jitter_ms))
        request = total * self.contract.network.request_fraction
        return request, total - request

    def bootstrap(self) -> None:
        for request in self.requests:
            self.schedule(request.arrival_ms, "request_arrival", request.request_id)
        delay = self.contract.state.dissemination_ms
        for source in self.controllers.values():
            snapshot = source.export_snapshot(0.0, exported_ms=-delay)
            self._record_state("export", snapshot, 0.0, None)
            receivers = []
            for target in self.controllers.values():
                if target.node.node_id == source.node.node_id:
                    continue
                target.peer_cache.deliver(snapshot, 0.0)
                receivers.append(target.node.node_id)
            self._record_state("delivery", snapshot, 0.0, ",".join(receivers))
        first_publish = self.contract.state.epoch_ms
        for node_id in self.controllers:
            self.schedule(first_publish, "state_publish", node_id)

    def _record_state(
        self,
        event: str,
        snapshot: NodeSnapshot,
        event_ms: float,
        receiver: str | None,
    ) -> None:
        self.state_rows.append(
            {
                "event": event,
                "source_node": snapshot.node_id,
                "receiver_node": "" if receiver is None else receiver,
                "sequence": snapshot.sequence,
                "exported_ms": snapshot.exported_ms,
                "event_ms": event_ms,
                "age_ms": max(0.0, event_ms - snapshot.exported_ms),
                "valid_until_ms": snapshot.valid_until_ms,
                "free_sm": snapshot.free_sm,
                "active_sm": snapshot.active_sm,
                "residual_memory_mb": snapshot.residual_memory_mb,
                "deployed_models": json.dumps(snapshot.deployed_models, separators=(",", ":")),
                "models": json.dumps(
                    [row.__dict__ for row in snapshot.models],
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            }
        )

    def _route_candidates(self, life: _RequestLife, now_ms: float) -> tuple[RouteCandidate, ...]:
        request = life.request
        ingress = self.controllers[request.ingress_node]
        candidates: list[RouteCandidate] = []
        if ingress.has_model(request.model_id):
            candidates.append(
                ingress.quote_local(request.model_id, now_ms, request.deadline_ms)
            )
        visible = {
            row.snapshot.node_id: row
            for row in ingress.peer_cache.visible(now_ms, self.contract.policies.state)
        }
        eligible = set(self.placement.nodes_for_model(request.model_id))
        for node_id in sorted(eligible - {request.ingress_node}):
            delivered = visible.get(node_id)
            if delivered is None or request.model_id not in delivered.snapshot.deployed_models:
                continue
            network_request, network_response = self._network(
                request.request_id, node_id, False
            )
            candidates.append(
                ingress.quote_snapshot(
                    delivered.snapshot,
                    request.model_id,
                    now_ms,
                    request.deadline_ms,
                    network_request,
                    network_response,
                )
            )
        return tuple(candidates)

    def _route_request(self, request_id: str, now_ms: float) -> None:
        life = self.lives[request_id]
        candidates = self._route_candidates(life, now_ms)
        choice = select_route(
            self.contract.policies.routing,
            candidates,
            min_gain_ms=self.contract.runtime.min_offload_gain_ms,
            slo_penalty=self.contract.runtime.slo_penalty,
        )
        selected = choice.selected
        for candidate in candidates:
            self.routing_rows.append(
                {
                    "request_id": request_id,
                    "ingress_node": life.request.ingress_node,
                    "model_id": life.request.model_id,
                    "candidate_node": candidate.node_id,
                    "selected": candidate is selected and admit(self.contract.policies.admission, choice),
                    "local": candidate.local,
                    "reason": choice.reason,
                    "snapshot_age_ms": candidate.snapshot_age_ms,
                    "network_request_ms": candidate.network_request_ms,
                    "batch_wait_ms": candidate.batch_wait_ms,
                    "queue_wait_ms": candidate.queue_wait_ms,
                    "service_ms": candidate.service_ms,
                    "context_switch_ms": candidate.context_switch_ms,
                    "interference": candidate.interference,
                    "externality": candidate.externality,
                    "network_response_ms": candidate.network_response_ms,
                    "predicted_e2e_ms": candidate.predicted_e2e_ms,
                    "deadline_ms": candidate.deadline_ms,
                    "within_slo": candidate.within_slo,
                }
            )
        if not admit(self.contract.policies.admission, choice):
            life.status = "rejected"
            life.route_reason = choice.reason if selected is None else "admission_slo_guard"
            life.response_ms = now_ms
            return
        assert selected is not None
        life.status = "in_transit" if not selected.local else "routed"
        life.target_node = selected.node_id
        life.route_reason = choice.reason
        life.predicted_e2e_ms = selected.predicted_e2e_ms
        life.route_snapshot_age_ms = selected.snapshot_age_ms
        life.network_request_ms = selected.network_request_ms
        life.network_response_ms = selected.network_response_ms
        self.schedule(
            now_ms + selected.network_request_ms,
            "transfer_arrival",
            request_id,
        )

    def _schedule_flush(self, node: _NodeController, model_id: str, now_ms: float) -> None:
        scheduled = node.next_flush(model_id, now_ms, self.lives)
        if scheduled is None:
            return
        flush, reason = scheduled
        generation = node.queue_generation(model_id)
        self.schedule(
            flush,
            "batch_flush",
            (node.node.node_id, model_id, generation, reason),
        )

    def _enqueue(self, request_id: str, now_ms: float) -> None:
        life = self.lives[request_id]
        assert life.target_node is not None
        node = self.controllers[life.target_node]
        node.advance(now_ms)
        node.enqueue(request_id, life.request.model_id, now_ms, life.network_response_ms)
        life.enqueue_ms = now_ms
        life.status = "queued"
        self._schedule_flush(node, life.request.model_id, now_ms)
        self.schedule(now_ms, "dispatch", node.node.node_id)

    def _reschedule_completions(self, node: _NodeController, now_ms: float) -> None:
        for batch in node.recompute_running():
            completion = now_ms + batch.remaining_work_ms * batch.slowdown
            self.schedule(
                completion,
                "batch_complete",
                (node.node.node_id, batch.batch_id, batch.generation),
            )
        if sum(batch.sm for batch in node._running.values()) > node.node.physical_sm:
            raise EdgeSimulationError("running batches overcommit SMs")

    def _dispatch(self, node_id: str, now_ms: float) -> None:
        node = self.controllers[node_id]
        node.advance(now_ms)
        while True:
            actions = node.dispatch_actions(now_ms, self.lives)
            action = select_dispatch(
                self.contract.policies.resource,
                self.contract.policies.slo,
                actions,
                now_ms,
                hold_limit_ms=self.contract.runtime.hold_limit_ms,
            )
            if action is None:
                break
            if (
                self.contract.policies.resource
                in {"spatiotemporal", "risk_aware", "inss_coarse"}
                and node.should_defer(action, now_ms)
            ):
                break
            reason = node.mark_ready(action.model_id, now_ms, self.lives)
            if reason is None:
                break
            batch = node.start_batch(action, reason, now_ms, self.lives)
            row = {
                "batch_id": batch.batch_id,
                "node_id": node_id,
                "model_id": batch.model_id,
                "request_ids": json.dumps(batch.request_ids, separators=(",", ":")),
                "items": len(batch.request_ids),
                "max_batch": self.contract.model(batch.model_id).batch_size,
                "fill_ratio": len(batch.request_ids) / self.contract.model(batch.model_id).batch_size,
                "dispatch_reason": reason,
                "sm": batch.sm,
                "start_ms": now_ms,
                "isolated_service_ms": batch.isolated_service_ms,
                "context_switch_ms": batch.context_switch_ms,
                "predicted_interference": action.interference,
                "predicted_tail_interference": action.tail_interference,
                "interference_provenance": action.interference_provenance,
                "complete_ms": "",
                "actual_duration_ms": "",
                "mean_slowdown": "",
            }
            self.batch_rows.append(row)
            self.batch_index[batch.batch_id] = row
            self.resource_rows.append(
                {
                    "event": "start",
                    "time_ms": now_ms,
                    "node_id": node_id,
                    "batch_id": batch.batch_id,
                    "model_id": batch.model_id,
                    "sm": batch.sm,
                    "active_sm": node.node.physical_sm - node.free_sm,
                    "free_sm": node.free_sm,
                    "running_batches": len(node._running),
                }
            )
            self._schedule_flush(node, action.model_id, now_ms)
            self._reschedule_completions(node, now_ms)

    def _complete_batch(
        self, node_id: str, batch_id: str, generation: int, now_ms: float
    ) -> None:
        node = self.controllers[node_id]
        node.advance(now_ms)
        batch = node.complete_batch(batch_id, generation, now_ms)
        if batch is None:
            return
        duration = now_ms - batch.start_ms
        row = self.batch_index[batch_id]
        row["complete_ms"] = now_ms
        row["actual_duration_ms"] = duration
        row["mean_slowdown"] = (
            duration / max(EPSILON_MS, batch.isolated_service_ms + batch.context_switch_ms)
        )
        self.resource_rows.append(
            {
                "event": "complete",
                "time_ms": now_ms,
                "node_id": node_id,
                "batch_id": batch_id,
                "model_id": batch.model_id,
                "sm": batch.sm,
                "active_sm": node.node.physical_sm - node.free_sm,
                "free_sm": node.free_sm,
                "running_batches": len(node._running),
            }
        )
        for request_id in batch.request_ids:
            life = self.lives[request_id]
            life.gpu_complete_ms = now_ms
            life.actual_slowdown = float(row["mean_slowdown"])
            life.status = "responding" if life.network_response_ms else "completed"
            self.schedule(
                now_ms + life.network_response_ms,
                "response_complete",
                request_id,
            )
        self._reschedule_completions(node, now_ms)
        self.schedule(now_ms, "dispatch", node_id)

    def _publish(self, node_id: str, now_ms: float) -> None:
        node = self.controllers[node_id]
        node.advance(now_ms)
        quota_changes = node.reprovision()
        for model_id, old_sm, new_sm in quota_changes:
            self.resource_rows.append(
                {
                    "event": "quota_change",
                    "time_ms": now_ms,
                    "node_id": node_id,
                    "batch_id": "",
                    "model_id": model_id,
                    "sm": new_sm,
                    "active_sm": node.node.physical_sm - node.free_sm,
                    "free_sm": node.free_sm,
                    "running_batches": len(node._running),
                    "old_sm": old_sm,
                    "new_sm": new_sm,
                }
            )
        if quota_changes:
            self.schedule(now_ms, "dispatch", node_id)
        snapshot = node.export_snapshot(now_ms)
        self._record_state("export", snapshot, now_ms, None)
        if self.contract.policies.state != "local_only":
            delay = 0.0 if self.contract.policies.state == "oracle_state" else self.contract.state.dissemination_ms
            self.schedule(now_ms + delay, "state_delivery", snapshot)
        next_publish = now_ms + self.contract.state.epoch_ms
        if next_publish <= self.contract.workload.duration_seconds * 1000.0 + EPSILON_MS:
            self.schedule(next_publish, "state_publish", node_id)

    def _delivery(self, snapshot: NodeSnapshot, now_ms: float) -> None:
        receivers = []
        for target_id, target in self.controllers.items():
            if target_id == snapshot.node_id:
                continue
            if target.peer_cache.deliver(snapshot, now_ms):
                receivers.append(target_id)
        if receivers:
            self._record_state("delivery", snapshot, now_ms, ",".join(receivers))

    def run(self) -> EdgeSimulationResult:
        self.bootstrap()
        while self._events:
            event = heapq.heappop(self._events)
            now_ms = event.time_ms
            if event.kind == "request_arrival":
                self._route_request(str(event.payload), now_ms)
            elif event.kind == "transfer_arrival":
                self._enqueue(str(event.payload), now_ms)
            elif event.kind == "batch_flush":
                node_id, model_id, generation, reason = event.payload
                node = self.controllers[node_id]
                if generation == node.queue_generation(model_id):
                    node.advance(now_ms)
                    node.force_ready(model_id, now_ms, reason)
                    self.schedule(now_ms, "dispatch", node_id)
            elif event.kind == "dispatch":
                self._dispatch(str(event.payload), now_ms)
            elif event.kind == "batch_complete":
                self._complete_batch(*event.payload, now_ms)
            elif event.kind == "response_complete":
                life = self.lives[str(event.payload)]
                life.status = "completed"
                life.response_ms = now_ms
                assert life.target_node is not None
                self.controllers[life.target_node].record_outcome(
                    life.request.model_id,
                    now_ms - life.request.arrival_ms <= life.request.deadline_ms,
                )
            elif event.kind == "state_publish":
                self._publish(str(event.payload), now_ms)
            elif event.kind == "state_delivery":
                self._delivery(event.payload, now_ms)
            else:
                raise EdgeSimulationError(f"unhandled event: {event.kind}")
        timeout_ms = self.contract.workload.duration_seconds * 1000.0 + max(
            model.deadline_ms for model in self.contract.models
        )
        for node in self.controllers.values():
            for request_id in node.queued_request_ids():
                life = self.lives[request_id]
                life.status = "timed_out"
                life.response_ms = timeout_ms
        terminal = {"completed", "rejected", "timed_out"}
        if any(life.status not in terminal for life in self.lives.values()):
            unresolved = [
                request_id
                for request_id, life in self.lives.items()
                if life.status not in terminal
            ]
            raise EdgeSimulationError(f"non-terminal requests remain: {unresolved[:5]}")
        return EdgeSimulationResult(
            request_rows=tuple(self._request_rows()),
            routing_rows=tuple(self.routing_rows),
            batch_rows=tuple(self.batch_rows),
            resource_rows=tuple(self.resource_rows),
            state_rows=tuple(self.state_rows),
        )

    def _request_rows(self) -> list[dict[str, object]]:
        rows = []
        for request_id, life in sorted(
            self.lives.items(), key=lambda item: (item[1].request.arrival_ms, item[0])
        ):
            request = life.request
            e2e = (
                None if life.response_ms is None else life.response_ms - request.arrival_ms
            )
            completed = life.status == "completed"
            rows.append(
                {
                    "request_id": request_id,
                    "ingress_node": request.ingress_node,
                    "target_node": "" if life.target_node is None else life.target_node,
                    "model_id": request.model_id,
                    "load_tier": request.load_tier,
                    "arrival_ms": request.arrival_ms,
                    "absolute_deadline_ms": request.absolute_deadline_ms,
                    "deadline_ms": request.deadline_ms,
                    "status": life.status,
                    "route_reason": "" if life.route_reason is None else life.route_reason,
                    "offloaded": bool(
                        life.target_node is not None
                        and life.target_node != request.ingress_node
                    ),
                    "route_snapshot_age_ms": ""
                    if life.route_snapshot_age_ms is None
                    else life.route_snapshot_age_ms,
                    "network_request_ms": life.network_request_ms,
                    "enqueue_ms": "" if life.enqueue_ms is None else life.enqueue_ms,
                    "batch_ready_ms": ""
                    if life.batch_ready_ms is None
                    else life.batch_ready_ms,
                    "batch_wait_ms": ""
                    if life.enqueue_ms is None or life.batch_ready_ms is None
                    else life.batch_ready_ms - life.enqueue_ms,
                    "batch_id": "" if life.batch_id is None else life.batch_id,
                    "batch_start_ms": ""
                    if life.batch_start_ms is None
                    else life.batch_start_ms,
                    "queue_wait_ms": ""
                    if life.batch_ready_ms is None or life.batch_start_ms is None
                    else life.batch_start_ms - life.batch_ready_ms,
                    "sm": "" if life.sm is None else life.sm,
                    "gpu_complete_ms": ""
                    if life.gpu_complete_ms is None
                    else life.gpu_complete_ms,
                    "network_response_ms": life.network_response_ms,
                    "response_ms": "" if life.response_ms is None else life.response_ms,
                    "e2e_ms": "" if e2e is None else e2e,
                    "predicted_e2e_ms": ""
                    if life.predicted_e2e_ms is None
                    else life.predicted_e2e_ms,
                    "actual_slowdown": ""
                    if life.actual_slowdown is None
                    else life.actual_slowdown,
                    "within_slo": completed and e2e is not None and e2e <= request.deadline_ms,
                }
            )
        return rows


def simulate_edge(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    interference: InterferenceCatalog,
    placement: PlacementPlan,
    requests: Sequence[EdgeRequest],
    resource_plan: EdgeResourcePlan | None = None,
) -> EdgeSimulationResult:
    """Run one causally routed workload using local state and delivered peer exports."""

    return _Engine(
        contract,
        capacity,
        interference,
        placement,
        requests,
        resource_plan,
    ).run()


__all__ = (
    "EdgeSimulationError",
    "EdgeSimulationResult",
    "simulate_edge",
)
