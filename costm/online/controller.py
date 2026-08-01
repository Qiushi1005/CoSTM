"""Causal wall-clock batching, routing, and offloading over native workers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import statistics
import time
from typing import Callable, Mapping, Protocol, Sequence
import uuid

from costm.edge.contracts import EdgeContract
from costm.edge.placement import PlacementPlan
from costm.edge.policies import RouteCandidate, select_route
from costm.edge.presets import NATIVE_ONLINE_SUPPORT, EdgeAlgorithmPreset, get_preset
from costm.edge.profiles import CapacityCatalog, EdgeProfileError, InterferenceCatalog
from costm.edge.resources import (
    EdgeResourcePlan,
    build_resource_plan,
)
from costm.edge.workload import EdgeRequest

from .protocol import OnlineProtocolError, nanoseconds
from .worker import NativeOnlineWorker, NativeWorkerSpec, WorkerModelSpec
from .batching import TargetQueuedRequest, target_flush_due_ns


REQUEST_FIELDS = (
    "request_id",
    "ingress_node",
    "target_node",
    "model_id",
    "batch_id",
    "arrival_ms",
    "batch_ready_ms",
    "route_decision_ms",
    "worker_receive_ms",
    "gpu_dispatch_ms",
    "gpu_finish_ms",
    "completion_ms",
    "batch_wait_ms",
    "network_request_ms",
    "target_arrival_ms",
    "worker_queue_ms",
    "native_service_ms",
    "network_response_ms",
    "e2e_ms",
    "deadline_ms",
    "requested_sm",
    "offloaded",
    "within_slo",
    "status",
)

BATCH_FIELDS = (
    "batch_id",
    "ingress_node",
    "ingress_nodes",
    "target_node",
    "model_id",
    "items",
    "max_batch",
    "dispatch_cause",
    "base_requested_sm",
    "requested_sm",
    "resource_rescued",
    "resource_rescue_reason",
    "ready_ms",
    "route_decision_ms",
    "controller_send_ms",
    "worker_receive_ms",
    "gpu_dispatch_ms",
    "gpu_finish_ms",
    "native_service_ms",
    "isolated_reference_ms",
    "restricted_gpu_ms",
    "unrestricted_gpu_ms",
    "execution_path",
    "split_kernel",
    "offloaded",
    "local_requests",
    "remote_requests",
)


# Route evaluation is materially more expensive than moving an already-due
# control event.  Bounding each drain keeps a burst of ingress work from
# starving native completions and the target-side queues they unblock.
MAX_ARRIVALS_PER_TICK = 32
MAX_CONTROL_EVENTS_PER_TICK = 256
MAX_WORKER_EVENTS_PER_TICK = 64


class OnlineControllerError(RuntimeError):
    """Raised when causal/native accounting cannot be completed exactly."""


def raw_nanoseconds() -> int:
    clock = getattr(time, "CLOCK_MONOTONIC_RAW", time.CLOCK_MONOTONIC)
    return time.clock_gettime_ns(clock)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        return 0.0
    selected = sorted(values)
    position = (len(selected) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return selected[lower] * (1.0 - weight) + selected[upper] * weight


def _atomic_json(path: Path, document: object) -> Path:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def _native_mode(preset: EdgeAlgorithmPreset) -> str:
    support = NATIVE_ONLINE_SUPPORT[preset.name]
    if not support.supported:
        raise OnlineControllerError(
            f"preset has no native online mapping: {preset.name}: {support.reason}"
        )
    return support.runtime_mode


class WorkerClient(Protocol):
    spec: NativeWorkerSpec
    ready: dict[str, object] | None

    def start(self, timeout_seconds: float = 120.0) -> Mapping[str, object]: ...
    def submit_batch(
        self,
        *,
        batch_id: str,
        native_request_id: int,
        model_id: str,
        logical_request_ids: Sequence[str],
        requested_sm: int,
        absolute_deadline_ns: int,
        predicted_service_us: float,
        unrestricted_service_us: float,
    ) -> int: ...
    def drain(self) -> int: ...
    def stop(self) -> int: ...
    def poll_event(self) -> dict[str, object] | None: ...
    def wait(self, timeout: float = 30.0) -> int: ...
    def terminate(self) -> None: ...


WorkerFactory = Callable[
    [Path, str, NativeWorkerSpec, Path], WorkerClient
]


@dataclass(frozen=True)
class OnlineRunOptions:
    preset: str = "costm"
    session_id: str = field(default_factory=lambda: f"costm-online-{uuid.uuid4().hex}")
    worker_start_timeout_seconds: float = 240.0
    drain_timeout_seconds: float = 120.0
    poll_interval_seconds: float = 0.0005
    warmup_requests: int = 2
    placement_path: Path | None = None
    workload_path: Path | None = None


@dataclass
class RequestRuntime:
    request: EdgeRequest
    arrival_ns: int
    target_arrival_ns: int = 0
    batch_ready_ns: int = 0
    route_decision_ns: int = 0
    worker_receive_ns: int = 0
    gpu_dispatch_ns: int = 0
    gpu_finish_ns: int = 0
    completion_ns: int = 0
    target_node: str = ""
    batch_id: str = ""
    requested_sm: int = 0
    network_request_ms: float = 0.0
    network_response_ms: float = 0.0
    native_service_ms: float = 0.0
    route_reason: str = ""
    status: str = "pending"


@dataclass
class BatchRuntime:
    batch_id: str
    native_request_id: int
    ingress_node: str
    model_id: str
    request_ids: tuple[str, ...]
    maximum_batch: int
    dispatch_cause: str
    ready_ns: int
    target_node: str = ""
    base_requested_sm: int = 0
    requested_sm: int = 0
    resource_rescued: bool = False
    resource_rescue_reason: str = "not_needed"
    route_decision_ns: int = 0
    controller_send_ns: int = 0
    worker_receive_ns: int = 0
    gpu_dispatch_ns: int = 0
    gpu_finish_ns: int = 0
    native_service_ms: float = 0.0
    restricted_gpu_ms: float = 0.0
    unrestricted_gpu_ms: float = 0.0
    absolute_deadline_ns: int = 0
    predicted_service_ms: float = 0.0
    unrestricted_service_ms: float = 0.0
    execution_path: str = ""
    split_kernel: int = 0
    network_request_ms: float = 0.0
    network_response_ms: float = 0.0
    route_reason: str = ""
    ingress_nodes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActiveBatchSnapshot:
    batch_id: str
    model_id: str
    phase: str
    requested_sm: int
    absolute_deadline_ns: int
    cpu_dispatch_ns: int
    predicted_remaining_us: float


@dataclass(frozen=True)
class WorkerSnapshot:
    generated_ns: int
    queue_depth: int
    queue_work_us: float
    active_batches: tuple[ActiveBatchSnapshot, ...]
    restricted_sm_in_use: int
    unrestricted_lease_batch_id: str | None
    earliest_available_ns: int


@dataclass
class WorkerRuntime:
    client: WorkerClient
    node_id: str
    legal_sms: dict[str, tuple[int, ...]]
    pid: int
    reserved_until_ns: int = 0
    outstanding_batches: int = 0
    completed_batches: int = 0
    exact_snapshot: WorkerSnapshot | None = None
    drained: bool = False


@dataclass(frozen=True)
class OnlineRunResult:
    result_directory: Path
    manifest: Path
    request_csv: Path
    batch_csv: Path
    event_jsonl: Path
    summary: Path


class OnlineController:
    def __init__(
        self,
        contract: EdgeContract,
        capacity: CapacityCatalog,
        interference: InterferenceCatalog,
        placement: PlacementPlan,
        requests: Sequence[EdgeRequest],
        worker_binary: Path,
        result_directory: Path,
        options: OnlineRunOptions,
        *,
        worker_factory: WorkerFactory = NativeOnlineWorker,
    ) -> None:
        self.contract = contract
        self.capacity = capacity
        self.interference = interference
        self.placement = placement
        self.requests = tuple(requests)
        self.worker_binary = worker_binary.expanduser().resolve(strict=True)
        self.result_directory = result_directory.expanduser().resolve(strict=False)
        self.options = options
        self.preset = get_preset(options.preset)
        self.native_mode = _native_mode(self.preset)
        self.resource_plan = build_resource_plan(
            contract,
            capacity,
            interference,
            placement,
            self.requests,
            self.preset.quota_mode,
        )
        self._spatial_quotas = {
            (row.node_id, row.model_id): row.base_sm
            for row in self.resource_plan.quotas
        }
        self.worker_factory = worker_factory
        self.workers: dict[str, WorkerRuntime] = {}
        self.request_runtime: dict[str, RequestRuntime] = {}
        self.batches: dict[str, BatchRuntime] = {}
        self.pending_by_key: dict[tuple[str, str], list[str]] = {}
        self.flush_generation: dict[tuple[str, str], int] = {}
        self.flush_heap: list[tuple[int, int, tuple[str, str], str]] = []
        self.transit_heap: list[tuple[int, int, str]] = []
        self.submit_heap: list[tuple[int, int, str]] = []
        self.response_heap: list[tuple[int, int, str]] = []
        self.snapshot_heap: list[tuple[int, int, str, str, WorkerSnapshot]] = []
        self.peer_views: dict[tuple[str, str], WorkerSnapshot] = {}
        self.events: list[dict[str, object]] = []
        self._state_evidence_signature: dict[str, tuple[object, ...]] = {}
        self._state_evidence_ns: dict[str, int] = {}
        self.start_ns = 0
        self.formal_wall_start_ns = 0
        self.formal_wall_end_ns = 0
        self._heap_sequence = 0
        self._native_request_id = 0
        self._batch_sequence = 0
        self._drain_sent = False
        self._drain_started_ns = 0

    def _next_heap_sequence(self) -> int:
        self._heap_sequence += 1
        return self._heap_sequence

    def _prepare_directory(self) -> None:
        if self.result_directory.exists():
            if not self.result_directory.is_dir() or any(self.result_directory.iterdir()):
                raise OnlineControllerError(
                    f"online result directory is not empty: {self.result_directory}"
                )
        else:
            self.result_directory.mkdir(parents=True)
        (self.result_directory / "worker_logs").mkdir()
        (self.result_directory / "worker_audits").mkdir()

    def _worker_specs(self) -> tuple[NativeWorkerSpec, ...]:
        maximum_batches = max(1, len(self.requests))
        rows: list[NativeWorkerSpec] = []
        for node in self.contract.nodes:
            models = tuple(
                WorkerModelSpec(
                    model_id=model_id,
                    artifact=self.contract.model(model_id).artifact,
                    profile=self.contract.model(model_id).profile,
                    restricted_sms=(
                        ()
                        if self.native_mode == "exclusive"
                        else tuple(
                            sm
                            for sm in self.contract.model(model_id).sm_choices
                            if sm < node.physical_sm
                        )
                    ),
                )
                for model_id in self.placement.models_for_node(node.node_id)
            )
            rows.append(
                NativeWorkerSpec(
                    worker_id=node.node_id,
                    device=node.cuda_device,
                    mode=self.native_mode,
                    models=models,
                    max_batches=maximum_batches,
                    warmup_requests=self.options.warmup_requests,
                    state_epoch_ms=self.contract.state.epoch_ms,
                    audit_directory=self.result_directory
                    / "worker_audits"
                    / node.node_id,
                )
            )
        return tuple(rows)

    def _start_workers(self) -> None:
        started: list[WorkerClient] = []
        try:
            clients = []
            for spec in self._worker_specs():
                client = self.worker_factory(
                    self.worker_binary,
                    self.options.session_id,
                    spec,
                    self.result_directory / "worker_logs" / spec.worker_id,
                )
                clients.append((spec, client))
                started.append(client)

            def launch(
                spec: NativeWorkerSpec, client: WorkerClient
            ) -> tuple[NativeWorkerSpec, WorkerClient, Mapping[str, object]]:
                ready = client.start(self.options.worker_start_timeout_seconds)
                return spec, client, ready

            launched = []
            with ThreadPoolExecutor(max_workers=len(self.contract.nodes)) as pool:
                futures = {
                    pool.submit(launch, spec, client): spec
                    for spec, client in clients
                }
                for future in as_completed(futures):
                    launched.append(future.result())
            for spec, client, ready in sorted(launched, key=lambda row: row[0].worker_id):
                raw_models = ready.get("models")
                if not isinstance(raw_models, list):
                    raise OnlineControllerError("worker ready event lacks model contexts")
                legal: dict[str, tuple[int, ...]] = {}
                for raw in raw_models:
                    if not isinstance(raw, dict) or not isinstance(raw.get("model_id"), str):
                        raise OnlineControllerError("worker ready model row is invalid")
                    values = raw.get("actual_sm")
                    if not isinstance(values, list) or any(
                        isinstance(value, bool) or not isinstance(value, int) or value <= 0
                        for value in values
                    ):
                        raise OnlineControllerError("worker ready SM list is invalid")
                    legal[str(raw["model_id"])] = tuple(values)
                expected = {row.model_id for row in spec.models}
                if set(legal) != expected:
                    raise OnlineControllerError("worker ready resident models differ")
                pid = ready.get("pid")
                if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
                    raise OnlineControllerError("worker ready PID is invalid")
                generated = raw_nanoseconds()
                snapshot = WorkerSnapshot(
                    generated_ns=generated,
                    queue_depth=0,
                    queue_work_us=0.0,
                    active_batches=(),
                    restricted_sm_in_use=0,
                    unrestricted_lease_batch_id=None,
                    earliest_available_ns=generated,
                )
                self.workers[spec.worker_id] = WorkerRuntime(
                    client=client,
                    node_id=spec.worker_id,
                    legal_sms=legal,
                    pid=pid,
                    exact_snapshot=snapshot,
                )
            if len({row.pid for row in self.workers.values()}) != len(self.workers):
                raise OnlineControllerError("native workers do not have distinct PIDs")
            if {row.client.spec.device for row in self.workers.values()} != set(range(8)):
                raise OnlineControllerError("native workers do not cover CUDA devices 0..7")
            if self.native_mode == "spatial-quota":
                self._spatial_quotas = {
                    key: self._legal_spatial_quota(*key, planned_sm)
                    for key, planned_sm in self._spatial_quotas.items()
                }
        except Exception:
            for client in started:
                client.terminate()
            raise

    def _initial_snapshots(self) -> None:
        now = raw_nanoseconds()
        delay_ns = int(self.contract.state.dissemination_ms * 1_000_000)
        for ingress in self.workers:
            for target, worker in self.workers.items():
                assert worker.exact_snapshot is not None
                if ingress == target:
                    self.peer_views[(ingress, target)] = worker.exact_snapshot
                else:
                    heapq.heappush(
                        self.snapshot_heap,
                        (
                            now + delay_ns,
                            self._next_heap_sequence(),
                            ingress,
                            target,
                            worker.exact_snapshot,
                        ),
                    )

    def _arrival_wall_ns(self, request: EdgeRequest) -> int:
        return self.start_ns + int(request.arrival_ms * 1_000_000)

    def _relative_ms(self, timestamp_ns: int) -> float:
        return (timestamp_ns - self.start_ns) / 1_000_000.0 if timestamp_ns else 0.0

    def _batch_wait_budget_ms(self, model_id: str) -> float:
        maximum = self.contract.runtime.max_batch_wait_ms
        if self.preset.name == "inss_adapted":
            return min(maximum, self.contract.state.epoch_ms / 2.0)
        if self.preset.name != "costm":
            return maximum
        deadline_budget = self.contract.model(model_id).deadline_ms * 0.08
        return min(maximum, max(0.5, deadline_budget))

    def _schedule_flush(self, key: tuple[str, str], now_ns: int) -> None:
        pending = self.pending_by_key.get(key, [])
        if not pending:
            return
        runtimes = [self.request_runtime[request_id] for request_id in pending]
        model = self.contract.model(key[1])
        predicted_service_ms = self.capacity.model(key[1]).context(
            max(model.sm_choices)
        ).p95_ms
        due_ns = target_flush_due_ns(
            tuple(
                TargetQueuedRequest(
                    target_arrival_ns=row.target_arrival_ns,
                    absolute_deadline_ns=(
                        row.arrival_ns
                        + int(row.request.deadline_ms * 1_000_000)
                    ),
                    response_network_ms=row.network_response_ms,
                )
                for row in runtimes
            ),
            now_ns=now_ns,
            maximum_wait_ms=self._batch_wait_budget_ms(key[1]),
            predicted_service_ms=predicted_service_ms,
        )
        generation = self.flush_generation.get(key, 0) + 1
        self.flush_generation[key] = generation
        heapq.heappush(
            self.flush_heap,
            (due_ns, generation, key, "deadline_or_timeout"),
        )

    def _accept_arrival(self, request: EdgeRequest, now_ns: int) -> None:
        arrival_ns = self._arrival_wall_ns(request)
        if now_ns < arrival_ns:
            raise OnlineControllerError("request became visible before its arrival")
        runtime = RequestRuntime(request=request, arrival_ns=arrival_ns)
        self.request_runtime[request.request_id] = runtime
        self._route_request(runtime, now_ns)

    def _enqueue_target(self, request_id: str, now_ns: int) -> None:
        runtime = self.request_runtime[request_id]
        if not runtime.target_node:
            raise OnlineControllerError("routed request lacks a target node")
        runtime.target_arrival_ns = now_ns
        runtime.status = "target_queued"
        key = (runtime.target_node, runtime.request.model_id)
        pending = self.pending_by_key.setdefault(key, [])
        pending.append(request_id)
        if len(pending) >= self.contract.model(runtime.request.model_id).batch_size:
            self._form_batch(key, "full", now_ns)
        else:
            self._schedule_flush(key, now_ns)

    def _form_batch(self, key: tuple[str, str], cause: str, now_ns: int) -> None:
        pending = self.pending_by_key.get(key, [])
        if not pending:
            return
        maximum = self.contract.model(key[1]).batch_size
        selected = tuple(pending[:maximum])
        del pending[: len(selected)]
        self._batch_sequence += 1
        self._native_request_id += 1
        batch_id = f"online-batch-{self._batch_sequence:09d}"
        batch = BatchRuntime(
            batch_id=batch_id,
            native_request_id=self._native_request_id,
            ingress_node=(
                self.request_runtime[selected[0]].request.ingress_node
                if len(
                    {
                        self.request_runtime[request_id].request.ingress_node
                        for request_id in selected
                    }
                )
                == 1
                else "mixed"
            ),
            model_id=key[1],
            request_ids=selected,
            maximum_batch=maximum,
            dispatch_cause=cause,
            ready_ns=now_ns,
            target_node=key[0],
            ingress_nodes=tuple(
                sorted(
                    {
                        self.request_runtime[request_id].request.ingress_node
                        for request_id in selected
                    }
                )
            ),
        )
        self.batches[batch_id] = batch
        for request_id in selected:
            runtime = self.request_runtime[request_id]
            runtime.batch_id = batch_id
            runtime.batch_ready_ns = now_ns
        self._configure_target_batch(batch, now_ns)
        if pending:
            self._schedule_flush(key, now_ns)

    def _legal_sms(self, node_id: str, model_id: str) -> tuple[int, ...]:
        values = self.workers[node_id].legal_sms[model_id]
        if self.native_mode == "exclusive":
            return (max(self.contract.model(model_id).sm_choices),)
        if not values:
            raise OnlineControllerError(f"worker {node_id}/{model_id} has no SM tier")
        for value in values:
            self.capacity.model(model_id).context(value)
        return values

    def _legal_spatial_quota(
        self, node_id: str, model_id: str, planned_sm: int
    ) -> int:
        legal = self._legal_sms(node_id, model_id)
        eligible = tuple(sm for sm in legal if sm <= planned_sm)
        return max(eligible) if eligible else min(legal)

    def _base_spatial_quota(self, node_id: str, model_id: str) -> int:
        return self._legal_spatial_quota(
            node_id,
            model_id,
            self.resource_plan.quota(node_id, model_id),
        )

    def _jsas_service_ms(self, node_id: str, model_id: str, sm: int) -> float:
        del node_id
        return self.capacity.model(model_id).context(sm).p95_ms

    def _selected_sm(
        self,
        node_id: str,
        model_id: str,
        queue_wait_ms: float,
        network_ms: float,
        remaining_ms: float,
    ) -> int:
        if self.native_mode == "exclusive":
            return max(self.contract.model(model_id).sm_choices)
        legal = self._legal_sms(node_id, model_id)
        if self.native_mode == "restricted-only":
            planned = self.resource_plan.quota(node_id, model_id)
            eligible = tuple(sm for sm in legal if sm <= planned)
            return max(eligible) if eligible else min(legal)
        if self.native_mode == "spatial-quota":
            quota_key = (node_id, model_id)
            base = self._legal_spatial_quota(
                node_id, model_id, self._spatial_quotas[quota_key]
            )
            for selected in legal:
                if selected < base:
                    continue
                service = self._jsas_service_ms(node_id, model_id, selected)
                if queue_wait_ms + network_ms + service <= remaining_ms:
                    return selected
            return max(legal)
        for sm in legal:
            service = self.capacity.model(model_id).context(sm).p95_ms
            if queue_wait_ms + network_ms + service <= remaining_ms:
                return sm
        return max(legal)

    def _queue_estimate(
        self,
        ingress: str,
        target: str,
        model_id: str,
        requested_sm: int,
        service_ms: float,
        now_ns: int,
    ) -> tuple[float, float, tuple[ActiveBatchSnapshot, ...]]:
        worker = self.workers[target]
        authoritative_quote = self.preset.name == "costm"
        if ingress == target or authoritative_quote:
            snapshot = worker.exact_snapshot
            age_ms = (
                0.0
                if ingress == target
                else math.inf
                if snapshot is None
                else max(0.0, (now_ns - snapshot.generated_ns) / 1_000_000.0)
            )
        else:
            snapshot = self.peer_views.get((ingress, target))
            age_ms = (
                math.inf
                if snapshot is None
                else max(0.0, (now_ns - snapshot.generated_ns) / 1_000_000.0)
            )
        if snapshot is None:
            return math.inf, math.inf, ()
        if self.native_mode not in {"adaptive", "coarse-timeshare", "spatial-quota"}:
            active_work_ms = sum(
                row.predicted_remaining_us for row in snapshot.active_batches
            ) / 1000.0
            return (
                snapshot.queue_depth * service_ms + active_work_ms,
                age_ms,
                snapshot.active_batches,
            )

        insertion_ms = max(
            0.0, (snapshot.earliest_available_ns - now_ns) / 1_000_000.0
        )
        same_model_ms = max(
            (
                row.predicted_remaining_us / 1000.0
                for row in snapshot.active_batches
                if row.model_id == model_id
            ),
            default=0.0,
        )
        capacity_ms = 0.0
        physical_sm = self.contract.node(target).physical_sm
        if snapshot.restricted_sm_in_use + requested_sm > physical_sm:
            capacity_ms = min(
                (
                    row.predicted_remaining_us / 1000.0
                    for row in snapshot.active_batches
                    if row.phase in {"restricted_prefix", "spatial_quota_full"}
                ),
                default=0.0,
            )
        unseen = 0
        if ingress == target or authoritative_quote:
            visible = snapshot.queue_depth + len(snapshot.active_batches)
            unseen = max(0, worker.outstanding_batches - visible)
        unseen_ms = unseen * min(service_ms, self.capacity.model(model_id).context(
            max(self.contract.model(model_id).sm_choices)
        ).p95_ms)
        possible_concurrency = max(
            1,
            min(
                len(self.workers[target].legal_sms),
                physical_sm // max(1, requested_sm),
            ),
        )
        queued_share_ms = snapshot.queue_work_us / 1000.0 / possible_concurrency
        return (
            max(insertion_ms, same_model_ms, capacity_ms)
            + queued_share_ms
            + unseen_ms,
            age_ms,
            snapshot.active_batches,
        )

    def _interference_effects(
        self,
        *,
        node_id: str,
        model_id: str,
        sm: int,
        active_batches: Sequence[ActiveBatchSnapshot],
        queue_wait_ms: float,
        now_ns: int,
    ) -> tuple[float, float, int, bool]:
        """Predict directional overlap and reject newly induced incumbent misses."""

        if self.preset.interference == "none":
            return 1.0, 0.0, 0, True
        interference = 1.0
        externality = 0.0
        incumbent_slo_losses = 0
        physical_sm = self.contract.node(node_id).physical_sm
        for active in active_batches:
            active_remaining_ms = active.predicted_remaining_us / 1000.0
            if (
                active.model_id == model_id
                or active.phase not in {"restricted_prefix", "waiting_unrestricted"}
                or active.requested_sm <= 0
                or sm + active.requested_sm > physical_sm
                or queue_wait_ms >= active_remaining_ms - 1e-9
            ):
                continue
            try:
                estimate = self.interference.estimate(
                    model_id,
                    active.model_id,
                    sm,
                    active.requested_sm,
                    self.preset.interference,
                )
                imposed = self.interference.estimate(
                    active.model_id,
                    model_id,
                    active.requested_sm,
                    sm,
                    self.preset.interference,
                )
            except EdgeProfileError:
                return interference, externality, incumbent_slo_losses, False
            if estimate.tail_slowdown > 1.35 + 1e-9:
                return interference, externality, incumbent_slo_losses, False
            interference = max(interference, estimate.tail_slowdown)
            added_ms = active_remaining_ms * max(0.0, imposed.tail_slowdown - 1.0)
            incumbent = self.batches.get(active.batch_id)
            incumbent_items = 1 if incumbent is None else len(incumbent.request_ids)
            incumbent_deadline_ms = self.contract.model(active.model_id).deadline_ms
            externality += added_ms * incumbent_items / incumbent_deadline_ms
            response_ms = 0.0 if incumbent is None else incumbent.network_response_ms
            incumbent_remaining_ms = max(
                0.0, (active.absolute_deadline_ns - now_ns) / 1_000_000.0
            )
            currently_feasible = active_remaining_ms + response_ms <= incumbent_remaining_ms
            if currently_feasible and (
                active_remaining_ms + added_ms + response_ms > incumbent_remaining_ms
            ):
                incumbent_slo_losses += incumbent_items
        compatible = not (
            self.preset.name == "costm" and incumbent_slo_losses > 0
        )
        return interference, externality, incumbent_slo_losses, compatible

    def _target_batch_wait_estimate(
        self,
        node_id: str,
        model_id: str,
        target_arrival_ns: int,
        absolute_deadline_ns: int,
        response_network_ms: float,
    ) -> float:
        pending = self.pending_by_key.get((node_id, model_id), [])
        if len(pending) + 1 >= self.contract.model(model_id).batch_size:
            return 0.0
        model = self.contract.model(model_id)
        service_ms = self.capacity.model(model_id).context(
            max(model.sm_choices)
        ).p95_ms
        queued = tuple(
            TargetQueuedRequest(
                target_arrival_ns=self.request_runtime[request_id].target_arrival_ns,
                absolute_deadline_ns=(
                    self.request_runtime[request_id].arrival_ns
                    + int(
                        self.request_runtime[request_id].request.deadline_ms
                        * 1_000_000
                    )
                ),
                response_network_ms=self.request_runtime[request_id].network_response_ms,
            )
            for request_id in pending
        )
        due = target_flush_due_ns(
            (*queued, TargetQueuedRequest(
                target_arrival_ns=target_arrival_ns,
                absolute_deadline_ns=absolute_deadline_ns,
                response_network_ms=response_network_ms,
            )),
            now_ns=target_arrival_ns,
            maximum_wait_ms=self._batch_wait_budget_ms(model_id),
            predicted_service_ms=service_ms,
        )
        return max(0.0, (due - target_arrival_ns) / 1_000_000.0)

    def _route_request(self, runtime: RequestRuntime, now_ns: int) -> None:
        request = runtime.request
        absolute_deadline_ns = runtime.arrival_ns + int(
            request.deadline_ms * 1_000_000
        )
        remaining_ms = max(
            0.001, (absolute_deadline_ns - now_ns) / 1_000_000.0
        )
        accrued_ms = max(0.0, (now_ns - runtime.arrival_ns) / 1_000_000.0)
        candidates: list[RouteCandidate] = []
        selected_sms: dict[str, int] = {}
        total_network = self.contract.offload_total_ms
        request_fraction = self.contract.network.request_fraction
        for node_id in self.placement.nodes_for_model(request.model_id):
            local = node_id == request.ingress_node
            request_ms = 0.0 if local else total_network * request_fraction
            response_ms = 0.0 if local else total_network - request_ms
            target_arrival_ns = now_ns + int(request_ms * 1_000_000)
            target_batch_wait_ms = self._target_batch_wait_estimate(
                node_id,
                request.model_id,
                target_arrival_ns,
                absolute_deadline_ns,
                response_ms,
            )
            provisional_sm = (
                self._legal_spatial_quota(
                    node_id,
                    request.model_id,
                    self._spatial_quotas[(node_id, request.model_id)],
                )
                if self.native_mode == "spatial-quota"
                else max(self._legal_sms(node_id, request.model_id))
            )
            provisional_service = (
                self._jsas_service_ms(node_id, request.model_id, provisional_sm)
                if self.native_mode == "spatial-quota"
                else self.capacity.model(request.model_id).context(
                    provisional_sm
                ).p95_ms
            )
            queue_wait, age_ms, active_batches = self._queue_estimate(
                request.ingress_node,
                node_id,
                request.model_id,
                provisional_sm,
                provisional_service,
                now_ns,
            )
            if not math.isfinite(queue_wait):
                continue
            base_sm = self._selected_sm(
                node_id,
                request.model_id,
                queue_wait + target_batch_wait_ms,
                request_ms + response_ms,
                remaining_ms,
            )
            sm_options = [base_sm]
            if self.native_mode == "adaptive":
                sm_options.extend(
                    sm
                    for sm in self._legal_sms(node_id, request.model_id)
                    if sm > base_sm
                )
            evaluated: list[tuple[int, RouteCandidate]] = []
            for sm in sm_options:
                isolated_service = self.capacity.model(request.model_id).context(sm).p95_ms
                service = (
                    self._jsas_service_ms(node_id, request.model_id, sm)
                    if self.native_mode == "spatial-quota"
                    else isolated_service
                )
                queue_wait, age_ms, active_batches = self._queue_estimate(
                    request.ingress_node,
                    node_id,
                    request.model_id,
                    sm,
                    service,
                    now_ns,
                )
                interference, externality, incumbent_losses, compatible = (
                    self._interference_effects(
                        node_id=node_id,
                        model_id=request.model_id,
                        sm=sm,
                        active_batches=active_batches,
                        queue_wait_ms=queue_wait,
                        now_ns=now_ns,
                    )
                )
                if not compatible:
                    continue
                unrestricted_service = self.capacity.model(request.model_id).context(
                    max(self.contract.model(request.model_id).sm_choices)
                ).p95_ms
                idle_adaptive = (
                    self.native_mode in {"adaptive", "coarse-timeshare"}
                    and not active_batches
                    and queue_wait <= 0.05
                )
                context_ms = (
                    self.contract.runtime.context_switch_ms
                    if self.native_mode in {"adaptive", "coarse-timeshare"} and not idle_adaptive
                    else 0.0
                )
                predicted_service = (
                    unrestricted_service
                    if idle_adaptive
                    else service
                    if self.native_mode == "spatial-quota"
                    else service * interference
                )
                predicted = accrued_ms + (
                    request_ms
                    + target_batch_wait_ms
                    + queue_wait
                    + predicted_service
                    + context_ms
                    + response_ms
                )
                evaluated.append(
                    (
                        sm,
                        RouteCandidate(
                            node_id=node_id,
                            local=local,
                            snapshot_age_ms=age_ms,
                            network_request_ms=request_ms,
                            batch_wait_ms=target_batch_wait_ms,
                            queue_wait_ms=queue_wait,
                            service_ms=predicted_service,
                            context_switch_ms=context_ms,
                            interference=interference,
                            externality=externality,
                            network_response_ms=response_ms,
                            predicted_e2e_ms=predicted,
                            deadline_ms=request.deadline_ms,
                            incumbent_slo_losses=incumbent_losses,
                        ),
                    )
                )
            if not evaluated:
                continue
            feasible = [
                row
                for row in evaluated
                if row[1].within_slo and row[1].incumbent_slo_losses == 0
            ]
            selected_sm, selected_candidate = (
                min(feasible, key=lambda row: row[0])
                if feasible
                else min(
                    evaluated,
                    key=lambda row: (
                        row[1].marginal_cost(self.contract.runtime.slo_penalty),
                        row[0],
                    ),
                )
            )
            selected_sms[node_id] = selected_sm
            candidates.append(selected_candidate)
        choice = select_route(
            self.preset.routing,
            candidates,
            min_gain_ms=self.contract.runtime.min_offload_gain_ms,
            slo_penalty=self.contract.runtime.slo_penalty,
        )
        runtime.route_decision_ns = now_ns
        if choice.selected is None:
            runtime.completion_ns = now_ns
            runtime.status = "rejected_no_replica"
            return
        selected = choice.selected
        runtime.target_node = selected.node_id
        runtime.requested_sm = (
            0 if self.native_mode == "exclusive" else selected_sms[selected.node_id]
        )
        runtime.network_request_ms = selected.network_request_ms
        runtime.network_response_ms = selected.network_response_ms
        runtime.route_reason = choice.reason
        runtime.status = "in_transit" if runtime.network_request_ms else "routed_local"
        self.events.append(
            {
                "type": "route_decision",
                "request_id": request.request_id,
                "timestamp_ns": str(now_ns),
                "ingress_node": request.ingress_node,
                "target_node": runtime.target_node,
                "reason": choice.reason,
                "base_requested_sm": runtime.requested_sm,
                "requested_sm": runtime.requested_sm,
                "predicted_requested_sm": runtime.requested_sm,
                "resource_rescued": False,
                "resource_rescue_reason": "deferred_to_target_batch",
                "candidates": [asdict(row) for row in choice.candidates],
            }
        )
        due_ns = now_ns + int(runtime.network_request_ms * 1_000_000)
        heapq.heappush(
            self.transit_heap,
            (due_ns, self._next_heap_sequence(), request.request_id),
        )

    def _configure_target_batch(self, batch: BatchRuntime, now_ns: int) -> None:
        runtimes = [self.request_runtime[item] for item in batch.request_ids]
        earliest_deadline_ns = min(
            row.arrival_ns + int(row.request.deadline_ms * 1_000_000)
            for row in runtimes
        )
        batch.absolute_deadline_ns = earliest_deadline_ns
        batch.route_decision_ns = max(row.route_decision_ns for row in runtimes)
        batch.network_request_ms = max(row.network_request_ms for row in runtimes)
        batch.network_response_ms = max(row.network_response_ms for row in runtimes)
        remaining_ms = max(0.001, (earliest_deadline_ns - now_ns) / 1_000_000.0)
        target = batch.target_node
        model_id = batch.model_id
        provisional_sm = (
            self._legal_spatial_quota(
                target, model_id, self._spatial_quotas[(target, model_id)]
            )
            if self.native_mode == "spatial-quota"
            else max(self._legal_sms(target, model_id))
        )
        provisional_service = (
            self._jsas_service_ms(target, model_id, provisional_sm)
            if self.native_mode == "spatial-quota"
            else self.capacity.model(model_id).context(provisional_sm).p95_ms
        )
        queue_wait, _, _ = self._queue_estimate(
            target, target, model_id, provisional_sm, provisional_service, now_ns
        )
        base_sm = self._selected_sm(
            target,
            model_id,
            queue_wait,
            batch.network_response_ms,
            remaining_ms,
        )
        options = [base_sm]
        if self.native_mode == "adaptive":
            options.extend(sm for sm in self._legal_sms(target, model_id) if sm > base_sm)
        evaluated: list[tuple[int, float, RouteCandidate]] = []
        for sm in options:
            service = (
                self._jsas_service_ms(target, model_id, sm)
                if self.native_mode == "spatial-quota"
                else self.capacity.model(model_id).context(sm).p95_ms
            )
            queue_wait, age_ms, active = self._queue_estimate(
                target, target, model_id, sm, service, now_ns
            )
            interference, externality, incumbent_losses, _compatible = (
                self._interference_effects(
                    node_id=target,
                    model_id=model_id,
                    sm=sm,
                    active_batches=active,
                    queue_wait_ms=queue_wait,
                    now_ns=now_ns,
                )
            )
            unrestricted = self.capacity.model(model_id).context(
                max(self.contract.model(model_id).sm_choices)
            ).p95_ms
            idle_adaptive = (
                self.native_mode in {"adaptive", "coarse-timeshare"}
                and not active
                and queue_wait <= 0.05
            )
            context_ms = (
                self.contract.runtime.context_switch_ms
                if self.native_mode in {"adaptive", "coarse-timeshare"} and not idle_adaptive
                else 0.0
            )
            predicted_service = (
                unrestricted
                if idle_adaptive
                else service
                if self.native_mode == "spatial-quota"
                else service * interference
            )
            accrued = max(
                (now_ns - row.arrival_ns) / 1_000_000.0
                + row.network_response_ms
                for row in runtimes
            )
            candidate = RouteCandidate(
                node_id=target,
                local=True,
                snapshot_age_ms=age_ms,
                network_request_ms=0.0,
                batch_wait_ms=accrued,
                queue_wait_ms=queue_wait,
                service_ms=predicted_service,
                context_switch_ms=context_ms,
                interference=interference,
                externality=externality,
                network_response_ms=batch.network_response_ms,
                predicted_e2e_ms=accrued + queue_wait + predicted_service + context_ms,
                deadline_ms=self.contract.model(model_id).deadline_ms,
                incumbent_slo_losses=incumbent_losses,
            )
            # Routing rejects an incompatible destination before transit.  At
            # this point requests have already arrived and formed a target
            # batch, so a transient incumbent conflict means "queue/best
            # effort", not "abort the complete experiment cell".  The native
            # worker's EDF/admission logic decides when it may actually run.
            evaluated.append((sm, service, candidate))
        if not evaluated:
            raise OnlineControllerError(f"target batch has no legal local action: {batch.batch_id}")
        base_rows = [row for row in evaluated if row[0] == base_sm]
        base_row = base_rows[0] if base_rows else None
        rescue_rows = [
            row for row in evaluated if row[2].within_slo and row[2].incumbent_slo_losses == 0
        ]
        if base_row is not None and base_row[2].within_slo:
            selected = base_row
            reason = "not_needed"
        elif rescue_rows:
            selected = min(rescue_rows, key=lambda row: row[0])
            reason = "deadline_rescue"
        else:
            selected = min(
                evaluated,
                key=lambda row: (
                    row[2].marginal_cost(self.contract.runtime.slo_penalty),
                    row[0],
                ),
            )
            reason = "best_effort"
        selected_sm, selected_service, selected_candidate = selected
        batch.base_requested_sm = 0 if self.native_mode == "exclusive" else base_sm
        batch.requested_sm = 0 if self.native_mode == "exclusive" else selected_sm
        batch.resource_rescued = batch.requested_sm > batch.base_requested_sm
        batch.resource_rescue_reason = reason
        batch.predicted_service_ms = selected_service
        batch.unrestricted_service_ms = self.capacity.model(model_id).context(
            max(self.contract.model(model_id).sm_choices)
        ).p95_ms
        batch.route_reason = "target_local_batch"
        for runtime in runtimes:
            runtime.requested_sm = batch.requested_sm
            runtime.batch_ready_ns = now_ns
            runtime.status = "batched"
        self.events.append(
            {
                "type": "local_batch_action",
                "batch_id": batch.batch_id,
                "timestamp_ns": str(now_ns),
                "target_node": target,
                "base_requested_sm": batch.base_requested_sm,
                "requested_sm": batch.requested_sm,
                "resource_rescued": batch.resource_rescued,
                "resource_rescue_reason": reason,
                "prediction": asdict(selected_candidate),
            }
        )
        heapq.heappush(
            self.submit_heap,
            (now_ns, self._next_heap_sequence(), batch.batch_id),
        )
        worker = self.workers[batch.target_node]
        service_ms = self.capacity.model(batch.model_id).context(
            max(self.contract.model(batch.model_id).sm_choices)
            if self.native_mode == "exclusive"
            else batch.requested_sm
        ).p95_ms
        if self.native_mode not in {"adaptive", "coarse-timeshare", "spatial-quota"}:
            worker.reserved_until_ns = max(worker.reserved_until_ns, now_ns) + int(
                service_ms * 1_000_000
            )
        worker.outstanding_batches += 1

    def _submit_batch(self, batch: BatchRuntime, now_ns: int) -> None:
        batch.controller_send_ns = now_ns
        command_sequence = self.workers[batch.target_node].client.submit_batch(
            batch_id=batch.batch_id,
            native_request_id=batch.native_request_id,
            model_id=batch.model_id,
            logical_request_ids=batch.request_ids,
            requested_sm=batch.requested_sm,
            absolute_deadline_ns=batch.absolute_deadline_ns,
            predicted_service_us=batch.predicted_service_ms * 1000.0,
            unrestricted_service_us=batch.unrestricted_service_ms * 1000.0,
        )
        self.events.append(
            {
                "type": "controller_submit",
                "batch_id": batch.batch_id,
                "worker_id": batch.target_node,
                "command_sequence": command_sequence,
                "timestamp_ns": str(now_ns),
            }
        )

    def _schedule_snapshot(self, worker_id: str, snapshot: WorkerSnapshot) -> None:
        self.workers[worker_id].exact_snapshot = snapshot
        delay_ns = int(self.contract.state.dissemination_ms * 1_000_000)
        for ingress in self.workers:
            if ingress == worker_id:
                self.peer_views[(ingress, worker_id)] = snapshot
            else:
                heapq.heappush(
                    self.snapshot_heap,
                    (
                        raw_nanoseconds() + delay_ns,
                        self._next_heap_sequence(),
                        ingress,
                        worker_id,
                        snapshot,
                    ),
                )

    def _handle_worker_event(self, worker_id: str, event: dict[str, object]) -> None:
        event_type = event.get("type")
        if event_type != "state":
            self.events.append(dict(event))
        if event_type in {"error", "reader_failure"}:
            raise OnlineControllerError(
                f"worker {worker_id} failed: {event.get('message', event)}"
            )
        if event_type == "state":
            queue_depth = event.get("queue_depth")
            if isinstance(queue_depth, bool) or not isinstance(queue_depth, int) or queue_depth < 0:
                raise OnlineControllerError("worker state queue depth is invalid")
            queue_work = event.get("queue_work_us")
            if (
                isinstance(queue_work, bool)
                or not isinstance(queue_work, (int, float))
                or not math.isfinite(float(queue_work))
                or float(queue_work) < 0.0
            ):
                raise OnlineControllerError("worker state queue work is invalid")
            raw_active = event.get("active_batches")
            if not isinstance(raw_active, list):
                raise OnlineControllerError("worker active batch state is invalid")
            active: list[ActiveBatchSnapshot] = []
            for raw in raw_active:
                if not isinstance(raw, dict):
                    raise OnlineControllerError("worker active batch row is invalid")
                batch_id = raw.get("batch_id")
                model_id = raw.get("model_id")
                phase = raw.get("phase")
                requested_sm = raw.get("requested_sm")
                remaining = raw.get("predicted_remaining_us")
                if (
                    not isinstance(batch_id, str)
                    or not isinstance(model_id, str)
                    or not isinstance(phase, str)
                    or isinstance(requested_sm, bool)
                    or not isinstance(requested_sm, int)
                    or requested_sm < 0
                    or isinstance(remaining, bool)
                    or not isinstance(remaining, (int, float))
                    or not math.isfinite(float(remaining))
                    or float(remaining) < 0.0
                ):
                    raise OnlineControllerError("worker active batch fields are invalid")
                active.append(
                    ActiveBatchSnapshot(
                        batch_id=batch_id,
                        model_id=model_id,
                        phase=phase,
                        requested_sm=requested_sm,
                        absolute_deadline_ns=nanoseconds(
                            raw.get("absolute_deadline_ns"), "absolute_deadline_ns"
                        ),
                        cpu_dispatch_ns=nanoseconds(
                            raw.get("cpu_dispatch_ns"), "cpu_dispatch_ns"
                        ),
                        predicted_remaining_us=float(remaining),
                    )
                )
            restricted_sm = event.get("restricted_sm_in_use")
            if (
                isinstance(restricted_sm, bool)
                or not isinstance(restricted_sm, int)
                or restricted_sm < 0
            ):
                raise OnlineControllerError("worker restricted SM state is invalid")
            lease = event.get("unrestricted_lease_batch_id")
            if lease is not None and not isinstance(lease, str):
                raise OnlineControllerError("worker unrestricted lease is invalid")
            generated_ns = nanoseconds(event.get("generated_ns"), "generated_ns")
            snapshot = WorkerSnapshot(
                generated_ns=generated_ns,
                queue_depth=queue_depth,
                queue_work_us=float(queue_work),
                active_batches=tuple(active),
                restricted_sm_in_use=restricted_sm,
                unrestricted_lease_batch_id=lease,
                earliest_available_ns=nanoseconds(
                    event.get("earliest_available_ns"), "earliest_available_ns"
                ),
            )
            self._schedule_snapshot(worker_id, snapshot)
            signature: tuple[object, ...] = (
                len(active),
                tuple(sorted((row.model_id, row.phase) for row in active)),
                restricted_sm,
                lease is not None,
                bool(event.get("draining", False)),
            )
            prior = self._state_evidence_signature.get(worker_id)
            last_ns = self._state_evidence_ns.get(worker_id, 0)
            was_concurrent = prior is not None and int(prior[0]) >= 2
            is_concurrent = len(active) >= 2
            if (
                generated_ns - last_ns >= 50_000_000
                or is_concurrent
                or (was_concurrent and signature != prior)
            ):
                self.events.append(dict(event))
                self._state_evidence_ns[worker_id] = generated_ns
            self._state_evidence_signature[worker_id] = signature
            return
        batch_id = event.get("batch_id")
        if event_type in {"accepted", "batch_started", "batch_completed"}:
            if not isinstance(batch_id, str) or batch_id not in self.batches:
                raise OnlineControllerError("worker event names an unknown batch")
            batch = self.batches[batch_id]
            if batch.target_node != worker_id:
                raise OnlineControllerError("worker completed another node's batch")
        if event_type == "accepted":
            batch.worker_receive_ns = nanoseconds(
                event.get("worker_receive_ns"), "worker_receive_ns"
            )
            for request_id in batch.request_ids:
                self.request_runtime[request_id].worker_receive_ns = batch.worker_receive_ns
                self.request_runtime[request_id].status = "accepted"
        elif event_type == "batch_started":
            batch.gpu_dispatch_ns = nanoseconds(
                event.get("cpu_dispatch_ns"), "cpu_dispatch_ns"
            )
            for request_id in batch.request_ids:
                self.request_runtime[request_id].gpu_dispatch_ns = batch.gpu_dispatch_ns
                self.request_runtime[request_id].status = "running"
        elif event_type == "batch_completed":
            logical = event.get("logical_request_ids")
            if not isinstance(logical, list) or tuple(logical) != batch.request_ids:
                raise OnlineControllerError("native batch membership differs")
            batch.gpu_finish_ns = nanoseconds(event.get("worker_finish_ns"), "worker_finish_ns")
            batch.native_service_ms = float(event.get("native_service_us", 0.0)) / 1000.0
            batch.restricted_gpu_ms = float(event.get("restricted_gpu_us", 0.0)) / 1000.0
            batch.unrestricted_gpu_ms = float(event.get("unrestricted_gpu_us", 0.0)) / 1000.0
            execution_path = event.get("execution_path")
            split_kernel = event.get("split_kernel")
            if (
                not isinstance(execution_path, str)
                or not execution_path
                or isinstance(split_kernel, bool)
                or not isinstance(split_kernel, int)
                or split_kernel < 0
            ):
                raise OnlineControllerError("native execution-path evidence is invalid")
            batch.execution_path = execution_path
            batch.split_kernel = split_kernel
            if (
                batch.worker_receive_ns <= 0
                or batch.gpu_dispatch_ns < batch.worker_receive_ns
                or batch.gpu_finish_ns < batch.gpu_dispatch_ns
                or batch.native_service_ms <= 0.0
            ):
                raise OnlineControllerError("native batch timestamps are not monotonic")
            worker = self.workers[worker_id]
            worker.outstanding_batches -= 1
            worker.completed_batches += 1
            if worker.outstanding_batches < 0:
                raise OnlineControllerError("worker outstanding accounting regressed")
            if (
                worker.outstanding_batches == 0
                and self.native_mode not in {
                    "adaptive",
                    "coarse-timeshare",
                    "spatial-quota",
                }
            ):
                worker.reserved_until_ns = batch.gpu_finish_ns
            for request_id in batch.request_ids:
                runtime = self.request_runtime[request_id]
                runtime.gpu_finish_ns = batch.gpu_finish_ns
                runtime.native_service_ms = batch.native_service_ms
                runtime.status = "response_pending"
                response_due = batch.gpu_finish_ns + int(
                    runtime.network_response_ms * 1_000_000
                )
                heapq.heappush(
                    self.response_heap,
                    (response_due, self._next_heap_sequence(), request_id),
                )
        elif event_type == "drained":
            self.workers[worker_id].drained = True

    def _poll_workers(self) -> bool:
        progressed = False
        for worker_id, worker in self.workers.items():
            latest_state: dict[str, object] | None = None
            for _ in range(MAX_WORKER_EVENTS_PER_TICK):
                event = worker.client.poll_event()
                if event is None:
                    break
                if event.get("type") == "state":
                    latest_state = event
                    continue
                self._handle_worker_event(worker_id, event)
                progressed = True
            if latest_state is not None:
                self._handle_worker_event(worker_id, latest_state)
                progressed = True
        return progressed

    def _complete_response(self, request_id: str, now_ns: int) -> None:
        runtime = self.request_runtime[request_id]
        runtime.completion_ns = now_ns
        runtime.status = "completed"

    def _all_terminal(self) -> bool:
        return len(self.request_runtime) == len(self.requests) and all(
            row.status.startswith("rejected") or row.status == "completed"
            for row in self.request_runtime.values()
        )

    def _flush_remaining(self, now_ns: int) -> None:
        for key in sorted(self.pending_by_key):
            while self.pending_by_key[key]:
                self._form_batch(key, "workload_end", now_ns)

    def _next_due_ns(self, arrival_index: int) -> int | None:
        values: list[int] = []
        if arrival_index < len(self.requests):
            values.append(self._arrival_wall_ns(self.requests[arrival_index]))
        for heap in (
            self.flush_heap,
            self.transit_heap,
            self.submit_heap,
            self.response_heap,
            self.snapshot_heap,
        ):
            if heap:
                values.append(heap[0][0])
        if self._drain_sent:
            values.append(self._drain_started_ns + int(self.options.drain_timeout_seconds * 1e9))
        return min(values) if values else None

    def _run_loop(self) -> None:
        arrival_index = 0
        workload_end_ns = self.start_ns + int(
            self.contract.workload.duration_seconds * 1_000_000_000
        )
        end_flushed = False
        while True:
            progressed = self._poll_workers()
            now = raw_nanoseconds()

            control_events = 0
            while (
                self.response_heap
                and self.response_heap[0][0] <= now
                and control_events < MAX_CONTROL_EVENTS_PER_TICK
            ):
                due, _, request_id = heapq.heappop(self.response_heap)
                self._complete_response(request_id, max(now, due))
                control_events += 1
                progressed = True

            control_events = 0
            while (
                self.snapshot_heap
                and self.snapshot_heap[0][0] <= now
                and control_events < MAX_CONTROL_EVENTS_PER_TICK
            ):
                _, _, ingress, target, snapshot = heapq.heappop(self.snapshot_heap)
                self.peer_views[(ingress, target)] = snapshot
                control_events += 1
                progressed = True

            control_events = 0
            while (
                self.transit_heap
                and self.transit_heap[0][0] <= now
                and control_events < MAX_CONTROL_EVENTS_PER_TICK
            ):
                due, _, request_id = heapq.heappop(self.transit_heap)
                self._enqueue_target(request_id, max(now, due))
                control_events += 1
                progressed = True

            control_events = 0
            while (
                self.flush_heap
                and self.flush_heap[0][0] <= now
                and control_events < MAX_CONTROL_EVENTS_PER_TICK
            ):
                _, generation, key, cause = heapq.heappop(self.flush_heap)
                if generation == self.flush_generation.get(key) and self.pending_by_key.get(key):
                    self._form_batch(key, cause, now)
                    progressed = True
                control_events += 1

            control_events = 0
            while (
                self.submit_heap
                and self.submit_heap[0][0] <= now
                and control_events < MAX_CONTROL_EVENTS_PER_TICK
            ):
                _, _, batch_id = heapq.heappop(self.submit_heap)
                self._submit_batch(self.batches[batch_id], now)
                control_events += 1
                progressed = True

            arrivals = 0
            while (
                arrival_index < len(self.requests)
                and self._arrival_wall_ns(self.requests[arrival_index]) <= now
                and arrivals < MAX_ARRIVALS_PER_TICK
            ):
                self._accept_arrival(self.requests[arrival_index], now)
                arrival_index += 1
                arrivals += 1
                progressed = True

            if (
                not end_flushed
                and arrival_index == len(self.requests)
                and not self.transit_heap
                and now >= workload_end_ns
            ):
                self._flush_remaining(now)
                end_flushed = True
                progressed = True
            if (
                end_flushed
                and not self._drain_sent
                and not self.submit_heap
                and not self.transit_heap
                and not self.response_heap
                and all(worker.outstanding_batches == 0 for worker in self.workers.values())
                and self._all_terminal()
            ):
                for worker in self.workers.values():
                    worker.client.drain()
                self._drain_sent = True
                self._drain_started_ns = now
                progressed = True
            if self._drain_sent and all(worker.drained for worker in self.workers.values()):
                for worker in self.workers.values():
                    worker.client.stop()
                break
            if self._drain_sent and now - self._drain_started_ns > int(
                self.options.drain_timeout_seconds * 1_000_000_000
            ):
                raise OnlineControllerError("native online drain timed out")
            if not progressed:
                due = self._next_due_ns(arrival_index)
                delay = self.options.poll_interval_seconds
                if due is not None:
                    delay = min(delay, max(0.0, (due - now) / 1_000_000_000.0))
                if delay > 0.0:
                    time.sleep(delay)

    def _stop_workers(self, *, success: bool) -> None:
        failures: list[str] = []
        for worker in self.workers.values():
            if success:
                try:
                    code = worker.client.wait(timeout=30.0)
                    if code != 0:
                        failures.append(f"{worker.node_id}: exit {code}")
                except Exception as error:
                    failures.append(f"{worker.node_id}: {error}")
                    worker.client.terminate()
            else:
                worker.client.terminate()
        if failures:
            raise OnlineControllerError("native workers failed: " + "; ".join(failures))

    def _request_rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for request in self.requests:
            runtime = self.request_runtime[request.request_id]
            e2e_ms = (
                (runtime.completion_ns - runtime.arrival_ns) / 1_000_000.0
                if runtime.completion_ns
                else 0.0
            )
            rows.append(
                {
                    "request_id": request.request_id,
                    "ingress_node": request.ingress_node,
                    "target_node": runtime.target_node,
                    "model_id": request.model_id,
                    "batch_id": runtime.batch_id,
                    "arrival_ms": request.arrival_ms,
                    "batch_ready_ms": self._relative_ms(runtime.batch_ready_ns),
                    "route_decision_ms": self._relative_ms(runtime.route_decision_ns),
                    "worker_receive_ms": self._relative_ms(runtime.worker_receive_ns),
                    "gpu_dispatch_ms": self._relative_ms(runtime.gpu_dispatch_ns),
                    "gpu_finish_ms": self._relative_ms(runtime.gpu_finish_ns),
                    "completion_ms": self._relative_ms(runtime.completion_ns),
                    "batch_wait_ms": (
                        (runtime.batch_ready_ns - runtime.target_arrival_ns)
                        / 1_000_000.0
                        if runtime.batch_ready_ns and runtime.target_arrival_ns
                        else 0.0
                    ),
                    "network_request_ms": runtime.network_request_ms,
                    "target_arrival_ms": self._relative_ms(runtime.target_arrival_ns),
                    "worker_queue_ms": (
                        (runtime.gpu_dispatch_ns - runtime.worker_receive_ns) / 1_000_000.0
                        if runtime.gpu_dispatch_ns and runtime.worker_receive_ns
                        else 0.0
                    ),
                    "native_service_ms": runtime.native_service_ms,
                    "network_response_ms": runtime.network_response_ms,
                    "e2e_ms": e2e_ms,
                    "deadline_ms": request.deadline_ms,
                    "requested_sm": runtime.requested_sm,
                    "offloaded": bool(
                        runtime.target_node and runtime.target_node != request.ingress_node
                    ),
                    "within_slo": runtime.status == "completed" and e2e_ms <= request.deadline_ms,
                    "status": runtime.status,
                }
            )
        return rows

    def _batch_rows(self) -> list[dict[str, object]]:
        return [
            {
                "batch_id": row.batch_id,
                "ingress_node": row.ingress_node,
                "ingress_nodes": "|".join(row.ingress_nodes),
                "target_node": row.target_node,
                "model_id": row.model_id,
                "items": len(row.request_ids),
                "max_batch": row.maximum_batch,
                "dispatch_cause": row.dispatch_cause,
                "base_requested_sm": row.base_requested_sm,
                "requested_sm": row.requested_sm,
                "resource_rescued": row.resource_rescued,
                "resource_rescue_reason": row.resource_rescue_reason,
                "ready_ms": self._relative_ms(row.ready_ns),
                "route_decision_ms": self._relative_ms(row.route_decision_ns),
                "controller_send_ms": self._relative_ms(row.controller_send_ns),
                "worker_receive_ms": self._relative_ms(row.worker_receive_ns),
                "gpu_dispatch_ms": self._relative_ms(row.gpu_dispatch_ns),
                "gpu_finish_ms": self._relative_ms(row.gpu_finish_ns),
                "native_service_ms": row.native_service_ms,
                "isolated_reference_ms": row.predicted_service_ms,
                "restricted_gpu_ms": row.restricted_gpu_ms,
                "unrestricted_gpu_ms": row.unrestricted_gpu_ms,
                "execution_path": row.execution_path,
                "split_kernel": row.split_kernel,
                "offloaded": any(
                    self.request_runtime[request_id].request.ingress_node
                    != row.target_node
                    for request_id in row.request_ids
                ),
                "local_requests": sum(
                    self.request_runtime[request_id].request.ingress_node
                    == row.target_node
                    for request_id in row.request_ids
                ),
                "remote_requests": sum(
                    self.request_runtime[request_id].request.ingress_node
                    != row.target_node
                    for request_id in row.request_ids
                ),
            }
            for row in self.batches.values()
        ]

    def _write_outputs(self) -> OnlineRunResult:
        request_rows = self._request_rows()
        batch_rows = self._batch_rows()
        request_csv = self.result_directory / "online_requests.csv"
        batch_csv = self.result_directory / "online_batches.csv"
        with request_csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=REQUEST_FIELDS)
            writer.writeheader()
            writer.writerows(request_rows)
        with batch_csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=BATCH_FIELDS)
            writer.writeheader()
            writer.writerows(batch_rows)
        event_jsonl = self.result_directory / "online_events.jsonl"
        with event_jsonl.open("w", encoding="utf-8") as output:
            for event in self.events:
                output.write(json.dumps(event, allow_nan=False, sort_keys=True) + "\n")
        completed = [row for row in request_rows if row["status"] == "completed"]
        latencies = [float(row["e2e_ms"]) for row in completed]
        within = sum(bool(row["within_slo"]) for row in request_rows)
        offloaded = sum(bool(row["offloaded"]) for row in request_rows)
        summary_document = {
            "schema_version": 1,
            "kind": "costm_native_online_summary",
            "preset": self.preset.name,
            "native_mode": self.native_mode,
            "offered": len(request_rows),
            "completed": len(completed),
            "batches": len(batch_rows),
            "resource_rescued_batches": sum(
                bool(row["resource_rescued"]) for row in batch_rows
            ),
            "offloaded": offloaded,
            "offload_rate": offloaded / len(request_rows) if request_rows else 0.0,
            "ddl_attainment": within / len(request_rows) if request_rows else 0.0,
            "throughput_rps": len(completed) / self.contract.workload.duration_seconds,
            "latency": {
                "mean_ms": statistics.fmean(latencies) if latencies else 0.0,
                "p50_ms": _percentile(latencies, 0.50),
                "p95_ms": _percentile(latencies, 0.95),
                "p99_ms": _percentile(latencies, 0.99),
            },
            "validation": {
                "all_offered_accounted": len(request_rows) == len(self.requests),
                "all_completed_map_to_one_batch": all(
                    bool(row["batch_id"]) for row in completed
                ),
                "worker_count": len(self.workers),
                "distinct_worker_pids": len({row.pid for row in self.workers.values()}),
                "distinct_cuda_devices": len(
                    {row.client.spec.device for row in self.workers.values()}
                ),
                "routing_precomputed": False,
                "network_semantics": "wall_clock_delay_injection_not_cross_host_nic",
                "gpu_start_semantics": "host_dispatch_before_native_launch",
                "gpu_elapsed_semantics": "cuda_event_elapsed",
            },
        }
        summary = _atomic_json(self.result_directory / "summary.json", summary_document)
        inputs = {
            "contract": {"path": os.fspath(self.contract.path), "sha256": _sha256(self.contract.path)},
            "capacity": {"path": os.fspath(self.capacity.path), "sha256": _sha256(self.capacity.path)},
            "interference": {"path": os.fspath(self.interference.path), "sha256": _sha256(self.interference.path)},
            "worker_binary": {"path": os.fspath(self.worker_binary), "sha256": _sha256(self.worker_binary)},
        }
        for name, path in (
            ("placement", self.options.placement_path),
            ("workload", self.options.workload_path),
        ):
            if path is not None:
                selected = path.expanduser().resolve(strict=True)
                inputs[name] = {"path": os.fspath(selected), "sha256": _sha256(selected)}
        manifest_document = {
            "schema_version": 1,
            "formal_window": {
                "monotonic_start_ns": self.start_ns,
                "wall_start_ns": self.formal_wall_start_ns,
                "wall_end_ns": self.formal_wall_end_ns,
                "duration_seconds": self.contract.workload.duration_seconds,
            },
            "kind": "costm_native_online_run",
            "session_id": self.options.session_id,
            "preset": self.preset.document(),
            "native_mapping": {
                "mode": self.native_mode,
                "quota_enforcement": (
                    "restricted_cuda_context"
                    if self.native_mode in {"restricted-only", "spatial-quota"}
                    else "precreated_restricted_and_unrestricted_cuda_contexts"
                    if self.native_mode == "coarse-timeshare"
                    else "not_applicable"
                ),
                "routing_online": True,
                "cyclic_gc_disabled_during_formal_window": True,
                "remote_state_policy": (
                    "authoritative_target_quote_with_unseen_submissions"
                    if self.preset.name == "costm"
                    else "delayed_peer_snapshot"
                ),
                "network": "injected_wall_clock_delay",
                "batch_wait_policy": (
                    "ddl_fraction_0p08_clamped_0p5ms_to_contract_max"
                    if self.preset.name == "costm"
                    else "half_state_epoch_clamped_to_contract_max"
                    if self.native_mode == "coarse-timeshare"
                    else "contract_max_with_restricted_e2e_deadline_guard"
                    if self.native_mode == "spatial-quota"
                    else "contract_max"
                ),
                "deadline_rescue_policy": (
                    "per_batch_minimum_feasible_sm_with_incumbent_slo_guard;"
                    "kernel_boundary_unrestricted_rescue_is_nonsticky"
                    if self.native_mode == "adaptive"
                    else "not_applicable"
                ),
                "spatial_quota_policy": (
                    {
                        "admission": "distinct_models_sum_requested_sm_lte_physical_sm",
                        "selection": "per_batch_lowest_feasible_legal_tier",
                        "interference": "not_predicted_linear_quota_baseline",
                        "downgrade": "not_applicable_no_global_request_writeback",
                        "running_batch_mutation": False,
                        "base_legal_sm": {
                            worker_id: {
                                model_id: self._base_spatial_quota(worker_id, model_id)
                                for model_id in sorted(worker.legal_sms)
                            }
                            for worker_id, worker in sorted(self.workers.items())
                        },
                        "final_selected_sm": {
                            worker_id: {
                                model_id: self._spatial_quotas[(worker_id, model_id)]
                                for model_id in sorted(worker.legal_sms)
                            }
                            for worker_id, worker in sorted(self.workers.items())
                        },
                    }
                    if self.native_mode == "spatial-quota"
                    else None
                ),
                "coarse_timeshare_policy": (
                    {
                        "idle": "whole_request_unrestricted_epoch",
                        "contention": "restricted_prefix_with_single_tail_handoff",
                        "interference_view": "symmetric_model_level",
                        "kernel_chunk_reallocation": False,
                        "epoch_ms": self.contract.state.epoch_ms,
                    }
                    if self.native_mode == "coarse-timeshare"
                    else None
                ),
            },
            "resource_plan": self.resource_plan.document(),
            "inputs": inputs,
            "workers": [
                {
                    "worker_id": row.node_id,
                    "device": row.client.spec.device,
                    "pid": row.pid,
                    "resident_models": sorted(row.legal_sms),
                    "legal_sms": {key: list(value) for key, value in sorted(row.legal_sms.items())},
                    "completed_batches": row.completed_batches,
                }
                for row in self.workers.values()
            ],
            "outputs": {
                "requests": request_csv.name,
                "batches": batch_csv.name,
                "events": event_jsonl.name,
                "summary": summary.name,
            },
        }
        manifest = _atomic_json(self.result_directory / "manifest.json", manifest_document)
        return OnlineRunResult(
            self.result_directory,
            manifest,
            request_csv,
            batch_csv,
            event_jsonl,
            summary,
        )

    def run(self) -> OnlineRunResult:
        if not self.requests:
            raise OnlineControllerError("online run requires at least one request")
        if any(
            self.requests[index].arrival_ms > self.requests[index + 1].arrival_ms
            for index in range(len(self.requests) - 1)
        ):
            raise OnlineControllerError("online requests are not arrival ordered")
        self._prepare_directory()
        success = False
        try:
            self._start_workers()
            monotonic_now_ns = raw_nanoseconds()
            wall_now_ns = time.time_ns()
            self.start_ns = monotonic_now_ns + 5_000_000
            self.formal_wall_start_ns = wall_now_ns + (
                self.start_ns - monotonic_now_ns
            )
            self.formal_wall_end_ns = self.formal_wall_start_ns + int(
                self.contract.workload.duration_seconds * 1_000_000_000
            )
            self._initial_snapshots()
            while raw_nanoseconds() < self.start_ns:
                time.sleep(0)
            cyclic_gc_was_enabled = gc.isenabled()
            if cyclic_gc_was_enabled:
                gc.disable()
            try:
                self._run_loop()
            finally:
                if cyclic_gc_was_enabled:
                    gc.enable()
            self._stop_workers(success=True)
            success = True
            return self._write_outputs()
        finally:
            if not success:
                for worker in self.workers.values():
                    worker.client.terminate()


def run_online_native(
    contract: EdgeContract,
    capacity: CapacityCatalog,
    interference: InterferenceCatalog,
    placement: PlacementPlan,
    requests: Sequence[EdgeRequest],
    worker_binary: Path,
    result_directory: Path,
    options: OnlineRunOptions,
    *,
    worker_factory: WorkerFactory = NativeOnlineWorker,
) -> OnlineRunResult:
    return OnlineController(
        contract,
        capacity,
        interference,
        placement,
        requests,
        worker_binary,
        result_directory,
        options,
        worker_factory=worker_factory,
    ).run()


__all__ = (
    "BATCH_FIELDS",
    "REQUEST_FIELDS",
    "OnlineController",
    "OnlineControllerError",
    "OnlineRunOptions",
    "OnlineRunResult",
    "WorkerClient",
    "run_online_native",
)
