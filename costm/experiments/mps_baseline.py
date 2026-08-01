"""Traditional N-way MPS baseline with fail-closed process ownership."""

from __future__ import annotations

import argparse
import csv
import ctypes
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import queue
import secrets
import selectors
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Callable, Mapping, Sequence, TextIO

from .arrivals import read_manifest, read_manifest_metadata
from .cases import load_matrix_manifest
from .resources import ResourceSampler
from costm.runtime.lane_manager import IsolatedMPS
from costm.runtime.lane_worker import prepare_lane_environment
from costm.runtime.contracts import PROHIBITED_ORION_ROOTS


DEFAULT_MATRIX = Path("experiments/n3/n3_matrix.json")
DEFAULT_PYTHON = Path(os.environ.get("COSTM_PYTHON", sys.executable))
FORBIDDEN_ORION_ENVIRONMENT = frozenset(
    {
        "LD_PRELOAD",
        "ORION_HOME",
        "COSTM_ORION_CAPTURE_LIB",
        "COSTM_ORION_SCHEDULER_LIB",
    }
)
REQUEST_FIELDS = (
    "case",
    "mechanism",
    "load",
    "repeat",
    "phase",
    "group",
    "lane",
    "client",
    "role",
    "model",
    "batch_size",
    "request_id",
    "arrival_seed",
    "scheduled_ns",
    "submit_ns",
    "start_ns",
    "complete_ns",
    "admission_delay_ms",
    "queue_wait_ms",
    "service_ms",
    "e2e_ms",
    "status",
    "warmup",
    "requested_sm",
    "actual_sm",
    "pid",
    "context_handle",
)


class MPSBaselineError(RuntimeError):
    """Raised when a traditional-MPS run violates its evidence contract."""


@dataclass(frozen=True)
class MPSWorkerPlan:
    worker_id: str
    lane_id: str
    client_id: int
    model: str
    role: str
    batch_size: int
    requested_sm: int
    environment: Mapping[str, str]
    arrival_manifest: Path
    result_dir: Path


@dataclass(frozen=True)
class MPSBaselinePlan:
    case: str
    matrix_path: Path
    result_dir: Path
    arrival_manifest: Path
    load: str
    repeat: int
    seed: int
    measurement_seconds: float
    drain_seconds: float
    warmup_requests: int
    full_sm: int
    device: int
    workers: tuple[MPSWorkerPlan, ...]
    mechanism_label: str
    allow_bounded_oversubscription: bool = False
    allow_bounded_undercommit: bool = False
    undercommit_floor_fraction: float = 0.70
    mps_daemon_count: int = 1
    start_gate: str = "shared_monotonic_start_ns"


@dataclass
class _ManagedWorker:
    plan: MPSWorkerPlan
    process: subprocess.Popen[bytes]
    pgid: int
    channel: socket.socket
    stdout_handle: TextIO
    stderr_handle: TextIO
    command: tuple[str, ...]
    config_path: Path
    receive_buffer: bytearray = field(default_factory=bytearray)
    events: list[dict[str, object]] = field(default_factory=list)
    channel_closed: bool = False
    ready_event: dict[str, object] | None = None
    started_event: dict[str, object] | None = None
    finished_event: dict[str, object] | None = None
    process_map: Path | None = None
    return_code: int | None = None


def _absolute_existing(path: Path, field: str) -> Path:
    try:
        return path.expanduser().resolve(strict=True)
    except OSError as error:
        raise MPSBaselineError(f"{field} does not exist: {path}") from error


def _strip_orion_environment(environment: Mapping[str, str]) -> dict[str, str]:
    cleaned = {
        str(key): str(value)
        for key, value in environment.items()
        if key not in FORBIDDEN_ORION_ENVIRONMENT
        and not str(key).startswith("ORION_")
        and not str(key).startswith("COSTM_ORION_")
    }
    return cleaned


def _manifest_specs(metadata: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    raw_specs = metadata.get("specs")
    if not isinstance(raw_specs, list) or not all(
        isinstance(spec, Mapping) for spec in raw_specs
    ):
        raise MPSBaselineError("arrival manifest metadata has invalid specs")
    return tuple(raw_specs)


def build_mps_plan(
    matrix_path: Path,
    *,
    arrival_manifest: Path,
    load: str,
    repeat: int,
    result_dir: Path,
    base_environment: Mapping[str, str] | None = None,
    full_sm: int = 80,
    device: int = 0,
) -> MPSBaselinePlan:
    """Build an immutable N-way MPS plan and validate common arrivals."""

    matrix_file = _absolute_existing(matrix_path, "matrix manifest")
    arrival_file = _absolute_existing(arrival_manifest, "arrival manifest")
    matrix = load_matrix_manifest(matrix_file)
    if matrix.full_sm_count != full_sm:
        raise MPSBaselineError(
            f"matrix full_sm_count is {matrix.full_sm_count}, not requested {full_sm}"
        )
    try:
        repeat_index = matrix.repeats.index(repeat)
    except ValueError as error:
        raise MPSBaselineError(f"repeat {repeat} is absent from the matrix") from error
    selected_load = next((candidate for candidate in matrix.loads if candidate.name == load), None)
    if selected_load is None:
        raise MPSBaselineError(f"load {load!r} is absent from the matrix")
    mechanism = next(
        (candidate for candidate in matrix.mechanisms if candidate.kind == "traditional-mps"),
        None,
    )
    if mechanism is None or len(mechanism.sm_counts) != len(matrix.clients):
        raise MPSBaselineError("matrix has no N-way traditional-MPS mechanism")
    allow_bounded_oversubscription = bool(
        mechanism.allow_bounded_oversubscription
    )
    allow_bounded_undercommit = bool(mechanism.allow_bounded_undercommit)
    undercommit_floor_fraction = float(mechanism.undercommit_floor_fraction)
    if allow_bounded_oversubscription and allow_bounded_undercommit:
        raise MPSBaselineError(
            "bounded MPS oversubscription and undercommit cannot be enabled together"
        )
    requested_sm_total = sum(mechanism.sm_counts)
    maximum_oversubscribed_sm = math.floor(full_sm * 1.05)
    minimum_undercommitted_sm = math.ceil(
        full_sm * undercommit_floor_fraction
    )
    if requested_sm_total == full_sm:
        if allow_bounded_oversubscription:
            raise MPSBaselineError(
                "bounded MPS oversubscription is declared but quotas do not oversubscribe"
            )
        if allow_bounded_undercommit:
            raise MPSBaselineError(
                "bounded MPS undercommit is declared but quotas do not undercommit"
            )
    elif requested_sm_total < full_sm:
        if not (
            allow_bounded_undercommit
            and minimum_undercommitted_sm <= requested_sm_total < full_sm
        ):
            raise MPSBaselineError(
                f"traditional-MPS quotas sum to {requested_sm_total}, not {full_sm}; "
                "bounded undercommit must be explicitly declared and remain between "
                f"{minimum_undercommitted_sm} SM inclusive and {full_sm} SM exclusive"
            )
    elif not (
        allow_bounded_oversubscription
        and full_sm < requested_sm_total <= maximum_oversubscribed_sm
    ):
        raise MPSBaselineError(
            f"traditional-MPS quotas sum to {requested_sm_total}, not {full_sm}; "
            "bounded oversubscription must be explicitly declared and cannot exceed "
            f"{maximum_oversubscribed_sm} SM"
        )

    arrivals = read_manifest(arrival_file)
    metadata = read_manifest_metadata(arrival_file)
    specs = _manifest_specs(metadata)
    if int(metadata.get("client_count", -1)) != len(matrix.clients):
        raise MPSBaselineError(
            f"arrival manifest does not contain exactly {len(matrix.clients)} clients"
        )
    if float(metadata.get("measurement_seconds", -1)) != matrix.measurement_seconds:
        raise MPSBaselineError("arrival measurement duration differs from the matrix")
    if float(metadata.get("drain_seconds", -1)) != matrix.drain_seconds:
        raise MPSBaselineError("arrival drain duration differs from the matrix")
    expected_seed = matrix.seeds[repeat_index]
    arrival_counts = {
        client_id: sum(arrival.client_id == client_id for arrival in arrivals)
        for client_id in range(len(matrix.clients))
    }
    for client_id, (spec, expected_rps) in enumerate(
        zip(specs, selected_load.rps_by_client, strict=True)
    ):
        if int(spec.get("client_id", -1)) != client_id:
            raise MPSBaselineError("arrival client IDs are not contiguous")
        if float(spec.get("rps", -1)) != expected_rps:
            raise MPSBaselineError(
                f"arrival RPS for client {client_id} differs from load {load}"
            )
        if int(spec.get("seed", -1)) != expected_seed:
            raise MPSBaselineError(
                f"arrival seed for client {client_id} differs from repeat {repeat}"
            )
        expected_count = (
            int(spec["offered_count"])
            if spec.get("distribution") == "poisson"
            else math.floor(expected_rps * matrix.measurement_seconds)
        )
        if arrival_counts[client_id] != expected_count:
            raise MPSBaselineError(
                f"arrival count for client {client_id} is {arrival_counts[client_id]}, "
                f"expected {expected_count}"
            )

    selected_result = result_dir.expanduser().resolve(strict=False)
    source_environment = _strip_orion_environment(
        os.environ if base_environment is None else base_environment
    )
    workers: list[MPSWorkerPlan] = []
    for client, requested_sm in zip(matrix.clients, mechanism.sm_counts, strict=True):
        lane_id = f"traditional_mps_client{client.client_id}_sm{requested_sm}"
        worker_environment = prepare_lane_environment(
            source_environment,
            lane_id=lane_id,
            requested_sm=requested_sm,
            full_sm=full_sm,
            device=device,
        )
        workers.append(
            MPSWorkerPlan(
                worker_id=f"client{client.client_id}_{client.arch}_sm{requested_sm}",
                lane_id=lane_id,
                client_id=client.client_id,
                model=client.arch,
                role=client.role,
                batch_size=client.batchsize,
                requested_sm=requested_sm,
                environment=worker_environment,
                arrival_manifest=arrival_file,
                result_dir=selected_result / "workers" / f"client{client.client_id}",
            )
        )
    return MPSBaselinePlan(
        case=matrix.name,
        matrix_path=matrix_file,
        result_dir=selected_result,
        arrival_manifest=arrival_file,
        load=load,
        repeat=repeat,
        seed=expected_seed,
        measurement_seconds=matrix.measurement_seconds,
        drain_seconds=matrix.drain_seconds,
        warmup_requests=matrix.warmup_requests,
        full_sm=full_sm,
        device=device,
        workers=tuple(workers),
        mechanism_label=mechanism.name,
        allow_bounded_oversubscription=allow_bounded_oversubscription,
        allow_bounded_undercommit=allow_bounded_undercommit,
        undercommit_floor_fraction=undercommit_floor_fraction,
    )


def build_n3_mps_plan(
    matrix_path: Path,
    *,
    arrival_manifest: Path,
    load: str,
    repeat: int,
    result_dir: Path,
    base_environment: Mapping[str, str] | None = None,
    full_sm: int = 80,
    device: int = 0,
) -> MPSBaselinePlan:
    """Compatibility wrapper for the canonical three-client MPS baseline."""

    plan = build_mps_plan(
        matrix_path,
        arrival_manifest=arrival_manifest,
        load=load,
        repeat=repeat,
        result_dir=result_dir,
        base_environment=base_environment,
        full_sm=full_sm,
        device=device,
    )
    if len(plan.workers) != 3:
        raise MPSBaselineError("traditional N=3 MPS requires exactly three clients")
    return plan


def _worker_config(plan: MPSBaselinePlan, worker: MPSWorkerPlan) -> dict[str, object]:
    return {
        "schema_version": 1,
        "case": plan.case,
        "mechanism": "traditional_mps",
        "mechanism_label": plan.mechanism_label,
        "load": plan.load,
        "repeat": plan.repeat,
        "seed": plan.seed,
        "measurement_seconds": plan.measurement_seconds,
        "drain_seconds": plan.drain_seconds,
        "warmup_requests": plan.warmup_requests,
        "full_sm": plan.full_sm,
        "device": plan.device,
        "worker_id": worker.worker_id,
        "lane_id": worker.lane_id,
        "client_id": worker.client_id,
        "model": worker.model,
        "role": worker.role,
        "batch_size": worker.batch_size,
        "requested_sm": worker.requested_sm,
        "arrival_manifest": os.fspath(worker.arrival_manifest),
        "result_dir": os.fspath(worker.result_dir),
    }


def mps_worker_command(
    _worker: MPSWorkerPlan,
    config_path: Path,
    event_fd: int,
    python_executable: Path,
) -> tuple[str, ...]:
    return (
        os.fspath(python_executable),
        "-m",
        "costm.experiments.mps_baseline",
        "worker",
        "--worker-config",
        os.fspath(config_path),
        "--event-fd",
        str(event_fd),
    )


CommandBuilder = Callable[[MPSWorkerPlan, Path, int, Path], tuple[str, ...]]
SamplerFactory = Callable[[Path], ResourceSampler]
KillProcessGroup = Callable[[int, int], None]
ProcessGroupProbe = Callable[[int], bool]
ProcessMapReader = Callable[[int], str]


def _default_group_exists(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read_process_map(pid: int) -> str:
    try:
        text = (Path("/proc") / str(pid) / "maps").read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError as error:
        raise MPSBaselineError(f"cannot capture process map for PID {pid}: {error}") from error
    if not text.strip():
        raise MPSBaselineError(f"process map for PID {pid} is empty")
    return text


class MPSBaselineController:
    """Own one isolated MPS daemon and one ordered process per model."""

    def __init__(
        self,
        plan: MPSBaselinePlan,
        *,
        costm_root: Path | None = None,
        python_executable: Path = DEFAULT_PYTHON,
        context_audit_library: Path | None = None,
        mps: IsolatedMPS | None = None,
        command_builder: CommandBuilder = mps_worker_command,
        sampler_factory: SamplerFactory = ResourceSampler,
        process_map_reader: ProcessMapReader = _read_process_map,
        killpg: KillProcessGroup = os.killpg,
        process_group_exists: ProcessGroupProbe | None = None,
        startup_timeout: float = 600.0,
        finish_timeout: float | None = None,
        termination_timeout: float = 10.0,
        gate_lead_seconds: float = 0.1,
    ) -> None:
        self.plan = plan
        self.costm_root = (
            costm_root or Path(__file__).resolve().parents[2]
        ).expanduser().resolve(strict=True)
        self.python_executable = python_executable.expanduser().absolute()
        self.context_audit_library = (
            context_audit_library
            or self.costm_root / "build/orion_runtime/lib/context_audit.so"
        ).expanduser().absolute()
        self.mps = mps or IsolatedMPS(
            Path("/tmp") / f"costm_mps_{os.getpid()}_{secrets.token_hex(6)}",
            plan.result_dir / "mps_evidence",
        )
        self.command_builder = command_builder
        self.sampler_factory = sampler_factory
        self.process_map_reader = process_map_reader
        self.killpg = killpg
        self.process_group_exists = process_group_exists or _default_group_exists
        self.startup_timeout = startup_timeout
        self.finish_timeout = finish_timeout or (
            plan.measurement_seconds + plan.drain_seconds + 30.0
        )
        self.termination_timeout = termination_timeout
        self.gate_lead_seconds = gate_lead_seconds
        self.workers: list[_ManagedWorker] = []
        self.terminated_pgids: list[int] = []
        self.common_start_ns: int | None = None
        self._sampler: ResourceSampler | None = None
        self._mps_started = False
        self._error: str | None = None
        self._has_run = False
        self._event_path = plan.result_dir / "controller_events.jsonl"
        if not plan.workers:
            raise MPSBaselineError("controller requires at least one MPS worker")
        matrix = load_matrix_manifest(plan.matrix_path)
        if plan.case != matrix.name or len(plan.workers) != len(matrix.clients):
            raise MPSBaselineError(
                "controller plan does not match the declared matrix clients"
            )
        mechanisms = tuple(
            mechanism
            for mechanism in matrix.mechanisms
            if mechanism.kind == "traditional-mps"
        )
        if len(mechanisms) != 1:
            raise MPSBaselineError(
                "controller matrix must declare exactly one traditional-MPS mechanism"
            )
        mechanism = mechanisms[0]
        if plan.mechanism_label != mechanism.name:
            raise MPSBaselineError(
                "controller plan mechanism label differs from the matrix"
            )
        client_ids = [worker.client_id for worker in plan.workers]
        if client_ids != list(range(len(plan.workers))):
            raise MPSBaselineError(
                "controller requires workers ordered by contiguous client ID"
            )
        for worker, client, requested_sm in zip(
            plan.workers, matrix.clients, mechanism.sm_counts, strict=True
        ):
            if (
                worker.client_id != client.client_id
                or worker.model != client.arch
                or worker.role != client.role
                or worker.batch_size != client.batchsize
                or worker.requested_sm != requested_sm
            ):
                raise MPSBaselineError(
                    f"controller worker {worker.worker_id} differs from ordered "
                    f"matrix client {client.client_id}"
                )
        if len({worker.worker_id for worker in plan.workers}) != len(plan.workers):
            raise MPSBaselineError("controller requires unique worker IDs")
        if len({worker.lane_id for worker in plan.workers}) != len(plan.workers):
            raise MPSBaselineError("controller requires unique lane IDs")
        if any(
            worker.arrival_manifest != plan.arrival_manifest for worker in plan.workers
        ):
            raise MPSBaselineError("controller workers do not share the plan arrivals")
        requested_sm_total = sum(worker.requested_sm for worker in plan.workers)
        maximum_oversubscribed_sm = math.floor(plan.full_sm * 1.05)
        if (
            plan.allow_bounded_oversubscription
            and plan.allow_bounded_undercommit
        ):
            raise MPSBaselineError(
                "controller plan cannot enable bounded MPS oversubscription and "
                "undercommit together"
            )
        if (
            plan.allow_bounded_oversubscription
            != mechanism.allow_bounded_oversubscription
        ):
            raise MPSBaselineError(
                "controller plan oversubscription declaration differs from the matrix"
            )
        if plan.allow_bounded_undercommit != mechanism.allow_bounded_undercommit:
            raise MPSBaselineError(
                "controller plan undercommit declaration differs from the matrix"
            )
        if not math.isclose(
            plan.undercommit_floor_fraction,
            mechanism.undercommit_floor_fraction,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise MPSBaselineError(
                "controller plan undercommit floor differs from the matrix"
            )
        minimum_undercommitted_sm = math.ceil(
            plan.full_sm * plan.undercommit_floor_fraction
        )
        if requested_sm_total == plan.full_sm:
            if plan.allow_bounded_oversubscription:
                raise MPSBaselineError(
                    "controller plan declares unused bounded MPS oversubscription"
                )
            if plan.allow_bounded_undercommit:
                raise MPSBaselineError(
                    "controller plan declares unused bounded MPS undercommit"
                )
        elif requested_sm_total < plan.full_sm:
            if not (
                plan.allow_bounded_undercommit
                and minimum_undercommitted_sm
                <= requested_sm_total
                < plan.full_sm
            ):
                raise MPSBaselineError(
                    "controller plan has invalid or undeclared MPS undercommit: "
                    f"requested={requested_sm_total}, full={plan.full_sm}, "
                    f"minimum={minimum_undercommitted_sm}"
                )
        elif not (
            plan.allow_bounded_oversubscription
            and plan.full_sm < requested_sm_total <= maximum_oversubscribed_sm
        ):
            raise MPSBaselineError(
                "controller plan has invalid or undeclared MPS oversubscription: "
                f"requested={requested_sm_total}, full={plan.full_sm}, "
                f"maximum={maximum_oversubscribed_sm}"
            )
        for name, value in (
            ("startup_timeout", startup_timeout),
            ("finish_timeout", self.finish_timeout),
            ("termination_timeout", termination_timeout),
            ("gate_lead_seconds", gate_lead_seconds),
        ):
            if value <= 0:
                raise MPSBaselineError(f"{name} must be positive")

    def _emit(self, event: str, **payload: object) -> None:
        row = {"event": event, "timestamp_ns": time.monotonic_ns(), **payload}
        with self._event_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    def _write_plan(self) -> None:
        document = {
            "case": self.plan.case,
            "mechanism": "traditional_mps",
            "mechanism_label": self.plan.mechanism_label,
            "load": self.plan.load,
            "repeat": self.plan.repeat,
            "seed": self.plan.seed,
            "matrix": os.fspath(self.plan.matrix_path),
            "arrival_manifest": os.fspath(self.plan.arrival_manifest),
            "measurement_seconds": self.plan.measurement_seconds,
            "drain_seconds": self.plan.drain_seconds,
            "warmup_requests": self.plan.warmup_requests,
            "mps_daemon_count": self.plan.mps_daemon_count,
            "start_gate": self.plan.start_gate,
            "allow_bounded_oversubscription": (
                self.plan.allow_bounded_oversubscription
            ),
            "allow_bounded_undercommit": self.plan.allow_bounded_undercommit,
            "undercommit_floor_fraction": (
                self.plan.undercommit_floor_fraction
            ),
            "requested_sm_total": sum(
                worker.requested_sm for worker in self.plan.workers
            ),
            "full_sm": self.plan.full_sm,
            "workers": [
                {
                    "worker_id": worker.worker_id,
                    "client_id": worker.client_id,
                    "model": worker.model,
                    "role": worker.role,
                    "batch_size": worker.batch_size,
                    "lane_id": worker.lane_id,
                    "requested_sm": worker.requested_sm,
                    "mps_active_thread_percentage": worker.environment.get(
                        "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"
                    ),
                    "orion_preload": None,
                }
                for worker in self.plan.workers
            ],
        }
        (self.plan.result_dir / "plan.json").write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def _spawn(self, worker: MPSWorkerPlan) -> None:
        worker.result_dir.mkdir(parents=True, exist_ok=False)
        config_path = worker.result_dir / "worker_config.json"
        config_path.write_text(
            json.dumps(_worker_config(self.plan, worker), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        manager_socket, child_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        command = self.command_builder(
            worker, config_path, child_socket.fileno(), self.python_executable
        )
        environment = _strip_orion_environment(worker.environment)
        environment.update(self.mps.environment)
        environment.update(
            {
                "PYTHONUNBUFFERED": "1",
                "PYTHONPATH": os.pathsep.join(
                    item
                    for item in (
                        os.fspath(self.costm_root),
                        environment.get("PYTHONPATH", ""),
                    )
                    if item
                ),
                "COSTM_CONTEXT_AUDIT_LIB": os.fspath(self.context_audit_library),
                "COSTM_WORKER_RESULT_DIR": os.fspath(worker.result_dir),
            }
        )
        forbidden = sorted(FORBIDDEN_ORION_ENVIRONMENT.intersection(environment))
        if forbidden:
            raise MPSBaselineError(f"Orion preload variables reached MPS worker: {forbidden}")
        stdout_handle = (worker.result_dir / "stdout.txt").open("w", encoding="utf-8")
        stderr_handle = (worker.result_dir / "stderr.txt").open("w", encoding="utf-8")
        try:
            process = subprocess.Popen(
                command,
                cwd=self.costm_root,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=stdout_handle,
                stderr=stderr_handle,
                pass_fds=(child_socket.fileno(),),
                start_new_session=True,
            )
        except BaseException:
            manager_socket.close()
            child_socket.close()
            stdout_handle.close()
            stderr_handle.close()
            raise
        child_socket.close()
        manager_socket.setblocking(False)
        managed = _ManagedWorker(
            plan=worker,
            process=process,
            pgid=process.pid,
            channel=manager_socket,
            stdout_handle=stdout_handle,
            stderr_handle=stderr_handle,
            command=command,
            config_path=config_path,
        )
        self.workers.append(managed)
        self._emit(
            "worker_spawned",
            worker_id=worker.worker_id,
            client_id=worker.client_id,
            pid=process.pid,
            pgid=managed.pgid,
            requested_sm=worker.requested_sm,
        )

    def _read_worker(self, worker: _ManagedWorker) -> None:
        while True:
            try:
                chunk = worker.channel.recv(65536)
            except BlockingIOError:
                break
            if not chunk:
                worker.channel_closed = True
                break
            worker.receive_buffer.extend(chunk)
        while b"\n" in worker.receive_buffer:
            raw, _, remainder = worker.receive_buffer.partition(b"\n")
            worker.receive_buffer = bytearray(remainder)
            try:
                event = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise MPSBaselineError(
                    f"worker {worker.plan.worker_id} sent invalid event JSON: {error}"
                ) from error
            if not isinstance(event, dict):
                raise MPSBaselineError(
                    f"worker {worker.plan.worker_id} sent a non-object event"
                )
            worker.events.append(event)
            self._emit(
                "worker_event", worker_id=worker.plan.worker_id, worker_event=event
            )

    def _next_event(
        self, worker: _ManagedWorker, expected: str
    ) -> dict[str, object] | None:
        if not worker.events:
            return None
        event = worker.events.pop(0)
        if event.get("event") == "error":
            raise MPSBaselineError(
                f"worker {worker.plan.worker_id}: {event.get('error', 'unknown error')}"
            )
        if event.get("event") != expected:
            raise MPSBaselineError(
                f"worker {worker.plan.worker_id} sent {event.get('event')!r}; "
                f"expected {expected!r}"
            )
        return event

    def _wait_events(
        self, workers: Sequence[_ManagedWorker], expected: str, timeout: float
    ) -> dict[str, dict[str, object]]:
        pending = {worker.plan.worker_id: worker for worker in workers}
        results: dict[str, dict[str, object]] = {}
        deadline = time.monotonic() + timeout
        selector = selectors.DefaultSelector()
        try:
            for worker in workers:
                selector.register(worker.channel, selectors.EVENT_READ, worker)
            while pending:
                for worker_id, worker in tuple(pending.items()):
                    event = self._next_event(worker, expected)
                    if event is not None:
                        results[worker_id] = event
                        del pending[worker_id]
                        continue
                    return_code = worker.process.poll()
                    if worker.channel_closed or return_code is not None:
                        self._read_worker(worker)
                        event = self._next_event(worker, expected)
                        if event is not None:
                            results[worker_id] = event
                            del pending[worker_id]
                            continue
                        raise MPSBaselineError(
                            f"worker {worker_id} exited before {expected} with code {return_code}"
                        )
                if not pending:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise MPSBaselineError(
                        f"timeout waiting for {expected}: {','.join(sorted(pending))}"
                    )
                for key, _mask in selector.select(min(remaining, 0.1)):
                    self._read_worker(key.data)
        finally:
            selector.close()
        return results

    def _validate_ready(self, worker: _ManagedWorker, event: Mapping[str, object]) -> None:
        expected = worker.plan
        if event.get("client_id") != expected.client_id:
            raise MPSBaselineError(f"worker {expected.worker_id} reported the wrong client")
        if event.get("requested_sm") != expected.requested_sm:
            raise MPSBaselineError(f"worker {expected.worker_id} reported the wrong SM request")
        if event.get("actual_sm") != expected.requested_sm:
            raise MPSBaselineError(
                f"worker {expected.worker_id} actual SM {event.get('actual_sm')} "
                f"does not match requested {expected.requested_sm}"
            )
        if event.get("warmup_requests") != self.plan.warmup_requests:
            raise MPSBaselineError(
                f"worker {expected.worker_id} reported the wrong warmup count"
            )
        if event.get("model_count") != 1:
            raise MPSBaselineError(f"worker {expected.worker_id} did not build exactly one model")
        if event.get("no_orion_preload") is not True:
            raise MPSBaselineError(f"worker {expected.worker_id} loaded an Orion preload")
        correctness = event.get("correctness")
        if not isinstance(correctness, Mapping) or correctness.get("passed") is not True:
            raise MPSBaselineError(f"worker {expected.worker_id} failed model correctness")
        checkpoint = event.get("checkpoint")
        if (
            not isinstance(checkpoint, Mapping)
            or checkpoint.get("name") != "after_warmup"
            or checkpoint.get("actual_sm") != expected.requested_sm
        ):
            raise MPSBaselineError(f"worker {expected.worker_id} has invalid SM evidence")
        pid = event.get("pid")
        if not isinstance(pid, int) or pid != worker.process.pid:
            raise MPSBaselineError(f"worker {expected.worker_id} reported an invalid PID")
        maps = self.process_map_reader(pid)
        prohibited = ("libinttemp.so", "scheduler_eval.so")
        found = [needle for needle in prohibited if needle in maps]
        found.extend(
            os.fspath(root.expanduser().resolve(strict=False))
            for root in PROHIBITED_ORION_ROOTS
            if os.fspath(root.expanduser().resolve(strict=False)) in maps
        )
        if found:
            raise MPSBaselineError(
                f"worker {expected.worker_id} process map contains Orion: {found}"
            )
        process_maps = self.plan.result_dir / "process_maps"
        process_maps.mkdir(parents=True, exist_ok=True)
        destination = process_maps / f"{expected.worker_id}.pid-{pid}.maps"
        destination.write_text(maps, encoding="utf-8")
        worker.process_map = destination
        worker.ready_event = dict(event)

    def _send_common_start(self) -> None:
        self.common_start_ns = time.monotonic_ns() + int(self.gate_lead_seconds * 1e9)
        command = json.dumps(
            {"cmd": "start", "start_ns": self.common_start_ns}, sort_keys=True
        ) + "\n"
        for worker in self.workers:
            try:
                worker.channel.sendall(command.encode("utf-8"))
            except OSError as error:
                raise MPSBaselineError(
                    f"cannot open common gate for {worker.plan.worker_id}: {error}"
                ) from error
        self._emit("common_start_sent", common_start_ns=self.common_start_ns)
        started = self._wait_events(self.workers, "started", self.startup_timeout)
        for worker in self.workers:
            event = started[worker.plan.worker_id]
            if event.get("start_ns") != self.common_start_ns:
                raise MPSBaselineError(
                    f"worker {worker.plan.worker_id} did not use the common start gate"
                )
            worker.started_event = event

    def _wait_finished(self) -> None:
        finished = self._wait_events(self.workers, "finished", self.finish_timeout)
        arrivals = read_manifest(self.plan.arrival_manifest)
        for worker in self.workers:
            event = finished[worker.plan.worker_id]
            if event.get("client_id") != worker.plan.client_id:
                raise MPSBaselineError(
                    f"worker {worker.plan.worker_id} finished the wrong client"
                )
            expected_offered = sum(
                arrival.client_id == worker.plan.client_id for arrival in arrivals
            )
            offered = event.get("offered")
            completed = event.get("completed")
            timed_out = event.get("timed_out")
            if (
                offered != expected_offered
                or completed != expected_offered
                or timed_out != 0
            ):
                raise MPSBaselineError(
                    f"worker {worker.plan.worker_id} request reconciliation failed: "
                    f"offered={offered}, completed={completed}, timed_out={timed_out}, "
                    f"expected={expected_offered}"
                )
            checkpoint = event.get("checkpoint")
            if (
                not isinstance(checkpoint, Mapping)
                or checkpoint.get("name") != "after_measurement"
                or checkpoint.get("actual_sm") != worker.plan.requested_sm
            ):
                raise MPSBaselineError(
                    f"worker {worker.plan.worker_id} lost its effective SM quota"
                )
            worker.finished_event = event
        deadline = time.monotonic() + self.termination_timeout
        for worker in self.workers:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                worker.return_code = worker.process.wait(timeout=remaining)
            except subprocess.TimeoutExpired as error:
                raise MPSBaselineError(
                    f"worker {worker.plan.worker_id} did not exit after finished"
                ) from error
            if worker.return_code != 0:
                raise MPSBaselineError(
                    f"worker {worker.plan.worker_id} exited with {worker.return_code}"
                )

    def _terminate_owned_workers(self) -> None:
        alive = [worker for worker in self.workers if worker.process.poll() is None]
        for worker in alive:
            try:
                self.killpg(worker.pgid, signal.SIGTERM)
                self.terminated_pgids.append(worker.pgid)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + self.termination_timeout
        for worker in alive:
            try:
                worker.process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    self.killpg(worker.pgid, signal.SIGKILL)
                    self.terminated_pgids.append(worker.pgid)
                except ProcessLookupError:
                    pass
                try:
                    worker.process.wait(timeout=self.termination_timeout)
                except subprocess.TimeoutExpired as error:
                    raise MPSBaselineError(
                        f"owned worker group {worker.pgid} survived SIGKILL"
                    ) from error
        for worker in self.workers:
            worker.return_code = worker.process.poll()
            try:
                worker.channel.close()
            finally:
                worker.stdout_handle.close()
                worker.stderr_handle.close()

    def _assert_no_residual_workers(self) -> None:
        residual = [
            worker.pgid for worker in self.workers if self.process_group_exists(worker.pgid)
        ]
        if residual:
            raise MPSBaselineError(f"residual owned process groups remain: {residual}")

    def _summary(self, success: bool) -> dict[str, object]:
        return {
            "case": self.plan.case,
            "mechanism": "traditional_mps",
            "mechanism_label": self.plan.mechanism_label,
            "load": self.plan.load,
            "repeat": self.plan.repeat,
            "success": success,
            "error": self._error,
            "common_start_ns": self.common_start_ns,
            "mps_daemon_count": 1,
            "allow_bounded_oversubscription": (
                self.plan.allow_bounded_oversubscription
            ),
            "allow_bounded_undercommit": self.plan.allow_bounded_undercommit,
            "undercommit_floor_fraction": (
                self.plan.undercommit_floor_fraction
            ),
            "requested_sm_total": sum(
                worker.requested_sm for worker in self.plan.workers
            ),
            "processes_created_after_startup": 0,
            "terminated_pgids": list(dict.fromkeys(self.terminated_pgids)),
            "workers": [
                {
                    "worker_id": worker.plan.worker_id,
                    "client_id": worker.plan.client_id,
                    "pid": worker.process.pid,
                    "pgid": worker.pgid,
                    "requested_sm": worker.plan.requested_sm,
                    "actual_sm": (
                        worker.ready_event.get("actual_sm") if worker.ready_event else None
                    ),
                    "command": list(worker.command),
                    "process_map": os.fspath(worker.process_map) if worker.process_map else None,
                    "ready_event": worker.ready_event,
                    "started_event": worker.started_event,
                    "finished_event": worker.finished_event,
                    "return_code": worker.return_code,
                }
                for worker in self.workers
            ],
        }

    def run(self) -> dict[str, object]:
        if self._has_run:
            raise MPSBaselineError("traditional-MPS controller is one-shot")
        self._has_run = True
        self.plan.result_dir.mkdir(parents=True, exist_ok=False)
        self._event_path.touch()
        self._write_plan()
        success = False
        primary_error: BaseException | None = None
        try:
            self.mps.start()
            self._mps_started = True
            self._emit("mps_started", **self.mps.environment)
            self._sampler = self.sampler_factory(self.plan.result_dir / "resources.csv")
            self._sampler.start()
            for worker in self.plan.workers:
                self._spawn(worker)
            ready = self._wait_events(self.workers, "ready", self.startup_timeout)
            for worker in self.workers:
                self._validate_ready(worker, ready[worker.plan.worker_id])
            self._emit("all_workers_ready", worker_count=len(self.workers))
            self._send_common_start()
            self._wait_finished()
            success = True
        except BaseException as error:
            primary_error = error
            self._error = str(error)
        finally:
            cleanup_errors: list[str] = []
            try:
                self._terminate_owned_workers()
            except BaseException as error:
                cleanup_errors.append(f"worker cleanup failed: {error}")
            if self._sampler is not None:
                try:
                    self._sampler.stop()
                except BaseException as error:
                    cleanup_errors.append(f"resource sampler cleanup failed: {error}")
            if self._mps_started:
                try:
                    self.mps.stop()
                except BaseException as error:
                    cleanup_errors.append(f"MPS cleanup failed: {error}")
            try:
                self.mps.cleanup_owned_root()
            except BaseException as error:
                cleanup_errors.append(f"MPS state cleanup failed: {error}")
            try:
                self._assert_no_residual_workers()
            except BaseException as error:
                cleanup_errors.append(str(error))
            if cleanup_errors:
                success = False
                self._error = self._error or "; ".join(cleanup_errors)
                if primary_error is None:
                    primary_error = MPSBaselineError("; ".join(cleanup_errors))
            summary = self._summary(success)
            (self.plan.result_dir / "summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        if not success:
            if isinstance(primary_error, MPSBaselineError):
                raise primary_error
            raise MPSBaselineError(self._error or "traditional-MPS run failed") from primary_error
        return summary


class _ContextAuditor:
    def __init__(self, library_path: Path) -> None:
        try:
            self.library = ctypes.CDLL(os.fspath(library_path), mode=ctypes.RTLD_GLOBAL)
        except OSError as error:
            raise MPSBaselineError(f"cannot load context audit library: {error}") from error
        self.library.costm_context_checkpoint.argtypes = [
            ctypes.POINTER(ctypes.c_ulonglong),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.library.costm_context_checkpoint.restype = ctypes.c_int

    def checkpoint(self, name: str, requested_sm: int) -> dict[str, object]:
        context = ctypes.c_ulonglong(0)
        actual_sm = ctypes.c_int(-1)
        device = ctypes.c_int(-1)
        pid = ctypes.c_int(-1)
        thread_id = ctypes.c_int(-1)
        error_buffer = ctypes.create_string_buffer(1024)
        status = self.library.costm_context_checkpoint(
            ctypes.byref(context),
            ctypes.byref(actual_sm),
            ctypes.byref(device),
            ctypes.byref(pid),
            ctypes.byref(thread_id),
            error_buffer,
            ctypes.sizeof(error_buffer),
        )
        if status != 0:
            raise MPSBaselineError(
                error_buffer.value.decode("utf-8", errors="replace")
                or f"context checkpoint failed with status {status}"
            )
        return {
            "name": name,
            "monotonic_ns": time.monotonic_ns(),
            "context_handle": f"0x{context.value:x}",
            "requested_sm": requested_sm,
            "actual_sm": actual_sm.value,
            "device": device.value,
            "pid": pid.value,
            "tid": thread_id.value,
        }


def _write_json_line(handle: TextIO, row: Mapping[str, object]) -> None:
    handle.write(json.dumps(dict(row), sort_keys=True) + "\n")
    handle.flush()


def _event_sender(channel: socket.socket, event: str, **payload: object) -> None:
    row = {"event": event, "timestamp_ns": time.monotonic_ns(), **payload}
    channel.sendall((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))


def _base_request(config: Mapping[str, object], checkpoint: Mapping[str, object]) -> dict[str, object]:
    return {
        "case": config["case"],
        "mechanism": "traditional_mps",
        "load": config["load"],
        "repeat": config["repeat"],
        "phase": "phase_a",
        "group": "static",
        "lane": config["lane_id"],
        "client": config["client_id"],
        "role": config["role"],
        "model": config["model"],
        "batch_size": config["batch_size"],
        "arrival_seed": config["seed"],
        "requested_sm": config["requested_sm"],
        "actual_sm": checkpoint["actual_sm"],
        "pid": checkpoint["pid"],
        "context_handle": checkpoint["context_handle"],
    }


def _completed_request(
    base: Mapping[str, object],
    *,
    request_id: str,
    scheduled_ns: int,
    submit_ns: int,
    start_ns: int,
    complete_ns: int,
    warmup: bool,
    status: str = "completed",
) -> dict[str, object]:
    completed = status == "completed"
    return {
        **base,
        "request_id": request_id,
        "scheduled_ns": scheduled_ns,
        "submit_ns": submit_ns,
        "start_ns": start_ns if completed else "",
        "complete_ns": complete_ns if completed else "",
        "admission_delay_ms": (submit_ns - scheduled_ns) / 1e6,
        "queue_wait_ms": (start_ns - scheduled_ns) / 1e6 if completed else "",
        "service_ms": (complete_ns - start_ns) / 1e6 if completed else "",
        "e2e_ms": (complete_ns - scheduled_ns) / 1e6 if completed else "",
        "status": status,
        "warmup": warmup,
    }


def _timed_out_request(
    base: Mapping[str, object],
    *,
    request_id: str,
    scheduled_ns: int,
    submit_ns: int | str,
    start_ns: int | str = "",
    complete_ns: int | str = "",
) -> dict[str, object]:
    admission = (int(submit_ns) - scheduled_ns) / 1e6 if isinstance(submit_ns, int) else ""
    queue_wait = (int(start_ns) - scheduled_ns) / 1e6 if isinstance(start_ns, int) else ""
    service = (
        (int(complete_ns) - int(start_ns)) / 1e6
        if isinstance(start_ns, int) and isinstance(complete_ns, int)
        else ""
    )
    return {
        **base,
        "request_id": request_id,
        "scheduled_ns": scheduled_ns,
        "submit_ns": submit_ns,
        "start_ns": start_ns,
        "complete_ns": complete_ns,
        "admission_delay_ms": admission,
        "queue_wait_ms": queue_wait,
        "service_ms": service,
        "e2e_ms": "",
        "status": "timed_out",
        "warmup": False,
    }


def _resolve_catalog_model(model_name: str, batch_size: int):
    from costm.native.catalog import load_catalog

    matches = tuple(
        spec
        for spec in load_catalog().models
        if spec.architecture == model_name and spec.batch == batch_size
    )
    if len(matches) != 1:
        raise MPSBaselineError(
            f"catalog has no unique model for architecture={model_name!r}, "
            f"batch={batch_size}"
        )
    return matches[0]


def _build_model(model_name: str, batch_size: int, device: str):
    from costm.native.models import ModelWorkload, materialize_workload

    spec = _resolve_catalog_model(model_name, batch_size)
    workload = materialize_workload(spec)
    model = workload.model.to(device)
    model.eval()
    inputs = tuple(
        (name, tensor.to(device=device, non_blocking=False).contiguous())
        for name, tensor in workload.inputs
    )
    return ModelWorkload(spec=spec, model=model, inputs=inputs)


def _output_correctness(spec, output) -> dict[str, object]:
    import torch
    from costm.native.models import normalize_outputs

    normalized = normalize_outputs(spec, output)
    output_evidence: list[dict[str, object]] = []
    all_finite = True
    for name, tensor in normalized:
        output_cpu = tensor.detach().cpu()
        finite = bool(torch.isfinite(output_cpu).all().item())
        all_finite = all_finite and finite
        output_evidence.append(
            {
                "name": name,
                "shape": list(output_cpu.shape),
                "dtype": str(output_cpu.dtype).removeprefix("torch."),
                "finite": finite,
                "checksum": float(output_cpu.double().sum().item()),
                "mean": float(output_cpu.double().mean().item()),
            }
        )
    correctness = {
        "passed": all_finite,
        "finite": all_finite,
        "output_count": len(output_evidence),
        "outputs": output_evidence,
    }
    if len(output_evidence) == 1:
        correctness.update(output_evidence[0])
    return correctness


def _run_inference(workload, *, check_output: bool = False) -> dict[str, object] | None:
    import torch
    from costm.native.models import invoke_model

    with torch.no_grad():
        output = invoke_model(
            workload.model, workload.spec, workload.input_mapping()
        )
        torch.cuda.synchronize()
    correctness = (
        _output_correctness(workload.spec, output) if check_output else None
    )
    del output
    return correctness


def _validate_worker_config(config: Mapping[str, object]) -> None:
    required = {
        "schema_version",
        "case",
        "mechanism",
        "load",
        "repeat",
        "seed",
        "measurement_seconds",
        "drain_seconds",
        "warmup_requests",
        "full_sm",
        "device",
        "worker_id",
        "lane_id",
        "client_id",
        "model",
        "role",
        "batch_size",
        "requested_sm",
        "arrival_manifest",
        "result_dir",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise MPSBaselineError(f"worker config is missing fields: {missing}")
    if config.get("schema_version") != 1 or config.get("mechanism") != "traditional_mps":
        raise MPSBaselineError("worker config has an invalid mechanism or schema")
    if config.get("warmup_requests") != 10:
        raise MPSBaselineError("traditional-MPS worker requires exactly ten warmups")
    if float(config.get("drain_seconds", -1)) != 30.0:
        raise MPSBaselineError("traditional-MPS worker requires a 30-second drain")


def run_mps_worker(config_path: Path, event_fd: int) -> int:
    channel = socket.socket(fileno=event_fd)
    try:
        try:
            raw_config = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(raw_config, Mapping):
                raise MPSBaselineError("worker config must be a JSON object")
            config = dict(raw_config)
            _validate_worker_config(config)
            for name in FORBIDDEN_ORION_ENVIRONMENT:
                if os.environ.get(name):
                    raise MPSBaselineError(f"forbidden Orion environment is set: {name}")

            result_dir = Path(str(config["result_dir"])).resolve(strict=True)
            requests_path = result_dir / f"requests_client_{config['client_id']}.jsonl"
            checkpoints_path = result_dir / "context_checkpoints.jsonl"
            audit_path = Path(os.environ["COSTM_CONTEXT_AUDIT_LIB"]).resolve(strict=True)
            auditor = _ContextAuditor(audit_path)

            import torch

            device = f"cuda:{int(config['device'])}"
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            torch.set_num_threads(1)
            torch.cuda.set_device(device)
            workload = _build_model(
                str(config["model"]), int(config["batch_size"]), device
            )
            arrivals = tuple(
                arrival
                for arrival in read_manifest(Path(str(config["arrival_manifest"])))
                if arrival.client_id == config["client_id"]
            )
            checkpoint = auditor.checkpoint("after_model_build", int(config["requested_sm"]))
            if checkpoint["actual_sm"] != config["requested_sm"]:
                raise MPSBaselineError(
                    f"actual SM {checkpoint['actual_sm']} does not match "
                    f"requested {config['requested_sm']}"
                )
            warmup_base = _base_request(config, checkpoint)
            with requests_path.open("x", encoding="utf-8") as requests_handle, checkpoints_path.open(
                "x", encoding="utf-8"
            ) as checkpoint_handle:
                _write_json_line(checkpoint_handle, checkpoint)
                correctness: dict[str, object] | None = None
                for warmup_index in range(int(config["warmup_requests"])):
                    start_ns = time.monotonic_ns()
                    correctness = _run_inference(
                        workload,
                        check_output=warmup_index == int(config["warmup_requests"]) - 1,
                    )
                    complete_ns = time.monotonic_ns()
                    _write_json_line(
                        requests_handle,
                        _completed_request(
                            warmup_base,
                            request_id=f"warmup-client{config['client_id']}-request{warmup_index:06d}",
                            scheduled_ns=start_ns,
                            submit_ns=start_ns,
                            start_ns=start_ns,
                            complete_ns=complete_ns,
                            warmup=True,
                        ),
                    )
                ready_checkpoint = auditor.checkpoint(
                    "after_warmup", int(config["requested_sm"])
                )
                _write_json_line(checkpoint_handle, ready_checkpoint)
                if ready_checkpoint["actual_sm"] != config["requested_sm"]:
                    raise MPSBaselineError(
                        f"actual SM {ready_checkpoint['actual_sm']} changed after warmup"
                    )
                if ready_checkpoint["context_handle"] != checkpoint["context_handle"]:
                    raise MPSBaselineError("CUDA context changed during warmup")
                if not isinstance(correctness, Mapping) or correctness.get("passed") is not True:
                    raise MPSBaselineError("model correctness check failed during warmup")
                base = _base_request(config, ready_checkpoint)
                no_orion = not any(os.environ.get(name) for name in FORBIDDEN_ORION_ENVIRONMENT)
                _event_sender(
                    channel,
                    "ready",
                    client_id=config["client_id"],
                    pid=os.getpid(),
                    requested_sm=config["requested_sm"],
                    actual_sm=ready_checkpoint["actual_sm"],
                    warmup_requests=config["warmup_requests"],
                    model_count=1,
                    no_orion_preload=no_orion,
                    correctness=correctness,
                    checkpoint=ready_checkpoint,
                )

                command_line = channel.makefile("r", encoding="utf-8").readline()
                if not command_line:
                    raise MPSBaselineError("controller closed before the common start")
                command = json.loads(command_line)
                if not isinstance(command, Mapping) or command.get("cmd") != "start":
                    raise MPSBaselineError("worker received an invalid start command")
                common_start_ns = int(command["start_ns"])
                _event_sender(
                    channel,
                    "started",
                    client_id=config["client_id"],
                    start_ns=common_start_ns,
                )

                measurement_end_ns = common_start_ns + int(
                    float(config["measurement_seconds"]) * 1e9
                )
                drain_deadline_ns = measurement_end_ns + int(
                    float(config["drain_seconds"]) * 1e9
                )
                submitted: queue.Queue[tuple[object, int, int]] = queue.Queue()
                producer_done = threading.Event()

                def produce_arrivals() -> None:
                    try:
                        for arrival in arrivals:
                            scheduled_ns = common_start_ns + int(arrival.offset_seconds * 1e9)
                            wait_ns = scheduled_ns - time.monotonic_ns()
                            if wait_ns > 0:
                                time.sleep(wait_ns / 1e9)
                            submitted.put((arrival, scheduled_ns, time.monotonic_ns()))
                    finally:
                        producer_done.set()

                producer = threading.Thread(
                    target=produce_arrivals,
                    name=f"mps-arrivals-client{config['client_id']}",
                    daemon=False,
                )
                producer.start()
                recorded: set[str] = set()
                completed_count = 0
                timed_out_count = 0
                while not producer_done.is_set() or not submitted.empty():
                    remaining_seconds = (drain_deadline_ns - time.monotonic_ns()) / 1e9
                    if remaining_seconds <= 0:
                        break
                    try:
                        arrival, scheduled_ns, submit_ns = submitted.get(
                            timeout=min(remaining_seconds, 0.05)
                        )
                    except queue.Empty:
                        continue
                    request_id = str(arrival.request_id)
                    start_ns = time.monotonic_ns()
                    if start_ns >= drain_deadline_ns:
                        row = _timed_out_request(
                            base,
                            request_id=request_id,
                            scheduled_ns=scheduled_ns,
                            submit_ns=submit_ns,
                        )
                        timed_out_count += 1
                    else:
                        _run_inference(workload)
                        complete_ns = time.monotonic_ns()
                        if complete_ns <= drain_deadline_ns:
                            row = _completed_request(
                                base,
                                request_id=request_id,
                                scheduled_ns=scheduled_ns,
                                submit_ns=submit_ns,
                                start_ns=start_ns,
                                complete_ns=complete_ns,
                                warmup=False,
                            )
                            completed_count += 1
                        else:
                            row = _timed_out_request(
                                base,
                                request_id=request_id,
                                scheduled_ns=scheduled_ns,
                                submit_ns=submit_ns,
                                start_ns=start_ns,
                                complete_ns=complete_ns,
                            )
                            timed_out_count += 1
                    _write_json_line(requests_handle, row)
                    recorded.add(request_id)

                producer.join(timeout=max(0.0, float(config["drain_seconds"])))
                while not submitted.empty():
                    arrival, scheduled_ns, submit_ns = submitted.get_nowait()
                    if arrival.request_id not in recorded:
                        _write_json_line(
                            requests_handle,
                            _timed_out_request(
                                base,
                                request_id=arrival.request_id,
                                scheduled_ns=scheduled_ns,
                                submit_ns=submit_ns,
                            ),
                        )
                        recorded.add(arrival.request_id)
                        timed_out_count += 1
                for arrival in arrivals:
                    if arrival.request_id in recorded:
                        continue
                    scheduled_ns = common_start_ns + int(arrival.offset_seconds * 1e9)
                    _write_json_line(
                        requests_handle,
                        _timed_out_request(
                            base,
                            request_id=arrival.request_id,
                            scheduled_ns=scheduled_ns,
                            submit_ns="",
                        ),
                    )
                    recorded.add(arrival.request_id)
                    timed_out_count += 1

                final_checkpoint = auditor.checkpoint(
                    "after_measurement", int(config["requested_sm"])
                )
                _write_json_line(checkpoint_handle, final_checkpoint)
                if final_checkpoint["actual_sm"] != config["requested_sm"]:
                    raise MPSBaselineError("effective SM quota changed during measurement")
                if final_checkpoint["context_handle"] != ready_checkpoint["context_handle"]:
                    raise MPSBaselineError("CUDA context changed during measurement")
                if len(recorded) != len(arrivals):
                    raise MPSBaselineError("offered requests did not reconcile")
                worker_summary = {
                    "client_id": config["client_id"],
                    "offered": len(arrivals),
                    "completed": completed_count,
                    "timed_out": timed_out_count,
                    "requested_sm": config["requested_sm"],
                    "actual_sm": final_checkpoint["actual_sm"],
                    "common_start_ns": common_start_ns,
                    "measurement_end_ns": measurement_end_ns,
                    "drain_deadline_ns": drain_deadline_ns,
                    "request_schema": list(REQUEST_FIELDS),
                }
                (result_dir / "worker_summary.json").write_text(
                    json.dumps(worker_summary, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                _event_sender(
                    channel,
                    "finished",
                    client_id=config["client_id"],
                    offered=len(arrivals),
                    completed=completed_count,
                    timed_out=timed_out_count,
                    checkpoint=final_checkpoint,
                )
            return 0
        except BaseException as error:
            try:
                _event_sender(channel, "error", error=str(error))
            except BaseException:
                pass
            return 2
    finally:
        channel.close()


def _write_combined_requests(plan: MPSBaselinePlan) -> None:
    output = plan.result_dir / "request_latency.csv"
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUEST_FIELDS)
        writer.writeheader()
        for worker in plan.workers:
            source = worker.result_dir / f"requests_client_{worker.client_id}.jsonl"
            for line in source.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                writer.writerow({field: row.get(field, "") for field in REQUEST_FIELDS})


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    run_parser.add_argument("--arrival-manifest", type=Path, required=True)
    run_parser.add_argument("--load", required=True)
    run_parser.add_argument("--repeat", type=int, required=True)
    run_parser.add_argument("--result-dir", type=Path, required=True)
    run_parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    run_parser.add_argument("--device", type=int, default=0)
    run_parser.add_argument("--full-sm", type=int, default=80)
    run_parser.add_argument("--startup-timeout", type=float, default=600.0)
    run_parser.add_argument("--finish-timeout", type=float)
    worker_parser = subparsers.add_parser("worker")
    worker_parser.add_argument("--worker-config", type=Path, required=True)
    worker_parser.add_argument("--event-fd", type=int, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "worker":
        return run_mps_worker(args.worker_config, args.event_fd)
    costm_root = Path(__file__).resolve().parents[2]
    matrix = args.matrix if args.matrix.is_absolute() else costm_root / args.matrix
    previous_handlers: dict[int, object] = {}

    def terminate(signum: int, _frame: object) -> None:
        raise MPSBaselineError(f"traditional-MPS controller received signal {signum}")

    for signum in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[signum] = signal.signal(signum, terminate)
    try:
        plan = build_mps_plan(
            matrix,
            arrival_manifest=args.arrival_manifest,
            load=args.load,
            repeat=args.repeat,
            result_dir=args.result_dir,
            full_sm=args.full_sm,
            device=args.device,
        )
        summary = MPSBaselineController(
            plan,
            python_executable=args.python,
            startup_timeout=args.startup_timeout,
            finish_timeout=args.finish_timeout,
        ).run()
        _write_combined_requests(plan)
        print(json.dumps(summary, sort_keys=True))
        return 0
    except (MPSBaselineError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
