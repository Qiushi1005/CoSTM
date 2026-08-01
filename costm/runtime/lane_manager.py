"""Prebuilt physical-lane manager for one-shot Orion worker processes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import selectors
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Callable, Mapping, Protocol, Sequence, TextIO

from costm.experiments.resources import ResourceSampler, create_resource_provider
from .lane_worker import prepare_lane_environment
from .orion_launcher import DEFAULT_PYTHON


DEFAULT_PAIR_CONFIG = Path(
    "experiments/runtime/configs/v100_pair_resnet50_mobilenetv2_40.json"
)
CASE_NAMES = (
    "static40",
    "dual24_56",
    "switch24_56_to_56_24",
    "triad24_24_32_to_40_16_24",
)


class LaneManagerError(RuntimeError):
    """Raised when a prebuilt lane or phase violates the runtime contract."""


class ManagedResourceSampler(Protocol):
    output_path: Path

    def start(self) -> None: ...

    def stop(self) -> None: ...


@dataclass(frozen=True)
class WorkerSpec:
    worker_id: str
    phase: str
    lane_id: str
    requested_sm: int
    config_path: Path
    request_count: int
    expected_clients: int = 2
    extra_environment: tuple[tuple[str, str], ...] = ()

    def validate(self, full_sm: int) -> None:
        if not self.worker_id or not self.phase or not self.lane_id:
            raise LaneManagerError("worker id, phase, and lane id must be non-empty")
        if self.requested_sm <= 0 or self.requested_sm > full_sm:
            raise LaneManagerError(
                f"worker {self.worker_id} has invalid requested SM count"
            )
        if self.request_count <= 0:
            raise LaneManagerError(
                f"worker {self.worker_id} requires a finite positive request count"
            )
        if self.expected_clients <= 0:
            raise LaneManagerError(
                f"worker {self.worker_id} requires at least one expected client"
            )
        if not self.config_path.is_file():
            raise LaneManagerError(
                f"worker {self.worker_id} config does not exist: {self.config_path}"
            )


@dataclass(frozen=True)
class RuntimeCase:
    name: str
    phases: tuple[tuple[WorkerSpec, ...], ...]
    continuous: bool = False
    phase_seconds: float | None = None

    def unique_workers(self) -> tuple[WorkerSpec, ...]:
        workers: dict[str, WorkerSpec] = {}
        for phase in self.phases:
            for worker in phase:
                workers.setdefault(worker.worker_id, worker)
        return tuple(workers.values())

    def validate(self, full_sm: int) -> None:
        if not self.name or not self.phases or any(not phase for phase in self.phases):
            raise LaneManagerError("runtime case must have a name and non-empty phases")
        if self.continuous:
            if self.phase_seconds is None or self.phase_seconds <= 0:
                raise LaneManagerError("continuous runtime case requires phase_seconds")
        elif self.phase_seconds is not None:
            raise LaneManagerError("one-shot runtime case cannot set phase_seconds")
        workers_by_id: dict[str, WorkerSpec] = {}
        lane_ids: dict[str, str] = {}
        phase_names: set[str] = set()
        for phase in self.phases:
            phase_name = phase[0].phase
            if phase_name in phase_names:
                raise LaneManagerError(f"duplicate phase id: {phase_name}")
            phase_names.add(phase_name)
            if any(worker.phase != phase_name for worker in phase):
                raise LaneManagerError("a phase contains workers with different phase ids")
            if sum(worker.requested_sm for worker in phase) > full_sm:
                raise LaneManagerError(f"phase {phase_name} exceeds {full_sm} physical SMs")
            for worker in phase:
                worker.validate(full_sm)
                existing = workers_by_id.get(worker.worker_id)
                if existing is not None:
                    if not self.continuous:
                        raise LaneManagerError(f"duplicate worker id: {worker.worker_id}")
                    identity = (
                        worker.lane_id,
                        worker.requested_sm,
                        worker.config_path,
                        worker.expected_clients,
                        worker.extra_environment,
                    )
                    existing_identity = (
                        existing.lane_id,
                        existing.requested_sm,
                        existing.config_path,
                        existing.expected_clients,
                        existing.extra_environment,
                    )
                    if identity != existing_identity:
                        raise LaneManagerError(
                            f"continuous worker identity changes across phases: {worker.worker_id}"
                        )
                else:
                    owner = lane_ids.get(worker.lane_id)
                    if owner is not None and owner != worker.worker_id:
                        raise LaneManagerError(
                            f"duplicate prebuilt lane id: {worker.lane_id}"
                        )
                    workers_by_id[worker.worker_id] = worker
                    lane_ids[worker.lane_id] = worker.worker_id


def _load_orion_config(config_path: Path) -> tuple[Path, tuple[int, ...], int]:
    resolved = config_path.expanduser().resolve(strict=True)
    try:
        document = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LaneManagerError(f"invalid Orion config {resolved}: {error}") from error
    clients = document.get("clients") if isinstance(document, Mapping) else None
    if document.get("algo") != "orion":
        raise LaneManagerError("every physical lane must use an Orion config")
    if not isinstance(clients, list) or not clients:
        raise LaneManagerError("every physical lane requires at least one client")
    if not all(isinstance(client, Mapping) for client in clients):
        raise LaneManagerError("Orion clients must be objects")
    expected_roles = ["BE"] * (len(clients) - 1) + ["HP"]
    actual_roles = [client.get("role") for client in clients]
    if actual_roles != expected_roles:
        raise LaneManagerError(
            f"Orion roles must be HP-last and ordered {expected_roles}"
        )
    client_ids = [client.get("client_id") for client in clients]
    if client_ids != list(range(len(clients))):
        raise LaneManagerError("Orion client ids must be contiguous and ordered")
    num_iters = document.get("num_iters")
    if not isinstance(num_iters, int) or num_iters <= 10:
        raise LaneManagerError("Orion config must include finite post-warmup requests")
    return resolved, tuple(num_iters - 10 for _ in clients), len(clients)


def build_runtime_case(name: str, pair_config: Path) -> RuntimeCase:
    """Create one of the physical matrices; every lane contains N-way Orion."""

    config, measured_request_counts, client_count = _load_orion_config(pair_config)
    request_count = max(measured_request_counts)
    matrix: dict[str, tuple[tuple[int, ...], ...]] = {
        "static40": ((40,),),
        "dual24_56": ((24, 56),),
        "switch24_56_to_56_24": ((24, 56), (56, 24)),
        "triad24_24_32_to_40_16_24": ((24, 24, 32), (40, 16, 24)),
    }
    try:
        phase_sms = matrix[name]
    except KeyError as error:
        raise LaneManagerError(f"unknown physical case: {name}") from error
    phases: list[tuple[WorkerSpec, ...]] = []
    for phase_index, requested_sms in enumerate(phase_sms):
        phase_name = f"phase_{chr(ord('a') + phase_index)}"
        phases.append(
            tuple(
                WorkerSpec(
                    worker_id=f"{phase_name}_lane{lane_index}_sm{requested_sm}",
                    phase=phase_name,
                    lane_id=f"{name}_{phase_name}_lane{lane_index}_sm{requested_sm}",
                    requested_sm=requested_sm,
                    config_path=config,
                    request_count=request_count,
                    expected_clients=client_count,
                )
                for lane_index, requested_sm in enumerate(requested_sms)
            )
        )
    case = RuntimeCase(name=name, phases=tuple(phases))
    case.validate(80)
    return case


def load_runtime_case(path: Path, *, full_sm: int = 80) -> RuntimeCase:
    """Load a generated physical-lane case without hard-coded phase layouts."""

    selected = path.expanduser().resolve(strict=True)
    try:
        document = json.loads(selected.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LaneManagerError(f"invalid runtime case {selected}: {error}") from error
    if not isinstance(document, Mapping):
        raise LaneManagerError("runtime case must be an object")
    schema_version = document.get("schema_version")
    expected_fields = {"schema_version", "name", "phases"}
    if schema_version == 2:
        expected_fields |= {"mode", "phase_seconds"}
    if set(document) != expected_fields or schema_version not in {1, 2}:
        raise LaneManagerError("runtime case has invalid schema or fields")
    continuous = schema_version == 2
    if continuous and document.get("mode") != "continuous":
        raise LaneManagerError("runtime case schema 2 requires continuous mode")
    name = document.get("name")
    raw_phases = document.get("phases")
    if not isinstance(name, str) or not name or not isinstance(raw_phases, list):
        raise LaneManagerError("runtime case name/phases are invalid")
    phases: list[tuple[WorkerSpec, ...]] = []
    required_fields = {
        "worker_id",
        "phase",
        "lane_id",
        "requested_sm",
        "config_path",
        "request_count",
        "expected_clients",
    }
    for phase_index, raw_phase in enumerate(raw_phases):
        if not isinstance(raw_phase, list) or not raw_phase:
            raise LaneManagerError(f"runtime phase {phase_index} must be non-empty")
        workers: list[WorkerSpec] = []
        for worker_index, raw_worker in enumerate(raw_phase):
            if not isinstance(raw_worker, Mapping):
                raise LaneManagerError(
                    f"runtime worker {phase_index}:{worker_index} must be an object"
                )
            if not required_fields.issubset(raw_worker) or set(raw_worker).difference(
                required_fields | {"extra_environment"}
            ):
                raise LaneManagerError(
                    f"runtime worker {phase_index}:{worker_index} has invalid fields"
                )
            config_value = raw_worker["config_path"]
            if not isinstance(config_value, str) or not config_value:
                raise LaneManagerError("runtime worker config_path must be a path string")
            config_path = Path(config_value).expanduser()
            if not config_path.is_absolute():
                config_path = selected.parent / config_path
            extra = raw_worker.get("extra_environment", {})
            if not isinstance(extra, Mapping) or not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in extra.items()
            ):
                raise LaneManagerError("runtime worker extra_environment must map strings")
            workers.append(
                WorkerSpec(
                    worker_id=str(raw_worker["worker_id"]),
                    phase=str(raw_worker["phase"]),
                    lane_id=str(raw_worker["lane_id"]),
                    requested_sm=raw_worker["requested_sm"],
                    config_path=config_path.resolve(strict=True),
                    request_count=raw_worker["request_count"],
                    expected_clients=raw_worker["expected_clients"],
                    extra_environment=tuple(sorted(extra.items())),
                )
            )
        phases.append(tuple(workers))
    phase_seconds = document.get("phase_seconds") if continuous else None
    if continuous and (
        isinstance(phase_seconds, bool)
        or not isinstance(phase_seconds, (int, float))
        or phase_seconds <= 0
    ):
        raise LaneManagerError("continuous phase_seconds must be positive")
    case = RuntimeCase(
        name=name,
        phases=tuple(phases),
        continuous=continuous,
        phase_seconds=float(phase_seconds) if continuous else None,
    )
    case.validate(full_sm)
    return case


def orion_worker_command(
    spec: WorkerSpec, result_dir: Path, python_executable: Path
) -> tuple[str, ...]:
    return (
        os.fspath(python_executable),
        "-m",
        "costm.runtime.orion_launcher",
        "--config",
        os.fspath(spec.config_path),
        "--result-dir",
        os.fspath(result_dir),
        "--expected-sm",
        str(spec.requested_sm),
        "run",
    )


class IsolatedMPS:
    """MPS daemon reachable only through this run's private pipe directory."""

    CONTROL_TIMEOUT_SECONDS = 15.0

    def __init__(self, root: Path, evidence_dir: Path) -> None:
        self.root = root.resolve(strict=False)
        self.evidence_dir = evidence_dir.resolve(strict=False)
        self.pipe_dir = self.root / "pipe"
        self.log_dir = self.root / "log"
        self._started = False

    @property
    def environment(self) -> dict[str, str]:
        return {
            "CUDA_MPS_PIPE_DIRECTORY": os.fspath(self.pipe_dir),
            "CUDA_MPS_LOG_DIRECTORY": os.fspath(self.log_dir),
        }

    def start(self) -> None:
        if self.root.parent != Path("/tmp") or not self.root.name.startswith(
            f"costm_mps_{os.getpid()}_"
        ):
            raise LaneManagerError(f"unsafe isolated MPS root: {self.root}")
        self.root.mkdir(parents=False, exist_ok=False)
        self.pipe_dir.mkdir(parents=True, exist_ok=False)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        environment = dict(os.environ)
        environment.update(self.environment)
        try:
            completed = self._run_control(
                ["nvidia-cuda-mps-control", "-d"], environment=environment
            )
            self._write_command_evidence(
                "start", completed.stdout or "", completed.stderr or ""
            )
            if completed.returncode != 0:
                raise LaneManagerError(
                    f"isolated MPS startup failed with code {completed.returncode}"
                )
        except subprocess.TimeoutExpired as error:
            self._write_command_evidence(
                "start",
                self._timeout_output(error.stdout),
                self._timeout_stderr(error),
            )
            self._cleanup_failed_start(environment)
            raise LaneManagerError(
                "isolated MPS startup timed out after "
                f"{self.CONTROL_TIMEOUT_SECONDS:g} seconds"
            ) from error
        except Exception:
            self._cleanup_failed_start(environment)
            raise
        self._started = True

    def stop(self) -> None:
        if not self._started:
            return
        environment = dict(os.environ)
        environment.update(self.environment)
        failure: LaneManagerError | None = None
        try:
            completed = self._run_control(
                ["nvidia-cuda-mps-control"],
                environment=environment,
                input_text="quit\n",
            )
            self._write_command_evidence(
                "stop", completed.stdout or "", completed.stderr or ""
            )
            if completed.returncode != 0:
                failure = LaneManagerError(
                    f"isolated MPS shutdown failed with code {completed.returncode}"
                )
        except subprocess.TimeoutExpired as error:
            self._write_command_evidence(
                "stop",
                self._timeout_output(error.stdout),
                self._timeout_stderr(error),
            )
            failure = LaneManagerError(
                "isolated MPS shutdown timed out after "
                f"{self.CONTROL_TIMEOUT_SECONDS:g} seconds"
            )
        except OSError as error:
            self._write_command_evidence("stop", "", f"{error}\n")
            failure = LaneManagerError(f"isolated MPS shutdown failed: {error}")
        finally:
            self._started = False
            self._archive_evidence()
        if failure is not None:
            raise failure

    def _run_control(
        self,
        command: Sequence[str],
        *,
        environment: Mapping[str, str],
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            input=input_text,
            env=environment,
            text=True,
            capture_output=True,
            check=False,
            timeout=self.CONTROL_TIMEOUT_SECONDS,
        )

    def _write_command_evidence(self, action: str, stdout: str, stderr: str) -> None:
        (self.root / f"{action}.stdout.txt").write_text(stdout, encoding="utf-8")
        (self.root / f"{action}.stderr.txt").write_text(stderr, encoding="utf-8")

    @staticmethod
    def _timeout_output(output: str | bytes | None) -> str:
        if isinstance(output, bytes):
            return output.decode(errors="replace")
        return output or ""

    def _timeout_stderr(self, error: subprocess.TimeoutExpired) -> str:
        stderr = self._timeout_output(error.stderr)
        if stderr and not stderr.endswith("\n"):
            stderr += "\n"
        return (
            stderr
            + "nvidia-cuda-mps-control timed out after "
            + f"{self.CONTROL_TIMEOUT_SECONDS:g} seconds\n"
        )

    def _cleanup_failed_start(self, environment: Mapping[str, str]) -> None:
        try:
            completed = self._run_control(
                ["nvidia-cuda-mps-control"],
                environment=environment,
                input_text="quit\n",
            )
            self._write_command_evidence(
                "stop", completed.stdout or "", completed.stderr or ""
            )
        except subprocess.TimeoutExpired as error:
            self._write_command_evidence(
                "stop",
                self._timeout_output(error.stdout),
                self._timeout_stderr(error),
            )
        except OSError as error:
            self._write_command_evidence("stop", "", f"{error}\n")
        finally:
            self._started = False
            try:
                self._archive_evidence()
            finally:
                self.cleanup_owned_root()

    def _archive_evidence(self) -> None:
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        for name in (
            "start.stdout.txt",
            "start.stderr.txt",
            "stop.stdout.txt",
            "stop.stderr.txt",
        ):
            source = self.root / name
            if source.is_file():
                shutil.copy2(source, self.evidence_dir / name)
        if self.log_dir.is_dir():
            shutil.copytree(
                self.log_dir,
                self.evidence_dir / "log",
                dirs_exist_ok=True,
            )
        (self.evidence_dir / "mps_paths.json").write_text(
            json.dumps(
                {
                    "log_directory": os.fspath(self.log_dir),
                    "pipe_directory": os.fspath(self.pipe_dir),
                    "temporary_root": os.fspath(self.root),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    def cleanup_owned_root(self) -> None:
        if self.root.parent != Path("/tmp") or not self.root.name.startswith(
            f"costm_mps_{os.getpid()}_"
        ):
            raise LaneManagerError(f"refusing to remove unowned MPS root: {self.root}")
        shutil.rmtree(self.root, ignore_errors=True)


@dataclass
class _ManagedWorker:
    spec: WorkerSpec
    result_dir: Path
    command: tuple[str, ...]
    process: subprocess.Popen[bytes]
    pgid: int
    control: socket.socket
    stdout_handle: TextIO
    stderr_handle: TextIO
    receive_buffer: bytearray = field(default_factory=bytearray)
    events: list[dict[str, object]] = field(default_factory=list)
    channel_closed: bool = False
    activation_count: int = 0
    activation_issued_ns: int | None = None
    activation_ack_ns: int | None = None
    activation_route_us: float | None = None
    activation_history: list[dict[str, object]] = field(default_factory=list)
    ready_pid: int | None = None
    ready_checkpoint: dict[str, object] | None = None
    process_map_path: Path | None = None
    request_namespace: str = ""
    return_code: int | None = None
    finalized: bool = False


CommandBuilder = Callable[[WorkerSpec, Path, Path], tuple[str, ...]]


class LaneManager:
    def __init__(
        self,
        case: RuntimeCase,
        result_dir: Path,
        *,
        costm_root: Path | None = None,
        python_executable: Path = DEFAULT_PYTHON,
        full_sm: int = 80,
        device: int = 0,
        startup_timeout: float = 300,
        phase_timeout: float = 300,
        termination_timeout: float = 10,
        command_builder: CommandBuilder = orion_worker_command,
        mps: IsolatedMPS | None = None,
        resource_sampler: ManagedResourceSampler | None = None,
    ) -> None:
        self.case = case
        self.result_dir = result_dir.expanduser().resolve(strict=False)
        self.costm_root = (
            costm_root or Path(__file__).resolve().parents[2]
        ).expanduser().resolve(strict=True)
        self.python_executable = python_executable.expanduser().absolute()
        self.full_sm = full_sm
        self.device = device
        self.startup_timeout = startup_timeout
        self.phase_timeout = phase_timeout
        self.termination_timeout = termination_timeout
        self.command_builder = command_builder
        self.mps = mps or IsolatedMPS(
            Path("/tmp")
            / f"costm_mps_{os.getpid()}_{secrets.token_hex(6)}",
            self.result_dir / "mps_evidence",
        )
        self.resource_sampler = resource_sampler
        self._resource_sampler_started = False
        self._resource_sampler_stopped = False
        self._resource_sampler_error: str | None = None
        self.workers: list[_ManagedWorker] = []
        self.terminated_pgids: list[int] = []
        self._has_run = False
        self._startup_complete = False
        self._mps_started = False
        self._event_path = self.result_dir / "manager_events.jsonl"
        self._error: str | None = None
        self.case.validate(full_sm)
        for timeout_name, timeout in (
            ("startup_timeout", startup_timeout),
            ("phase_timeout", phase_timeout),
            ("termination_timeout", termination_timeout),
        ):
            if timeout <= 0:
                raise LaneManagerError(f"{timeout_name} must be positive")

    def _emit(self, event: str, **payload: object) -> None:
        row = {"event": event, "timestamp_ns": time.monotonic_ns(), **payload}
        with self._event_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    def _write_case(self) -> None:
        document = {
            "case": self.case.name,
            "mode": "continuous" if self.case.continuous else "one_shot",
            "phase_seconds": self.case.phase_seconds,
            "device": self.device,
            "full_sm": self.full_sm,
            "phases": [
                [
                    {
                        "config": os.fspath(worker.config_path),
                        "expected_clients": worker.expected_clients,
                        "lane_id": worker.lane_id,
                        "phase": worker.phase,
                        "request_count": worker.request_count,
                        "requested_sm": worker.requested_sm,
                        "worker_id": worker.worker_id,
                    }
                    for worker in phase
                ]
                for phase in self.case.phases
            ],
        }
        (self.result_dir / "case.json").write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def _mps_environment(self) -> dict[str, str]:
        return {
            "CUDA_MPS_PIPE_DIRECTORY": os.fspath(self.mps.pipe_dir),
            "CUDA_MPS_LOG_DIRECTORY": os.fspath(self.mps.log_dir),
        }

    def _spawn(self, spec: WorkerSpec) -> _ManagedWorker:
        if self._startup_complete:
            raise LaneManagerError("post-start worker creation is prohibited")
        worker_dir = self.result_dir / "workers" / spec.worker_id
        worker_dir.mkdir(parents=True, exist_ok=False)
        manager_socket, child_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        command = self.command_builder(spec, worker_dir, self.python_executable)
        environment = prepare_lane_environment(
            os.environ,
            lane_id=spec.lane_id,
            requested_sm=spec.requested_sm,
            full_sm=self.full_sm,
            device=self.device,
        )
        environment.update(self._mps_environment())
        environment.update(dict(spec.extra_environment))
        environment.update(
            {
                "COSTM_CONTROL_FD": str(child_socket.fileno()),
                "COSTM_CONTEXT_AUDIT_LIB": os.fspath(
                    self.costm_root
                    / "build"
                    / "orion_runtime"
                    / "lib"
                    / "context_audit.so"
                ),
                "COSTM_WORKER_RESULT_DIR": os.fspath(worker_dir),
                "PYTHONPATH": os.pathsep.join(
                    item
                    for item in (
                        os.fspath(self.costm_root),
                        environment.get("PYTHONPATH", ""),
                    )
                    if item
                ),
            }
        )
        stdout_handle = (worker_dir / "stdout.txt").open("w", encoding="utf-8")
        stderr_handle = (worker_dir / "stderr.txt").open("w", encoding="utf-8")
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
        except Exception:
            manager_socket.close()
            child_socket.close()
            stdout_handle.close()
            stderr_handle.close()
            raise
        child_socket.close()
        manager_socket.setblocking(False)
        managed = _ManagedWorker(
            spec=spec,
            result_dir=worker_dir,
            command=command,
            process=process,
            pgid=process.pid,
            control=manager_socket,
            stdout_handle=stdout_handle,
            stderr_handle=stderr_handle,
        )
        self.workers.append(managed)
        self._emit(
            "worker_spawned",
            worker_id=spec.worker_id,
            phase=spec.phase,
            pid=process.pid,
            pgid=managed.pgid,
            requested_sm=spec.requested_sm,
        )
        return managed

    def _read_worker(self, worker: _ManagedWorker) -> None:
        while True:
            try:
                data = worker.control.recv(65536)
            except BlockingIOError:
                break
            if not data:
                worker.channel_closed = True
                break
            worker.receive_buffer.extend(data)
        while b"\n" in worker.receive_buffer:
            raw, _, remainder = worker.receive_buffer.partition(b"\n")
            worker.receive_buffer = bytearray(remainder)
            try:
                row = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise LaneManagerError(
                    f"worker {worker.spec.worker_id} sent invalid control JSON: {error}"
                ) from error
            if not isinstance(row, dict):
                raise LaneManagerError(
                    f"worker {worker.spec.worker_id} sent a non-object event"
                )
            received_ns = time.monotonic_ns()
            row["_manager_received_ns"] = received_ns
            worker.events.append(row)
            self._emit(
                "worker_event",
                worker_id=worker.spec.worker_id,
                worker_event=row,
            )

    def _take_expected_event(
        self, worker: _ManagedWorker, expected: str
    ) -> dict[str, object] | None:
        if not worker.events:
            return None
        event = worker.events.pop(0)
        name = event.get("event")
        if name == "error":
            raise LaneManagerError(
                f"worker {worker.spec.worker_id} reported error: {event.get('error')}"
            )
        if name != expected:
            raise LaneManagerError(
                f"worker {worker.spec.worker_id} sent {name!r}; expected {expected!r}"
            )
        return event

    def _validate_ready(
        self, worker: _ManagedWorker, event: Mapping[str, object]
    ) -> None:
        checkpoint = event.get("checkpoint")
        if not isinstance(checkpoint, Mapping):
            raise LaneManagerError(
                f"worker {worker.spec.worker_id} ready has no checkpoint"
            )
        if checkpoint.get("name") != "after_warmup":
            raise LaneManagerError(
                f"worker {worker.spec.worker_id} did not ready after_warmup"
            )
        if checkpoint.get("actual_sm") != worker.spec.requested_sm:
            raise LaneManagerError(
                f"worker {worker.spec.worker_id} actual SM does not match request"
            )
        if event.get("num_clients") != worker.spec.expected_clients:
            raise LaneManagerError(
                f"worker {worker.spec.worker_id} reported {event.get('num_clients')} "
                f"clients; expected {worker.spec.expected_clients}"
            )
        pid = checkpoint.get("pid", event.get("pid"))
        if not isinstance(pid, int) or pid <= 0:
            raise LaneManagerError(f"worker {worker.spec.worker_id} ready pid is invalid")
        worker.ready_pid = pid
        worker.ready_checkpoint = dict(checkpoint)

    def _capture_process_map(self, worker: _ManagedWorker) -> None:
        if worker.ready_pid is None:
            raise LaneManagerError(
                f"worker {worker.spec.worker_id} has no ready process identity"
            )
        source = Path("/proc") / str(worker.ready_pid) / "maps"
        try:
            maps = source.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            raise LaneManagerError(
                f"cannot capture process map for {worker.spec.worker_id}: {error}"
            ) from error
        if not maps.strip():
            raise LaneManagerError(
                f"process map for {worker.spec.worker_id} is empty"
            )
        process_maps = self.result_dir / "process_maps"
        process_maps.mkdir(parents=True, exist_ok=True)
        destination = process_maps / f"{worker.spec.worker_id}.pid-{worker.ready_pid}.maps"
        destination.write_text(maps, encoding="utf-8")
        worker.process_map_path = destination

    def _wait_events(
        self, workers: Sequence[_ManagedWorker], expected: str, timeout: float
    ) -> dict[str, dict[str, object]]:
        pending = {worker.spec.worker_id: worker for worker in workers}
        results: dict[str, dict[str, object]] = {}
        deadline = time.monotonic() + timeout
        selector = selectors.DefaultSelector()
        try:
            for worker in workers:
                selector.register(worker.control, selectors.EVENT_READ, worker)
            while pending:
                for worker_id, worker in tuple(pending.items()):
                    event = self._take_expected_event(worker, expected)
                    if event is not None:
                        results[worker_id] = event
                        del pending[worker_id]
                        continue
                    return_code = worker.process.poll()
                    if worker.channel_closed or return_code is not None:
                        self._read_worker(worker)
                        event = self._take_expected_event(worker, expected)
                        if event is not None:
                            results[worker_id] = event
                            del pending[worker_id]
                            continue
                        raise LaneManagerError(
                            f"worker {worker_id} exited before {expected} "
                            f"with code {return_code}"
                        )
                if not pending:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    ids = ",".join(sorted(pending))
                    raise LaneManagerError(
                        f"timeout waiting for {expected} from workers: {ids}"
                    )
                for key, _ in selector.select(min(remaining, 0.1)):
                    self._read_worker(key.data)
        finally:
            selector.close()
        return results

    def _wait_startup(self) -> None:
        ready_events = self._wait_events(self.workers, "ready", self.startup_timeout)
        for worker in self.workers:
            self._validate_ready(worker, ready_events[worker.spec.worker_id])
            self._capture_process_map(worker)
            self._emit(
                "worker_ready",
                worker_id=worker.spec.worker_id,
                phase=worker.spec.phase,
                ready_pid=worker.ready_pid,
                requested_sm=worker.spec.requested_sm,
            )
        self._startup_complete = True
        self._emit("startup_complete", worker_count=len(self.workers))

    def _activate_phase(self, phase: Sequence[WorkerSpec]) -> list[_ManagedWorker]:
        return self._activate_phase_at(phase, phase_index=0, epoch_ns=None)

    def _activate_phase_at(
        self,
        phase: Sequence[WorkerSpec],
        *,
        phase_index: int,
        epoch_ns: int | None,
    ) -> list[_ManagedWorker]:
        workers_by_id = {worker.spec.worker_id: worker for worker in self.workers}
        active: list[_ManagedWorker] = []
        for spec in phase:
            worker = workers_by_id[spec.worker_id]
            if worker.activation_count != 0 and not self.case.continuous:
                raise LaneManagerError(f"worker {spec.worker_id} violates one-shot activation")
            namespace = f"{self.case.name}:{spec.phase}:{spec.worker_id}"
            command = {
                "cmd": "activate",
                "phase": spec.phase,
                "request_count": spec.request_count,
                "request_namespace": namespace,
            }
            phase_start_ns = None
            if self.case.continuous:
                assert epoch_ns is not None and self.case.phase_seconds is not None
                phase_start_ns = epoch_ns + int(phase_index * self.case.phase_seconds * 1e9)
                command.update(
                    {
                        "epoch_ns": epoch_ns,
                        "phase_start_ns": phase_start_ns,
                        "phase_end_ns": phase_start_ns
                        + int(self.case.phase_seconds * 1e9),
                    }
                )
            issued_ns = time.monotonic_ns()
            try:
                worker.control.sendall(
                    (json.dumps(command, sort_keys=True) + "\n").encode("utf-8")
                )
            except OSError as error:
                raise LaneManagerError(
                    f"cannot activate worker {spec.worker_id}: {error}"
                ) from error
            worker.activation_count += 1
            worker.activation_issued_ns = issued_ns
            if not worker.request_namespace:
                worker.request_namespace = f"{self.case.name}:{spec.worker_id}"
            active.append(worker)
            self._emit(
                "activation_sent",
                worker_id=spec.worker_id,
                phase=spec.phase,
                request_count=spec.request_count,
                request_namespace=namespace,
                activation_issued_ns=issued_ns,
            )
        activation_events = self._wait_events(active, "activated", self.startup_timeout)
        for worker in active:
            event = activation_events[worker.spec.worker_id]
            ack_ns = event.get("_manager_received_ns")
            if not isinstance(ack_ns, int) or worker.activation_issued_ns is None:
                raise LaneManagerError(
                    f"worker {worker.spec.worker_id} activation ACK lacks timing"
                )
            worker.activation_ack_ns = ack_ns
            worker.activation_route_us = (
                ack_ns - worker.activation_issued_ns
            ) / 1_000.0
            worker.activation_history.append(
                {
                    "phase": worker.spec.phase if not self.case.continuous else phase[0].phase,
                    "phase_start_ns": phase_start_ns,
                    "phase_end_ns": (
                        phase_start_ns + int(self.case.phase_seconds * 1e9)
                        if phase_start_ns is not None
                        and self.case.phase_seconds is not None
                        else None
                    ),
                    "activation_issued_ns": worker.activation_issued_ns,
                    "activation_ack_ns": ack_ns,
                    "activation_route_us": worker.activation_route_us,
                }
            )
            self._emit(
                "activation_acknowledged",
                worker_id=worker.spec.worker_id,
                phase=phase[0].phase,
                activation_issued_ns=worker.activation_issued_ns,
                activation_ack_ns=ack_ns,
                route_us=worker.activation_route_us,
            )
        return active

    def _finalize_worker(self, worker: _ManagedWorker) -> None:
        if worker.finalized:
            return
        worker.return_code = worker.process.poll()
        worker.control.close()
        worker.stdout_handle.close()
        worker.stderr_handle.close()
        (worker.result_dir / "exit.json").write_text(
            json.dumps(
                {"exit_code": worker.return_code}, indent=2, sort_keys=True
            )
            + "\n",
            encoding="utf-8",
        )
        worker.finalized = True

    def _wait_phase_drained(
        self, phase_name: str, workers: Sequence[_ManagedWorker]
    ) -> None:
        pending = {worker.spec.worker_id: worker for worker in workers}
        deadline = time.monotonic() + self.phase_timeout
        while pending:
            for worker_id, worker in tuple(pending.items()):
                return_code = worker.process.poll()
                if return_code is None:
                    continue
                self._finalize_worker(worker)
                del pending[worker_id]
                self._emit(
                    "worker_drained",
                    worker_id=worker_id,
                    phase=phase_name,
                    return_code=return_code,
                )
                if return_code != 0:
                    raise LaneManagerError(
                        f"worker {worker_id} failed during drain with code {return_code}"
                    )
            if not pending:
                break
            if time.monotonic() >= deadline:
                ids = ",".join(sorted(pending))
                raise LaneManagerError(
                    f"timeout draining phase {phase_name}; workers: {ids}"
                )
            time.sleep(0.01)
        self._emit("phase_drained", phase=phase_name)

    def _terminate_workers(self) -> None:
        alive: list[_ManagedWorker] = []
        for worker in self.workers:
            if worker.process.poll() is None:
                alive.append(worker)
                try:
                    os.killpg(worker.pgid, signal.SIGTERM)
                    self.terminated_pgids.append(worker.pgid)
                    self._emit(
                        "worker_terminate", worker_id=worker.spec.worker_id, pgid=worker.pgid
                    )
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + self.termination_timeout
        for worker in alive:
            remaining = max(0, deadline - time.monotonic())
            try:
                worker.process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(worker.pgid, signal.SIGKILL)
                    self._emit(
                        "worker_kill", worker_id=worker.spec.worker_id, pgid=worker.pgid
                    )
                except ProcessLookupError:
                    pass
                worker.process.wait(timeout=self.termination_timeout)
        for worker in self.workers:
            if worker.process.poll() is None:
                continue
            self._finalize_worker(worker)

    def _remove_owned_mps_state(self) -> None:
        cleanup_owned_root = getattr(self.mps, "cleanup_owned_root", None)
        if cleanup_owned_root is not None:
            cleanup_owned_root()
            return
        pipe_dir = Path(self.mps.pipe_dir).resolve(strict=False)
        root = Path(self.mps.root).resolve(strict=False)
        try:
            pipe_dir.relative_to(root)
        except ValueError as error:
            raise LaneManagerError(
                f"refusing to remove MPS pipe outside owned root: {pipe_dir}"
            ) from error
        if pipe_dir == root:
            raise LaneManagerError("refusing to remove the whole MPS evidence root")
        shutil.rmtree(pipe_dir, ignore_errors=True)

    def _worker_summary(self, worker: _ManagedWorker) -> dict[str, object]:
        return {
            "activation_ack_ns": worker.activation_ack_ns,
            "activation_count": worker.activation_count,
            "activation_issued_ns": worker.activation_issued_ns,
            "activation_route_us": worker.activation_route_us,
            "activation_history": worker.activation_history,
            "command": list(worker.command),
            "expected_clients": worker.spec.expected_clients,
            "lane_id": worker.spec.lane_id,
            "pgid": worker.pgid,
            "phase": worker.spec.phase,
            "pid": worker.process.pid,
            "process_map": (
                os.fspath(worker.process_map_path)
                if worker.process_map_path is not None
                else None
            ),
            "ready_checkpoint": worker.ready_checkpoint,
            "ready_pid": worker.ready_pid,
            "request_namespace": worker.request_namespace,
            "requested_sm": worker.spec.requested_sm,
            "result_dir": os.fspath(worker.result_dir),
            "return_code": worker.return_code,
            "worker_id": worker.spec.worker_id,
        }

    def _write_summary(self, success: bool) -> dict[str, object]:
        summary = {
            "case": self.case.name,
            "mode": "continuous" if self.case.continuous else "one_shot",
            "phase_seconds": self.case.phase_seconds,
            "error": self._error,
            "mps_log_directory": os.fspath(self.mps.log_dir),
            "mps_pipe_directory": os.fspath(self.mps.pipe_dir),
            "processes_created_after_startup": 0,
            "startup_complete": self._startup_complete,
            "success": success,
            "resource_sampling": {
                "enabled": self.resource_sampler is not None,
                "error": self._resource_sampler_error,
                "path": (
                    os.fspath(self.resource_sampler.output_path)
                    if self.resource_sampler is not None
                    else None
                ),
                "started": self._resource_sampler_started,
                "stopped": self._resource_sampler_stopped,
            },
            "terminated_pgids": list(dict.fromkeys(self.terminated_pgids)),
            "workers": [self._worker_summary(worker) for worker in self.workers],
        }
        (self.result_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return summary

    def run(self) -> dict[str, object]:
        if self._has_run:
            raise LaneManagerError("lane manager is one-shot")
        self._has_run = True
        self.result_dir.mkdir(parents=True, exist_ok=False)
        self._event_path.touch()
        self._write_case()
        success = False
        try:
            self.mps.start()
            self._mps_started = True
            self._emit(
                "mps_started",
                pipe_directory=os.fspath(self.mps.pipe_dir),
                log_directory=os.fspath(self.mps.log_dir),
            )
            if self.resource_sampler is not None:
                self.resource_sampler.start()
                self._resource_sampler_started = True
                self._emit(
                    "resource_sampler_started",
                    path=os.fspath(self.resource_sampler.output_path),
                )
            for spec in self.case.unique_workers():
                self._spawn(spec)
            self._wait_startup()
            if self.case.continuous:
                assert self.case.phase_seconds is not None
                epoch_ns = time.monotonic_ns() + 1_000_000_000
                for phase_index, phase in enumerate(self.case.phases):
                    boundary_ns = epoch_ns + int(
                        phase_index * self.case.phase_seconds * 1e9
                    )
                    while phase_index and time.monotonic_ns() < boundary_ns:
                        time.sleep(min(0.01, (boundary_ns - time.monotonic_ns()) / 1e9))
                    self._activate_phase_at(
                        phase, phase_index=phase_index, epoch_ns=epoch_ns
                    )
                self._wait_phase_drained("continuous", self.workers)
            else:
                for phase in self.case.phases:
                    active = self._activate_phase(phase)
                    self._wait_phase_drained(phase[0].phase, active)
            success = True
        except Exception as error:
            self._error = str(error)
        finally:
            try:
                self._terminate_workers()
            except Exception as cleanup_error:
                success = False
                self._error = self._error or f"worker cleanup failed: {cleanup_error}"
            if self._resource_sampler_started and not self._resource_sampler_stopped:
                try:
                    assert self.resource_sampler is not None
                    self.resource_sampler.stop()
                    self._resource_sampler_stopped = True
                    self._emit("resource_sampler_stopped")
                except Exception as cleanup_error:
                    success = False
                    self._resource_sampler_error = str(cleanup_error)
                    self._error = self._error or (
                        f"resource sampler cleanup failed: {cleanup_error}"
                    )
            if self._mps_started:
                try:
                    self.mps.stop()
                except Exception as cleanup_error:
                    success = False
                    self._error = self._error or f"MPS cleanup failed: {cleanup_error}"
            try:
                self._remove_owned_mps_state()
            except Exception as cleanup_error:
                success = False
                self._error = self._error or f"MPS pipe cleanup failed: {cleanup_error}"
            summary = self._write_summary(success)
        if not success:
            raise LaneManagerError(self._error or "lane manager failed")
        return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    case_group = parser.add_mutually_exclusive_group(required=True)
    case_group.add_argument("--case", choices=CASE_NAMES)
    case_group.add_argument("--runtime-case", type=Path)
    parser.add_argument("--pair-config", type=Path, default=DEFAULT_PAIR_CONFIG)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--full-sm", type=int, default=80)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--phase-timeout", type=float, default=600)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    costm_root = Path(__file__).resolve().parents[2]
    pair_config = args.pair_config
    if not pair_config.is_absolute():
        pair_config = costm_root / pair_config
    previous_handlers: dict[int, object] = {}

    def terminate(signum: int, _frame: object) -> None:
        raise LaneManagerError(f"lane manager received signal {signum}")

    for signum in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[signum] = signal.signal(signum, terminate)
    try:
        case = (
            load_runtime_case(args.runtime_case, full_sm=args.full_sm)
            if args.runtime_case is not None
            else build_runtime_case(args.case, pair_config)
        )
        summary = LaneManager(
            case,
            args.result_dir,
            costm_root=costm_root,
            python_executable=args.python,
            device=args.device,
            full_sm=args.full_sm,
            startup_timeout=args.startup_timeout,
            phase_timeout=args.phase_timeout,
            resource_sampler=ResourceSampler(
                args.result_dir / "resource_timeseries.csv",
                provider=create_resource_provider(args.device),
            ),
        ).run()
        print(json.dumps(summary, sort_keys=True))
        return 0
    except (OSError, LaneManagerError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
