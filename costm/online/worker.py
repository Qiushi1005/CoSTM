"""Lifecycle wrapper for one persistent, one-GPU native online worker."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import queue
import socket
import subprocess
import threading
from typing import Mapping, Sequence

from .protocol import (
    PROTOCOL_VERSION,
    OnlineProtocolError,
    SequenceTracker,
    receive_frame,
    send_frame,
    validate_event_envelope,
)
from .mps import IsolatedMpsDaemon


NATIVE_MODES = frozenset(
    ("adaptive", "coarse-timeshare", "restricted-only", "exclusive", "spatial-quota")
)
_STATE_EVENT_MARKER = object()


@dataclass(frozen=True)
class WorkerModelSpec:
    model_id: str
    artifact: Path
    profile: Path
    restricted_sms: tuple[int, ...]


@dataclass(frozen=True)
class NativeWorkerSpec:
    worker_id: str
    device: int
    mode: str
    models: tuple[WorkerModelSpec, ...]
    max_batches: int
    audit_directory: Path
    warmup_requests: int = 2
    state_epoch_ms: float = 5.0


class NativeOnlineWorker:
    """Own a native child process and its strictly sequenced socket."""

    def __init__(
        self,
        binary: Path,
        session_id: str,
        spec: NativeWorkerSpec,
        log_directory: Path,
    ) -> None:
        self.binary = binary.expanduser().resolve(strict=True)
        self.session_id = session_id
        self.spec = spec
        self.log_directory = log_directory.expanduser().resolve(strict=False)
        self._socket: socket.socket | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        self._events: queue.Queue[object] = queue.Queue()
        self._state_lock = threading.Lock()
        self._latest_state: dict[str, object] | None = None
        self._state_marker_pending = False
        self._command_sequence = 0
        self._event_sequence = SequenceTracker()
        self._send_lock = threading.Lock()
        self.ready: dict[str, object] | None = None
        self._mps: IsolatedMpsDaemon | None = None

    @property
    def process(self) -> subprocess.Popen[bytes]:
        if self._process is None:
            raise OnlineProtocolError("native online worker has not started")
        return self._process

    def start(self, timeout_seconds: float = 120.0) -> Mapping[str, object]:
        if self._process is not None:
            raise OnlineProtocolError("native online worker was already started")
        if self.spec.mode not in NATIVE_MODES:
            raise OnlineProtocolError(f"unknown native online mode: {self.spec.mode}")
        if not self.session_id or not self.spec.worker_id or self.spec.max_batches <= 0:
            raise OnlineProtocolError("native worker identity/capacity is invalid")
        model_arguments: list[str] = []
        seen: set[str] = set()
        for model in self.spec.models:
            if not model.model_id or model.model_id in seen:
                raise OnlineProtocolError("worker model IDs must be unique")
            seen.add(model.model_id)
            artifact = model.artifact.expanduser().resolve(strict=True)
            profile = model.profile.expanduser().resolve(strict=True)
            sm_field = "-" if self.spec.mode == "exclusive" else "|".join(
                str(value) for value in model.restricted_sms
            )
            if not sm_field:
                raise OnlineProtocolError("restricted online mode lacks an SM pool")
            model_arguments.append(
                f"{model.model_id},{artifact},{profile},{sm_field}"
            )
        self.log_directory.mkdir(parents=True, exist_ok=False)
        self._mps = IsolatedMpsDaemon(
            self.spec.device, self.log_directory / "mps_evidence"
        )
        self._mps.start()
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        command = [
            os.fspath(self.binary),
            "--fd",
            str(child.fileno()),
            "--session",
            self.session_id,
            "--worker-id",
            self.spec.worker_id,
            "--device",
            "0",
            "--physical-device",
            str(self.spec.device),
            "--mode",
            self.spec.mode,
            "--max-batches",
            str(self.spec.max_batches),
            "--warmup",
            str(self.spec.warmup_requests),
            "--state-epoch-us",
            str(max(1, round(self.spec.state_epoch_ms * 1000.0))),
            "--audit-dir",
            os.fspath(self.spec.audit_directory),
        ]
        for model_argument in model_arguments:
            command.extend(("--model", model_argument))
        stdout = (self.log_directory / "stdout.log").open("wb")
        stderr = (self.log_directory / "stderr.log").open("wb")
        try:
            try:
                self._process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    close_fds=True,
                    pass_fds=(child.fileno(),),
                    env={**os.environ, **self._mps.worker_environment},
                )
            finally:
                stdout.close()
                stderr.close()
                child.close()
        except Exception:
            parent.close()
            self.terminate()
            raise
        self._socket = parent
        parent.settimeout(timeout_seconds)
        try:
            ready = receive_frame(parent)
            event_type = validate_event_envelope(
                ready,
                session_id=self.session_id,
                worker_id=self.spec.worker_id,
                sequence=self._event_sequence,
            )
            if event_type != "ready":
                raise OnlineProtocolError(f"first worker event is {event_type}, not ready")
            if (
                ready.get("device") != 0
                or ready.get("physical_device") != self.spec.device
                or ready.get("mode") != self.spec.mode
            ):
                raise OnlineProtocolError("native ready event differs from worker spec")
            self.ready = ready
        except Exception:
            self.terminate()
            raise
        parent.settimeout(None)
        self._reader = threading.Thread(
            target=self._reader_loop,
            name=f"costm-online-reader-{self.spec.worker_id}",
            daemon=True,
        )
        self._reader.start()
        return ready

    def _reader_loop(self) -> None:
        assert self._socket is not None
        try:
            while True:
                event = receive_frame(self._socket)
                validate_event_envelope(
                    event,
                    session_id=self.session_id,
                    worker_id=self.spec.worker_id,
                    sequence=self._event_sequence,
                )
                self._enqueue_event(event)
                if event["type"] == "stopped":
                    return
        except Exception as error:
            self._events.put(
                {
                    "schema_version": PROTOCOL_VERSION,
                    "type": "reader_failure",
                    "session_id": self.session_id,
                    "worker_id": self.spec.worker_id,
                    "message": str(error),
                }
            )

    def _enqueue_event(self, event: dict[str, object]) -> None:
        if event.get("type") != "state":
            self._events.put(event)
            return
        with self._state_lock:
            self._latest_state = event
            if not self._state_marker_pending:
                self._state_marker_pending = True
                self._events.put(_STATE_EVENT_MARKER)

    def _send(self, event_type: str, **fields: object) -> int:
        if self._socket is None:
            raise OnlineProtocolError("native online worker socket is closed")
        with self._send_lock:
            self._command_sequence += 1
            sequence = self._command_sequence
            document: dict[str, object] = {
                "schema_version": PROTOCOL_VERSION,
                "type": event_type,
                "session_id": self.session_id,
                "worker_id": self.spec.worker_id,
                "sequence": sequence,
            }
            document.update(fields)
            send_frame(self._socket, document)
            return sequence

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
    ) -> int:
        if not logical_request_ids:
            raise OnlineProtocolError("native batch has no logical requests")
        if absolute_deadline_ns <= 0:
            raise OnlineProtocolError("native batch deadline is invalid")
        if predicted_service_us <= 0.0 or unrestricted_service_us <= 0.0:
            raise OnlineProtocolError("native batch service prediction is invalid")
        return self._send(
            "submit_batch",
            batch_id=batch_id,
            native_request_id=native_request_id,
            model_id=model_id,
            logical_request_ids=list(logical_request_ids),
            requested_sm=requested_sm,
            absolute_deadline_ns=str(absolute_deadline_ns),
            predicted_service_us=predicted_service_us,
            unrestricted_service_us=unrestricted_service_us,
            mode=self.spec.mode,
        )

    def drain(self) -> int:
        return self._send("drain")

    def stop(self) -> int:
        return self._send("stop")

    def _decode_event(self, event: object) -> dict[str, object]:
        if event is _STATE_EVENT_MARKER:
            with self._state_lock:
                selected = self._latest_state
                self._latest_state = None
                self._state_marker_pending = False
            if selected is None:
                raise OnlineProtocolError("online state marker has no state")
            return selected
        if not isinstance(event, dict):
            raise OnlineProtocolError("online worker queued an invalid event")
        return event

    def get_event(self, timeout: float | None = None) -> dict[str, object]:
        return self._decode_event(self._events.get(timeout=timeout))

    def poll_event(self) -> dict[str, object] | None:
        try:
            return self._decode_event(self._events.get_nowait())
        except queue.Empty:
            return None

    def wait(self, timeout: float = 30.0) -> int:
        code = self.process.wait(timeout=timeout)
        if self._reader is not None:
            self._reader.join(timeout=1.0)
        if self._mps is not None:
            self._mps.stop()
            self._mps = None
        return code

    def terminate(self) -> None:
        if self._socket is not None:
            try:
                self._socket.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._socket.close()
            self._socket = None
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=5.0)
        if self._mps is not None:
            try:
                self._mps.stop()
            except RuntimeError:
                pass
            finally:
                self._mps = None


__all__ = (
    "NATIVE_MODES",
    "NativeOnlineWorker",
    "NativeWorkerSpec",
    "WorkerModelSpec",
)
