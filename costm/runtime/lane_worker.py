"""One-shot lane worker protocol with a dedicated structured event channel."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import io
import json
import os
from pathlib import Path
import re
import math
import socket
import sys
import time
from typing import Any, Mapping, Protocol, TextIO

from .contracts import (
    ContextCheckpoint,
    LaneAttestation,
    OrionCounters,
    RuntimeContractError,
    assert_clean_runtime_path,
)


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_LIBRARIES = ("capture", "scheduler", "context_audit")


class LaneProtocolError(RuntimeError):
    """Raised when a manager command violates the one-shot protocol."""


class LaneRunner(Protocol):
    """Boundary implemented by the staged Orion launcher adapter."""

    def prepare(self) -> Mapping[str, object]: ...

    def activate(self, command: Mapping[str, object]) -> Mapping[str, object]: ...

    def deactivate(self, command: Mapping[str, object]) -> Mapping[str, object]: ...

    def stop(self) -> Mapping[str, object]: ...


def prepare_lane_environment(
    base: Mapping[str, str],
    *,
    lane_id: str,
    requested_sm: int,
    full_sm: int,
    device: int,
) -> dict[str, str]:
    """Build the environment that a manager must pass at process creation."""

    if not lane_id:
        raise ValueError("lane_id must be non-empty")
    if requested_sm <= 0 or full_sm <= 0 or requested_sm > full_sm:
        raise ValueError("requested_sm must be within the physical GPU SM count")
    percentage = math.ceil(requested_sm * 100 / full_sm)
    if not 1 <= percentage <= 100:
        raise ValueError("requested SM count has no valid MPS percentage")
    environment = dict(base)
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": str(device),
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(percentage),
            "CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING": "1",
            "COSTM_LANE_ID": lane_id,
            "COSTM_REQUESTED_SM": str(requested_sm),
            "COSTM_FULL_SM": str(full_sm),
        }
    )
    return environment


def validate_started_lane_environment(
    environment: Mapping[str, str],
    *,
    lane_id: str,
    requested_sm: int,
    full_sm: int,
    device: int,
) -> None:
    """Fail if MPS settings were not present before this process started."""

    expected = prepare_lane_environment(
        {},
        lane_id=lane_id,
        requested_sm=requested_sm,
        full_sm=full_sm,
        device=device,
    )
    mismatches = [
        f"{name}: expected={value}, actual={environment.get(name)!r}"
        for name, value in expected.items()
        if environment.get(name) != value
    ]
    if mismatches:
        raise LaneProtocolError(
            "lane environment was not installed before process start: "
            + "; ".join(mismatches)
        )


def _integer(value: object, default: int = -1) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def validate_ready_attestation(payload: Mapping[str, object]) -> tuple[str, ...]:
    """Validate the complete evidence required before a lane may activate."""

    errors: list[str] = []
    requested_sm = _integer(payload.get("requested_sm"))
    actual_sm = _integer(payload.get("actual_sm"))
    raw_checkpoints = payload.get("checkpoints")
    checkpoints: list[ContextCheckpoint] = []
    if isinstance(raw_checkpoints, list):
        for index, raw in enumerate(raw_checkpoints):
            if not isinstance(raw, Mapping):
                errors.append(f"checkpoint.invalid:{index}")
                continue
            checkpoints.append(
                ContextCheckpoint(
                    name=str(raw.get("name", "")),
                    pid=_integer(raw.get("pid")),
                    tid=_integer(raw.get("tid")),
                    context_handle=str(raw.get("context_handle", "")),
                    requested_sm=_integer(raw.get("requested_sm")),
                    actual_sm=_integer(raw.get("actual_sm")),
                )
            )
    else:
        errors.append("checkpoint.missing")

    raw_counters = payload.get("orion_counters")
    if not isinstance(raw_counters, Mapping):
        raw_counters = {}
    counters = OrionCounters(
        enqueue=_integer(raw_counters.get("enqueue"), 0),
        dequeue=_integer(raw_counters.get("dequeue"), 0),
        launch=_integer(raw_counters.get("launch"), 0),
    )
    creation = payload.get("creation_counters")
    if not isinstance(creation, Mapping):
        creation = {}

    libraries = payload.get("loaded_libraries")
    loaded_paths: list[Path] = []
    if not isinstance(libraries, Mapping):
        errors.append("library.missing")
        libraries = {}
    for name in REQUIRED_LIBRARIES:
        record = libraries.get(name)
        if not isinstance(record, Mapping):
            errors.append(f"library.missing:{name}")
            continue
        path = Path(str(record.get("path", "")))
        try:
            loaded_paths.append(assert_clean_runtime_path(path))
        except RuntimeContractError:
            errors.append(f"library.prohibited_path:{name}")
        if SHA256_PATTERN.fullmatch(str(record.get("sha256", ""))) is None:
            errors.append(f"library.hash_invalid:{name}")

    attestation = LaneAttestation(
        lane_id=str(payload.get("lane_id", "")),
        requested_sm=requested_sm,
        actual_sm=actual_sm,
        checkpoints=tuple(checkpoints),
        counters=counters,
        process_create_count_after_startup=_integer(
            creation.get("process_after_startup"), -1
        ),
        context_create_count_after_startup=_integer(
            creation.get("context_after_startup"), -1
        ),
        model_create_count_after_startup=_integer(
            creation.get("model_after_startup"), -1
        ),
        loaded_libraries=tuple(loaded_paths),
    )
    errors.extend(attestation.validate())
    if SHA256_PATTERN.fullmatch(str(payload.get("build_manifest_sha256", ""))) is None:
        errors.append("build.manifest_hash_invalid")
    if payload.get("process_maps_verified") is not True:
        errors.append("process_maps.unverified")
    correctness = payload.get("correctness")
    if not isinstance(correctness, Mapping) or correctness.get("passed") is not True:
        errors.append("correctness.failed")
    return tuple(dict.fromkeys(errors))


@dataclass
class LaneWorker:
    runner: LaneRunner
    command_stream: TextIO
    event_stream: TextIO
    state: str = "initial"
    activated_once: bool = False
    stopped: bool = False

    def emit(self, event: str, **payload: object) -> None:
        row = {"event": event, "timestamp_ns": time.monotonic_ns(), **payload}
        self.event_stream.write(json.dumps(row, sort_keys=True) + "\n")
        self.event_stream.flush()

    def prepare(self) -> None:
        if self.state != "initial":
            raise LaneProtocolError(f"cannot prepare from state {self.state}")
        attestation = dict(self.runner.prepare())
        errors = validate_ready_attestation(attestation)
        if errors:
            raise LaneProtocolError("ready attestation failed: " + ", ".join(errors))
        self.state = "ready"
        self.emit("ready", attestation=attestation)

    def handle_command(self, command: Mapping[str, object]) -> bool:
        name = command.get("cmd")
        if self.state == "initial":
            raise LaneProtocolError(f"command {name!r} received before ready")
        if self.stopped:
            raise LaneProtocolError("command received after stop")
        if name == "activate":
            if self.activated_once:
                raise LaneProtocolError("lane permits exactly one activation")
            if self.state != "ready":
                raise LaneProtocolError(f"activate is invalid in state {self.state}")
            request_count = _integer(command.get("request_count"), 0)
            if request_count <= 0:
                raise LaneProtocolError("activate requires a finite positive request_count")
            result = dict(self.runner.activate(command))
            self.activated_once = True
            self.state = "active"
            self.emit("activated", **result)
            return True
        if name == "deactivate":
            if self.state != "active":
                raise LaneProtocolError(f"deactivate is invalid in state {self.state}")
            result = dict(self.runner.deactivate(command))
            if result.get("drained") is not True:
                raise LaneProtocolError("deactivate returned without drain confirmation")
            self.state = "drained"
            self.emit("deactivated", **result)
            return True
        if name == "stop":
            result = dict(self.runner.stop())
            self.stopped = True
            self.state = "stopped"
            self.emit("stopped", **result)
            return False
        raise LaneProtocolError(f"unknown command: {name!r}")

    def _stop_after_eof(self) -> None:
        if self.stopped:
            return
        result = dict(self.runner.stop())
        self.stopped = True
        self.state = "stopped"
        self.emit("stopped", reason="command_eof", **result)

    def run(self) -> int:
        try:
            self.prepare()
            for raw_line in self.command_stream:
                if not raw_line.strip():
                    continue
                try:
                    command = json.loads(raw_line)
                except json.JSONDecodeError as error:
                    raise LaneProtocolError(f"invalid command JSON: {error}") from error
                if not isinstance(command, Mapping):
                    raise LaneProtocolError("command JSON must be an object")
                if not self.handle_command(command):
                    break
            self._stop_after_eof()
            return 0
        except Exception as error:
            self.emit("error", state=self.state, error=str(error))
            try:
                self._stop_after_eof()
            except Exception as stop_error:
                self.emit("cleanup_error", error=str(stop_error))
            return 2


class EventChannel:
    def __init__(self, stream: TextIO, connection: socket.socket | None = None) -> None:
        self.stream = stream
        self.connection = connection

    def close(self) -> None:
        self.stream.close()
        if self.connection is not None:
            self.connection.close()


def open_event_channel(
    *, event_fd: int | None, event_socket: Path | None
) -> EventChannel:
    if (event_fd is None) == (event_socket is None):
        raise LaneProtocolError("select exactly one of --event-fd or --event-socket")
    if event_fd is not None:
        duplicate = os.dup(event_fd)
        return EventChannel(os.fdopen(duplicate, "w", encoding="utf-8", buffering=1))
    assert event_socket is not None
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.connect(os.fspath(event_socket))
    return EventChannel(connection.makefile("w", encoding="utf-8", buffering=1), connection)


def load_runner(factory_spec: str, config: Mapping[str, object]) -> LaneRunner:
    """Import the real Orion adapter only after lane environment validation."""

    module_name, separator, attribute = factory_spec.partition(":")
    if not separator or not module_name or not attribute:
        raise LaneProtocolError("runner factory must use module:callable syntax")
    factory = getattr(importlib.import_module(module_name), attribute)
    return factory(dict(config))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane-id", required=True)
    parser.add_argument("--requested-sm", type=int, required=True)
    parser.add_argument("--full-sm", type=int, default=80)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--runner-factory", required=True)
    parser.add_argument("--runner-config", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--event-fd", type=int)
    group.add_argument("--event-socket", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    validate_started_lane_environment(
        os.environ,
        lane_id=args.lane_id,
        requested_sm=args.requested_sm,
        full_sm=args.full_sm,
        device=args.device,
    )
    channel = open_event_channel(event_fd=args.event_fd, event_socket=args.event_socket)
    try:
        config = json.loads(args.runner_config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise LaneProtocolError("runner config must be a JSON object")
        config.update(
            {
                "lane_id": args.lane_id,
                "requested_sm": args.requested_sm,
                "full_sm": args.full_sm,
                "device": args.device,
            }
        )
        runner = load_runner(args.runner_factory, config)
        worker = LaneWorker(
            runner=runner,
            command_stream=sys.stdin,
            event_stream=channel.stream,
        )
        return worker.run()
    finally:
        channel.close()


if __name__ == "__main__":
    raise SystemExit(main())
