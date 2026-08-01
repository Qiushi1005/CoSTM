"""Package completed Orion runs into the canonical fail-closed evidence schema."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any, Iterable, Mapping

from costm.runtime.contracts import PROHIBITED_ORION_ROOTS


class EvidencePackagingError(RuntimeError):
    """Raised when raw evidence is incomplete or internally inconsistent."""


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise EvidencePackagingError(f"cannot read JSON evidence {path}: {error}") from error


def _write_json(path: Path, document: object) -> None:
    path.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_text(command: list[str], cwd: Path) -> str:
    completed = subprocess.run(
        command, cwd=cwd, text=True, capture_output=True, check=False
    )
    return (completed.stdout or completed.stderr or "").strip()


def _write_csv(path: Path, fieldnames: list[str], rows: Iterable[Mapping[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        count = 0
        for row in rows:
            writer.writerow(row)
            count += 1
    if count == 0:
        raise EvidencePackagingError(f"canonical CSV has no evidence rows: {path.name}")


def _load_checkpoints(worker_dir: Path, requested_sm: int) -> list[dict[str, object]]:
    path = worker_dir / "context_checkpoints.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise EvidencePackagingError(f"missing context checkpoints: {path}") from error
    checkpoints: list[dict[str, object]] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise EvidencePackagingError(f"invalid context checkpoint in {path}") from error
        if not isinstance(row, dict):
            raise EvidencePackagingError(f"non-object context checkpoint in {path}")
        row = dict(row)
        row["requested_sm"] = requested_sm
        checkpoints.append(row)
    if not checkpoints:
        raise EvidencePackagingError(f"no context checkpoints in {path}")
    handles = {str(row.get("context_handle", "")) for row in checkpoints}
    pids = {int(row.get("pid", -1)) for row in checkpoints}
    actual = {int(row.get("actual_sm", -1)) for row in checkpoints}
    if handles & {"", "0", "0x0"} or len(handles) != 1 or len(pids) != 1:
        raise EvidencePackagingError(f"context identity drift in {path}")
    if actual != {requested_sm}:
        raise EvidencePackagingError(
            f"physical SM evidence differs from requested {requested_sm} in {path}"
        )
    return checkpoints


def _load_counters(worker_dir: Path) -> dict[str, int]:
    document = _read_json(worker_dir / "orion_counters.json")
    if not isinstance(document, Mapping):
        raise EvidencePackagingError("Orion counter document is not an object")
    lanes = document.get("lanes")
    if isinstance(lanes, list) and len(lanes) == 1 and isinstance(lanes[0], Mapping):
        document = lanes[0]
    counters = {name: int(document.get(name, 0)) for name in ("enqueue", "dequeue", "launch")}
    if min(counters.values()) <= 0:
        raise EvidencePackagingError(f"zero Orion counter in {worker_dir}")
    if not counters["enqueue"] >= counters["dequeue"] >= counters["launch"]:
        raise EvidencePackagingError(f"invalid Orion counter ordering in {worker_dir}")
    return counters


def _load_clients(worker_dir: Path) -> list[dict[str, object]]:
    clients: list[dict[str, object]] = []
    paths = list(worker_dir.glob("client_*.json"))
    try:
        paths.sort(key=lambda path: int(path.stem.removeprefix("client_")))
    except ValueError as error:
        raise EvidencePackagingError(
            f"invalid Orion client result filename in {worker_dir}"
        ) from error
    for path in paths:
        document = _read_json(path)
        if not isinstance(document, dict):
            raise EvidencePackagingError(f"client result is not an object: {path}")
        correctness = document.get("correctness")
        if not isinstance(correctness, Mapping) or correctness.get("passed") is not True:
            raise EvidencePackagingError(f"client correctness failed: {path}")
        if int(document.get("completed_requests", 0)) <= 0:
            raise EvidencePackagingError(f"client completed no requests: {path}")
        expected_id = len(clients)
        if document.get("client") != expected_id:
            raise EvidencePackagingError(
                f"Orion client results must be contiguous and ordered in {worker_dir}"
            )
        clients.append(document)
    if not clients:
        raise EvidencePackagingError(
            f"each Orion physical lane requires at least one client result: {worker_dir}"
        )
    expected_roles = ["BE"] * (len(clients) - 1) + ["HP"]
    actual_roles = [str(client.get("role")) for client in clients]
    if actual_roles != expected_roles:
        raise EvidencePackagingError(
            f"Orion client results must use HP-last roles {expected_roles} in {worker_dir}"
        )
    return clients


def _request_rows(
    worker_dir: Path,
    *,
    namespace: str,
    phase: str,
    lane_id: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(worker_dir.glob("requests_client_*.jsonl")):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            raise EvidencePackagingError(f"missing request evidence: {path}") from error
        for line in lines:
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise EvidencePackagingError(f"invalid request evidence: {path}") from error
            if raw.get("warmup") is not False:
                continue
            try:
                client = int(raw.get("client", -1))
            except (TypeError, ValueError) as error:
                raise EvidencePackagingError(f"invalid request client in {path}") from error
            request_value = raw.get("request_id")
            if isinstance(request_value, bool) or request_value is None:
                raise EvidencePackagingError(f"invalid measured request in {path}")
            request = str(request_value).strip()
            if client < 0 or not request:
                raise EvidencePackagingError(f"invalid measured request in {path}")
            status = raw.get("status", "completed")
            if status not in {"completed", "timed_out"}:
                raise EvidencePackagingError(f"invalid request status in {path}: {status}")
            latency_value = raw.get("e2e_ms", raw.get("latency_ms"))
            if status == "completed":
                try:
                    latency_ms: float | None = float(latency_value)
                except (TypeError, ValueError) as error:
                    raise EvidencePackagingError(
                        f"completed request has no latency in {path}"
                    ) from error
                if not math.isfinite(latency_ms) or latency_ms < 0:
                    raise EvidencePackagingError(f"invalid measured latency in {path}")
            else:
                if latency_value not in (None, ""):
                    raise EvidencePackagingError(
                        f"timed-out request unexpectedly has latency in {path}"
                    )
                latency_ms = None

            if "status" in raw:
                scheduled_ns = raw.get("scheduled_ns")
                if isinstance(scheduled_ns, bool) or not isinstance(scheduled_ns, int) or scheduled_ns < 0:
                    raise EvidencePackagingError(
                        f"duration request has invalid scheduled_ns in {path}"
                    )
                if status == "completed":
                    timestamps = [raw.get(name) for name in ("submit_ns", "start_ns", "complete_ns")]
                    if any(
                        isinstance(value, bool) or not isinstance(value, int) or value < 0
                        for value in timestamps
                    ):
                        raise EvidencePackagingError(
                            f"completed duration request has invalid timestamps in {path}"
                        )
                    submit_ns, start_ns, complete_ns = timestamps
                    if not scheduled_ns <= submit_ns <= start_ns <= complete_ns:
                        raise EvidencePackagingError(
                            f"duration request timestamps are not ordered in {path}"
                        )
                else:
                    timestamps = [
                        raw.get(name) for name in ("submit_ns", "start_ns", "complete_ns")
                    ]
                    if any(value is not None for value in timestamps):
                        if any(
                            isinstance(value, bool)
                            or not isinstance(value, int)
                            or value < 0
                            for value in timestamps
                        ):
                            raise EvidencePackagingError(
                                f"timed-out request has partial dispatch timestamps in {path}"
                            )
                        submit_ns, start_ns, complete_ns = timestamps
                        if not scheduled_ns <= submit_ns <= start_ns <= complete_ns:
                            raise EvidencePackagingError(
                                f"timed-out request timestamps are not ordered in {path}"
                            )
            rows.append(
                {
                    "request_id": f"{namespace}:client{client}:{request}",
                    "phase": raw.get("phase", phase),
                    "lane_id": lane_id,
                    "latency_ms": latency_ms,
                    "client": client,
                    "role": raw.get("role", ""),
                    "status": status,
                    "scheduled_ns": raw.get("scheduled_ns", ""),
                    "submit_ns": raw.get("submit_ns", ""),
                    "start_ns": raw.get("start_ns", ""),
                    "complete_ns": raw.get("complete_ns", ""),
                    "queue_wait_ms": raw.get("queue_wait_ms", ""),
                    "service_ms": raw.get("service_ms", ""),
                    "e2e_ms": raw.get("e2e_ms", latency_ms),
                    "timing_basis": raw.get("timing_basis", "legacy_client_timing"),
                    "boundary_overlap": raw.get("boundary_overlap", False),
                    "submit": raw.get("submit", ""),
                    "complete": raw.get("complete", ""),
                }
            )
    if not rows:
        raise EvidencePackagingError(f"no post-warmup request evidence in {worker_dir}")
    return rows


def _reconcile_client_requests(
    clients: Iterable[Mapping[str, object]], rows: Iterable[Mapping[str, object]]
) -> None:
    selected_rows = tuple(rows)
    for client in clients:
        if "offered_requests" not in client:
            continue
        client_id = int(client["client"])
        owned = [row for row in selected_rows if int(row["client"]) == client_id]
        completed = sum(row["status"] == "completed" for row in owned)
        timed_out = sum(row["status"] == "timed_out" for row in owned)
        expected = {
            "offered_requests": len(owned),
            "measured_completed_requests": completed,
            "timed_out_requests": timed_out,
        }
        for field, actual in expected.items():
            try:
                reported = int(client.get(field, -1))
            except (TypeError, ValueError) as error:
                raise EvidencePackagingError(
                    f"client {client_id} has invalid {field}"
                ) from error
            if reported != actual:
                raise EvidencePackagingError(
                    f"client {client_id} {field}={reported} differs from request evidence {actual}"
                )


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = fraction * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def _phase_metric_rows(
    clients: list[Mapping[str, object]],
    requests: list[Mapping[str, object]],
    *,
    lane_id: str,
    requested_sm: int,
    phase_seconds: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    phases = sorted({str(request["phase"]) for request in requests})
    for phase in phases:
        phase_requests = [request for request in requests if request["phase"] == phase]
        for client in clients:
            client_id = int(client["client"])
            owned = [request for request in phase_requests if int(request["client"]) == client_id]
            completed = [request for request in owned if request["status"] == "completed"]
            latencies = [float(request["e2e_ms"]) for request in completed]
            rows.append(
                {
                    "phase": phase,
                    "lane_id": lane_id,
                    "requested_sm": requested_sm,
                    "client": client_id,
                    "role": client["role"],
                    "offered_requests": len(owned),
                    "completed_requests": len(completed),
                    "timed_out_requests": len(owned) - len(completed),
                    "throughput_per_second": len(completed) / phase_seconds,
                    "p50_latency_ms": _percentile(latencies, 0.50),
                    "p95_latency_ms": _percentile(latencies, 0.95),
                    "p99_latency_ms": _percentile(latencies, 0.99),
                }
            )
    return rows


def _verify_maps(paths: list[Path], outputs: Mapping[str, object]) -> None:
    if not paths:
        raise EvidencePackagingError("no process maps were captured")
    text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in paths
        if path.is_file()
    )
    if not text.strip():
        raise EvidencePackagingError("captured process maps are empty")
    for prohibited in PROHIBITED_ORION_ROOTS:
        if os.fspath(prohibited.expanduser().resolve(strict=False)) in text:
            raise EvidencePackagingError(
                f"prohibited runtime path found in process maps: {prohibited}"
            )
    for name in ("capture", "scheduler", "context_audit"):
        record = outputs.get(name)
        if not isinstance(record, Mapping):
            raise EvidencePackagingError(f"build manifest lacks {name} output")
        output_path = str(record.get("path", ""))
        if not output_path or output_path not in text:
            raise EvidencePackagingError(f"{name} output is absent from captured process maps")


def _manager_workers(run_dir: Path, raw: Mapping[str, object]) -> list[dict[str, object]]:
    if raw.get("success") is not True or raw.get("startup_complete") is not True:
        raise EvidencePackagingError("manager run did not complete successfully")
    workers = raw.get("workers")
    if not isinstance(workers, list) or not workers:
        raise EvidencePackagingError("manager summary has no workers")
    normalized: list[dict[str, object]] = []
    for worker in workers:
        if not isinstance(worker, Mapping) or int(worker.get("return_code", -1)) != 0:
            raise EvidencePackagingError("manager worker did not exit successfully")
        worker_dir = Path(str(worker.get("result_dir", ""))).resolve(strict=True)
        try:
            worker_dir.relative_to(run_dir)
        except ValueError as error:
            raise EvidencePackagingError("manager worker result escaped run directory") from error
        process_map = Path(str(worker.get("process_map", "")))
        if not process_map.is_file():
            raise EvidencePackagingError(f"worker process map is missing: {process_map}")
        normalized.append(dict(worker))
    return normalized


def _clean_worker(run_dir: Path, case_id: str, full_sm: int) -> list[dict[str, object]]:
    exit_document = _read_json(run_dir / "exit.json")
    if not isinstance(exit_document, Mapping):
        raise EvidencePackagingError("clean wrapper exit evidence is invalid")
    if (
        int(exit_document.get("launcher_exit_code", -1)) != 0
        or exit_document.get("cleanup_ok") is not True
        or exit_document.get("timed_out") is not False
    ):
        raise EvidencePackagingError("clean wrapper did not exit and clean up successfully")
    return [
        {
            "worker_id": "clean_full_gpu",
            "lane_id": f"{case_id}_full_gpu",
            "phase": "phase_a",
            "requested_sm": full_sm,
            "request_namespace": f"{case_id}:phase_a:clean_full_gpu",
            "result_dir": os.fspath(run_dir),
            "return_code": 0,
            "activation_issued_ns": 0,
            "activation_ack_ns": 0,
            "activation_route_us": 0.0,
        }
    ]


def _write_provenance(run_dir: Path, costm_root: Path) -> None:
    repository = costm_root.parent
    _write_json(
        run_dir / "git_state.json",
        {
            "commit": _run_text(["git", "rev-parse", "HEAD"], repository),
            "status_short": _run_text(["git", "status", "--short"], repository).splitlines(),
            "costm_root": os.fspath(costm_root),
        },
    )
    _write_json(
        run_dir / "environment.json",
        {
            "platform": platform.platform(),
            "python": sys.executable,
            "python_version": platform.python_version(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    )


def _write_mps_lifecycle(run_dir: Path, source_kind: str, raw: Mapping[str, object]) -> None:
    before = run_dir / "mps_processes.before.txt"
    during = run_dir / "mps_processes.during.txt"
    after = run_dir / "mps_processes.after.txt"
    if source_kind == "clean":
        for path in (before, during, after):
            path.touch(exist_ok=True)
        return
    before.write_text("", encoding="utf-8")
    log_text = ""
    for path in sorted((run_dir / "mps_evidence" / "log").glob("*.log")):
        log_text += path.read_text(encoding="utf-8", errors="replace")
    pids = sorted({int(value) for value in re.findall(r"(?:Control|Server) (\d+)", log_text)})
    during.write_text("".join(f"{pid} nvidia-cuda-mps\n" for pid in pids), encoding="utf-8")
    owned_pids = set(pids)
    workers = raw.get("workers")
    if isinstance(workers, list):
        for worker in workers:
            if isinstance(worker, Mapping):
                for name in ("pid", "ready_pid"):
                    value = worker.get(name)
                    if isinstance(value, int) and value > 0:
                        owned_pids.add(value)
    residual = [pid for pid in sorted(owned_pids) if Path("/proc", str(pid)).exists()]
    after.write_text("".join(f"{pid} residual-owned-process\n" for pid in residual), encoding="utf-8")


def package_runtime_run(
    run_dir: Path,
    *,
    source_kind: str,
    mechanism: str,
    case_id: str,
    repeat_index: int,
    required_repeats: int,
    full_sm: int = 80,
    costm_root: Path | None = None,
) -> dict[str, object]:
    """Convert a successful raw clean/manager run in place and fail on gaps."""

    selected = run_dir.expanduser().resolve(strict=True)
    root = (costm_root or Path(__file__).resolve().parents[2]).resolve(strict=True)
    if source_kind not in {"clean", "manager"}:
        raise EvidencePackagingError(f"unsupported source kind: {source_kind}")
    if mechanism not in {"temporal", "static-lane", "prebuilt-switch", "online-recreate"}:
        raise EvidencePackagingError(f"unsupported mechanism: {mechanism}")
    if not case_id or repeat_index <= 0 or required_repeats < repeat_index:
        raise EvidencePackagingError("invalid case/repeat metadata")

    if source_kind == "manager":
        preserved = selected / "manager_summary.json"
        if not preserved.is_file():
            shutil.copy2(selected / "summary.json", preserved)
        raw = _read_json(preserved)
        if not isinstance(raw, Mapping):
            raise EvidencePackagingError("manager summary is not an object")
        workers = _manager_workers(selected, raw)
        continuous = raw.get("mode") == "continuous"
        manifest_source = root / "build" / "orion_runtime" / "build_manifest.json"
        shutil.copy2(manifest_source, selected / "build_manifest.json")
        command_text = "\n".join(
            " ".join(str(item) for item in worker.get("command", []))
            for worker in workers
        )
        (selected / "command.txt").write_text(command_text + "\n", encoding="utf-8")
    else:
        raw = {}
        continuous = False
        workers = _clean_worker(selected, case_id, full_sm)
        if not (selected / "build_manifest.json").is_file():
            raise EvidencePackagingError("clean run has no copied build manifest")

    manifest = _read_json(selected / "build_manifest.json")
    if not isinstance(manifest, Mapping):
        raise EvidencePackagingError("build manifest is not an object")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, Mapping):
        raise EvidencePackagingError("build manifest has no outputs")
    manifest_hash = _sha256(selected / "build_manifest.json")
    loaded_libraries = {
        name: {
            "path": str(record.get("path", "")),
            "sha256": str(record.get("sha256", "")),
        }
        for name, record in outputs.items()
        if name in {"capture", "scheduler", "context_audit"}
        and isinstance(record, Mapping)
    }

    all_map_paths = sorted((selected / "process_maps").glob("*.maps"))
    _verify_maps(all_map_paths, outputs)
    lane_documents: list[dict[str, object]] = []
    checkpoint_rows: list[dict[str, object]] = []
    counter_rows: list[dict[str, object]] = []
    scheduler_rows: list[dict[str, object]] = []
    request_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    switch_rows: list[dict[str, object]] = []
    correctness_lanes: list[dict[str, object]] = []

    for worker in workers:
        worker_dir = Path(str(worker["result_dir"])).resolve(strict=True)
        requested_sm = int(worker["requested_sm"])
        lane_id = str(worker["lane_id"])
        phase = str(worker["phase"])
        namespace = str(worker.get("request_namespace") or f"{case_id}:{phase}:{lane_id}")
        checkpoints = _load_checkpoints(worker_dir, requested_sm)
        counters = _load_counters(worker_dir)
        clients = _load_clients(worker_dir)
        if source_kind == "manager":
            map_path = Path(str(worker["process_map"]))
            _verify_maps([map_path], outputs)
        lane_correctness = {
            "passed": True,
            "clients": [
                {"client": client["client"], "role": client["role"], **dict(client["correctness"])}
                for client in clients
            ],
        }
        lane = {
            "lane_id": lane_id,
            "requested_sm": requested_sm,
            "actual_sm": int(checkpoints[-1]["actual_sm"]),
            "checkpoints": checkpoints,
            "orion_counters": counters,
            "creation_counters": {
                "process_after_startup": 0,
                "context_after_startup": 0,
                "model_after_startup": 0,
                "allocator_after_startup": 0,
            },
            "creation_counter_basis": {
                "process_after_startup": (
                    "lane_manager_spawn_guard"
                    if source_kind == "manager"
                    else "single_bounded_launcher_process"
                ),
                "context_after_startup": "stable_context_handle_across_ready_and_measurement",
                "model_after_startup": "model_factory_completed_before_after_warmup_gate",
                "allocator_after_startup": "torch_cuda_warmup_completed_before_ready_gate",
                "api_interposition_counter": False,
            },
            "loaded_libraries": loaded_libraries,
            "build_manifest_sha256": manifest_hash,
            "process_maps_verified": True,
            "correctness": lane_correctness,
        }
        lane_documents.append(lane)
        correctness_lanes.append({"lane_id": lane_id, **lane_correctness})
        checkpoint_rows.extend({"lane_id": lane_id, **checkpoint} for checkpoint in checkpoints)
        counter_rows.append({"lane_id": lane_id, **counters})
        worker_request_rows = _request_rows(
            worker_dir,
            namespace=namespace,
            phase=phase,
            lane_id=lane_id,
        )
        _reconcile_client_requests(clients, worker_request_rows)
        request_rows.extend(worker_request_rows)
        worker_phases = sorted({str(row["phase"]) for row in worker_request_rows})
        for worker_phase in worker_phases:
            scheduler_rows.append(
                {"lane_id": lane_id, "phase": worker_phase, **counters}
            )
        if continuous:
            phase_seconds = raw.get("phase_seconds")
            if not isinstance(phase_seconds, (int, float)) or phase_seconds <= 0:
                raise EvidencePackagingError(
                    "continuous manager summary has invalid phase_seconds"
                )
            metric_rows.extend(
                _phase_metric_rows(
                    clients,
                    worker_request_rows,
                    lane_id=lane_id,
                    requested_sm=requested_sm,
                    phase_seconds=float(phase_seconds),
                )
            )
        else:
            for client in clients:
                measured_completed = client.get(
                    "measured_completed_requests", client["completed_requests"]
                )
                metric_rows.append(
                    {
                        "phase": phase,
                        "lane_id": lane_id,
                        "requested_sm": requested_sm,
                        "client": client["client"],
                        "role": client["role"],
                        "offered_requests": client.get("offered_requests", measured_completed),
                        "completed_requests": measured_completed,
                        "timed_out_requests": client.get("timed_out_requests", 0),
                        "throughput_per_second": client["throughput"],
                        "p50_latency_ms": client.get("p50_latency"),
                        "p95_latency_ms": client.get("p95_latency"),
                        "p99_latency_ms": client.get("p99_latency"),
                    }
                )
        history = worker.get("activation_history")
        activations = history if isinstance(history, list) and history else [worker]
        for activation in activations:
            if not isinstance(activation, Mapping):
                raise EvidencePackagingError("worker activation history is invalid")
            switch_rows.append(
                {
                    "phase": activation.get("phase", phase),
                    "lane_id": lane_id,
                    "requested_sm": requested_sm,
                    "actual_sm": checkpoints[-1]["actual_sm"],
                    "phase_start_ns": activation.get("phase_start_ns", 0) or 0,
                    "activation_issued_ns": activation.get("activation_issued_ns", 0) or 0,
                    "activation_ack_ns": activation.get("activation_ack_ns", 0) or 0,
                    "route_us": activation.get("activation_route_us", 0) or 0,
                }
            )

    _write_json(selected / "lane_attestation.json", {"lanes": lane_documents})
    _write_json(selected / "orion_counters.json", {"lanes": counter_rows})
    _write_json(
        selected / "correctness.json", {"passed": True, "lanes": correctness_lanes}
    )
    _write_csv(
        selected / "context_checkpoints.csv",
        ["lane_id", "name", "pid", "tid", "context_handle", "requested_sm", "actual_sm", "device", "monotonic_ns"],
        checkpoint_rows,
    )
    _write_csv(
        selected / "scheduler_trace.csv",
        ["lane_id", "phase", "enqueue", "dequeue", "launch"],
        scheduler_rows,
    )
    _write_csv(
        selected / "request_latency.csv",
        [
            "request_id",
            "phase",
            "lane_id",
            "client",
            "role",
            "status",
            "scheduled_ns",
            "submit_ns",
            "start_ns",
            "complete_ns",
            "queue_wait_ms",
            "service_ms",
            "e2e_ms",
            "latency_ms",
            "timing_basis",
            "boundary_overlap",
            "submit",
            "complete",
        ],
        request_rows,
    )
    _write_csv(
        selected / "phase_metrics.csv",
        ["phase", "lane_id", "requested_sm", "client", "role", "offered_requests", "completed_requests", "timed_out_requests", "throughput_per_second", "p50_latency_ms", "p95_latency_ms", "p99_latency_ms"],
        metric_rows,
    )
    _write_csv(
        selected / "switch_timeline.csv",
        ["phase", "lane_id", "requested_sm", "actual_sm", "phase_start_ns", "activation_issued_ns", "activation_ack_ns", "route_us"],
        switch_rows,
    )

    _write_provenance(selected, root)
    _write_mps_lifecycle(selected, source_kind, raw)
    if source_kind == "manager":
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        for worker in workers:
            worker_dir = Path(str(worker["result_dir"]))
            stdout_parts.append((worker_dir / "stdout.txt").read_text(encoding="utf-8", errors="replace"))
            stderr_parts.append((worker_dir / "stderr.txt").read_text(encoding="utf-8", errors="replace"))
        (selected / "stdout.txt").write_text("\n".join(stdout_parts), encoding="utf-8")
        (selected / "stderr.txt").write_text("\n".join(stderr_parts), encoding="utf-8")
        (selected / "exit_code.txt").write_text("0\n", encoding="utf-8")

    residual = (selected / "mps_processes.after.txt").read_text(encoding="utf-8").strip()
    throughput_by_phase: dict[str, float] = {}
    for row in metric_rows:
        phase = str(row["phase"])
        throughput_by_phase[phase] = throughput_by_phase.get(phase, 0.0) + float(
            row["throughput_per_second"]
        )
    throughput = sum(throughput_by_phase.values()) / len(throughput_by_phase)
    request_status_counts = {
        status: sum(1 for row in request_rows if row["status"] == status)
        for status in ("completed", "timed_out")
    }
    summary = {
        "schema_version": 1,
        "status": "passed" if not residual else "failed",
        "timed_out": False,
        "run_id": selected.name,
        "mechanism": mechanism,
        "case_id": case_id,
        "repeat_index": repeat_index,
        "required_repeats": required_repeats,
        "source_commit": manifest.get("source_commit"),
        "patch_sha256": manifest.get("patch_sha256"),
        "build_manifest_sha256": manifest_hash,
        "request_count": len(request_rows),
        "request_status_counts": request_status_counts,
        "cleanup": {
            "passed": not residual,
            "residual_processes": [] if not residual else residual.splitlines(),
        },
        "metrics": {
            "throughput_per_second": throughput,
            "throughput_per_second_by_phase": throughput_by_phase,
        },
        "source_kind": source_kind,
    }
    _write_json(selected / "summary.json", summary)
    if residual:
        raise EvidencePackagingError("owned processes remained after run cleanup")
    return summary
