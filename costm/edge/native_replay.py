"""Materialize and optionally execute simulator-selected batches on eight GPUs."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
from statistics import fmean
import subprocess
import time
from typing import Mapping, Sequence

from costm.experiments.arrivals import Arrival, ArrivalSpec, write_explicit_manifest
from costm.experiments.metrics import jain_fairness, summarize_latencies

from .contracts import EdgeContract, EdgeNode
from .placement import PlacementPlan, validate_placement


MAPPING_FIELDS = (
    "batch_id",
    "node_id",
    "model_id",
    "sm",
    "items",
    "max_batch",
    "simulated_start_ms",
    "local_client_id",
    "local_request_id",
    "local_sequence",
)

BATCH_RECONCILIATION_FIELDS = (
    "batch_id",
    "node_id",
    "model_id",
    "items",
    "max_batch",
    "simulated_sm",
    "simulated_start_ms",
    "local_request_id",
    "native_scheduled_ns",
    "native_submit_ns",
    "native_start_ns",
    "native_complete_ns",
    "native_queue_wait_ms",
    "native_service_ms",
    "native_e2e_ms",
    "native_forced_switch_squads",
    "native_unrestricted_chunks",
    "native_nsp_squads",
    "native_semi_sp_squads",
)

REQUEST_RECONCILIATION_FIELDS = (
    "request_id",
    "ingress_node",
    "target_node",
    "model_id",
    "simulated_status",
    "hybrid_status",
    "batch_id",
    "arrival_ms",
    "deadline_ms",
    "simulated_sm",
    "simulated_e2e_ms",
    "simulated_within_slo",
    "pre_gpu_ms",
    "network_response_ms",
    "native_batch_queue_wait_ms",
    "native_batch_service_ms",
    "native_batch_e2e_ms",
    "hybrid_e2e_ms",
    "hybrid_within_slo",
    "offloaded",
)


class EdgeNativeReplayError(RuntimeError):
    """Raised when native replay cannot preserve simulated batch identity."""


@dataclass(frozen=True)
class NativeReplayOptions:
    mode: str = "adaptive"
    squad_kernels: int = 100
    be_only_kernels: int = 50
    hp_u_quantum_us: int = 2000
    be_u_quantum_us: int = 500
    max_hp_squads: int = 4
    context_handoff_us: float = 73.41
    timeout_seconds: float = 900.0


@dataclass(frozen=True)
class NativeReplayWorker:
    node: EdgeNode
    root: Path
    arrival: Path
    mapping: Path
    native_result: Path
    command: tuple[str, ...]


@dataclass(frozen=True)
class NativeReplayPlan:
    contract: EdgeContract
    result_dir: Path
    workers: tuple[NativeReplayWorker, ...]
    manifest: Path
    options: NativeReplayOptions


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, document: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_csv(
    path: Path,
    fields: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool):
        raise EdgeNativeReplayError(f"{field} must be numeric")
    try:
        selected = float(value)
    except (TypeError, ValueError) as error:
        raise EdgeNativeReplayError(f"{field} must be numeric") from error
    if not math.isfinite(selected):
        raise EdgeNativeReplayError(f"{field} must be finite")
    return selected


def _nonnegative_number(value: object, field: str) -> float:
    selected = _finite_number(value, field)
    if selected < 0.0:
        raise EdgeNativeReplayError(f"{field} must be nonnegative")
    return selected


def _integer(value: object, field: str) -> int:
    if isinstance(value, bool):
        raise EdgeNativeReplayError(f"{field} must be an integer")
    try:
        selected = int(str(value))
    except (TypeError, ValueError) as error:
        raise EdgeNativeReplayError(f"{field} must be an integer") from error
    if selected < 0:
        raise EdgeNativeReplayError(f"{field} must be nonnegative")
    return selected


def _boolean(value: object, field: str) -> bool:
    selected = str(value).strip().lower()
    if selected in {"true", "1"}:
        return True
    if selected in {"false", "0"}:
        return False
    raise EdgeNativeReplayError(f"{field} must be boolean")


def _latency(values: Sequence[float]) -> Mapping[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "maximum_ms": None,
        }
    summary = summarize_latencies(values)
    return {
        "count": summary["count"],
        "mean_ms": summary["mean"],
        "p50_ms": summary["p50"],
        "p95_ms": summary["p95"],
        "p99_ms": summary["p99"],
        "maximum_ms": summary["maximum"],
    }


def _model_binding(
    contract: EdgeContract,
    local_client: int,
    model_id: str,
    sm_choices: Sequence[int],
    hp_model: str,
) -> str:
    model = contract.model(model_id)
    restricted = tuple(
        sm for sm in sm_choices if sm < contract.nodes[0].physical_sm
    )
    if not restricted:
        available = tuple(
            sm
            for sm in model.sm_choices
            if sm < contract.nodes[0].physical_sm
        )
        if not available:
            raise EdgeNativeReplayError(
                f"{model_id} has no restricted context for adaptive replay"
            )
        restricted = (max(available),)
    fields = (
        str(local_client),
        "HP" if model_id == hp_model else "BE",
        os.fspath(model.artifact),
        os.fspath(model.profile),
        "|".join(str(sm) for sm in restricted),
    )
    if any("," in value for value in fields):
        raise EdgeNativeReplayError("native model binding contains a comma")
    return ",".join(fields)


def _command(
    contract: EdgeContract,
    binary: Path,
    bindings: Sequence[tuple[str, tuple[int, ...]]],
    arrival: Path,
    native_result: Path,
    options: NativeReplayOptions,
) -> tuple[str, ...]:
    hp_model = min(
        {model_id for model_id, _ in bindings},
        key=lambda model_id: (contract.model(model_id).deadline_ms, model_id),
    )
    command = [
        os.fspath(binary),
        "--arrival",
        os.fspath(arrival),
        "--result-dir",
        os.fspath(native_result),
        "--mode",
        options.mode,
    ]
    for local_client, (model_id, sm_choices) in enumerate(bindings):
        command.extend(
            (
                "--model",
                _model_binding(
                    contract, local_client, model_id, sm_choices, hp_model
                ),
            )
        )
    command.extend(
        (
            "--squad-kernels",
            str(options.squad_kernels),
            "--be-only-kernels",
            str(options.be_only_kernels),
            "--hp-u-quantum-us",
            str(options.hp_u_quantum_us),
            "--be-u-quantum-us",
            str(options.be_u_quantum_us),
            "--max-hp-squads",
            str(options.max_hp_squads),
            "--hp-policy",
            "auto",
            "--prefer-be-completion",
            "--ddl-aware",
            "--ddl-multiplier",
            "2.0",
            "--context-handoff-us",
            str(options.context_handoff_us),
            "--context-handoff-source",
            "timing-certificate",
            "--device",
            "0",
        )
    )
    return tuple(command)


def prepare_native_replay(
    contract: EdgeContract,
    placement: PlacementPlan,
    batch_rows: Sequence[Mapping[str, object]],
    result_dir: Path,
    native_binary: Path,
    *,
    options: NativeReplayOptions = NativeReplayOptions(),
) -> NativeReplayPlan:
    validate_placement(contract, placement)
    try:
        binary = native_binary.expanduser().resolve(strict=True)
    except OSError as error:
        raise EdgeNativeReplayError(f"native binary does not exist: {native_binary}") from error
    if not binary.is_file():
        raise EdgeNativeReplayError("native binary must be a file")
    selected = result_dir.expanduser().resolve(strict=False)
    try:
        selected.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise EdgeNativeReplayError(f"native replay directory already exists: {selected}") from error
    workers: list[NativeReplayWorker] = []
    seen_batches: set[str] = set()
    for node in contract.nodes:
        rows = sorted(
            (row for row in batch_rows if str(row.get("node_id")) == node.node_id),
            key=lambda row: (float(row["start_ms"]), str(row["batch_id"])),
        )
        if not rows:
            raise EdgeNativeReplayError(f"native replay has no batches for {node.node_id}")
        sm_by_model: dict[str, set[int]] = {}
        for row in rows:
            sm_by_model.setdefault(str(row["model_id"]), set()).add(int(row["sm"]))
        bindings = tuple(
            (model_id, tuple(sorted(sm_by_model[model_id])))
            for model_id in sorted(sm_by_model)
        )
        for model_id, sm_choices in bindings:
            if model_id not in placement.models_for_node(node.node_id):
                raise EdgeNativeReplayError(f"{node.node_id} does not host {model_id}")
            invalid = set(sm_choices) - set(contract.model(model_id).sm_choices)
            if invalid:
                raise EdgeNativeReplayError(
                    f"batch uses unprepared contexts for {model_id}: {sorted(invalid)}"
                )
        local_ids = {
            model_id: index for index, (model_id, _) in enumerate(bindings)
        }
        worker_root = selected / node.node_id
        worker_root.mkdir()
        duration = max(
            contract.workload.duration_seconds,
            max(float(row["start_ms"]) for row in rows) / 1000.0 + 1.0,
        )
        counts = {
            model_id: sum(str(row["model_id"]) == model_id for row in rows)
            for model_id, _ in bindings
        }
        specs = tuple(
            ArrivalSpec(
                client_id=local_id,
                rps=(counts[model_id] + 0.25) / duration,
                duration_seconds=duration,
                seed=contract.seed,
                distribution="rotating_hotspot",
            )
            for model_id, local_id in local_ids.items()
        )
        sequences = {model_id: 0 for model_id, _ in bindings}
        arrivals: list[Arrival] = []
        mappings: list[Mapping[str, object]] = []
        for row in rows:
            batch_id = str(row["batch_id"])
            if not batch_id or batch_id in seen_batches:
                raise EdgeNativeReplayError(f"duplicate native replay batch: {batch_id}")
            seen_batches.add(batch_id)
            model_id = str(row["model_id"])
            sm = int(row["sm"])
            local_client = local_ids[model_id]
            local_sequence = sequences[model_id]
            sequences[model_id] += 1
            local_request = f"client{local_client}-request{local_sequence:06d}"
            start_ms = float(row["start_ms"])
            arrivals.append(
                Arrival(local_request, local_client, local_sequence, start_ms / 1000.0)
            )
            mappings.append(
                {
                    "batch_id": batch_id,
                    "node_id": node.node_id,
                    "model_id": model_id,
                    "sm": sm,
                    "items": int(row["items"]),
                    "max_batch": int(row["max_batch"]),
                    "simulated_start_ms": start_ms,
                    "local_client_id": local_client,
                    "local_request_id": local_request,
                    "local_sequence": local_sequence,
                }
            )
        arrivals.sort(key=lambda row: (row.offset_seconds, row.client_id, row.sequence))
        arrival_path = worker_root / "arrivals.csv"
        write_explicit_manifest(arrival_path, specs, arrivals)
        mapping_path = worker_root / "batch_mapping.csv"
        with mapping_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=MAPPING_FIELDS)
            writer.writeheader()
            writer.writerows(mappings)
        native_result = worker_root / "native_result"
        command = _command(
            contract,
            binary,
            bindings,
            arrival_path,
            native_result,
            options,
        )
        _write_json(
            worker_root / "worker_plan.json",
            {
                "schema_version": 1,
                "node_id": node.node_id,
                "cuda_device": node.cuda_device,
                "batches": len(rows),
                "model_bindings": [
                    {
                        "model_id": model_id,
                        "simulated_sm_choices": list(sm_choices),
                        "native_restricted_sm_choices": [
                            sm
                            for sm in sm_choices
                            if sm < contract.nodes[0].physical_sm
                        ]
                        or [
                            max(
                                sm
                                for sm in contract.model(model_id).sm_choices
                                if sm < contract.nodes[0].physical_sm
                            )
                        ],
                    }
                    for model_id, sm_choices in bindings
                ],
                "arrival_sha256": _sha256(arrival_path),
                "mapping_sha256": _sha256(mapping_path),
                "command": list(command),
            },
        )
        workers.append(
            NativeReplayWorker(
                node=node,
                root=worker_root,
                arrival=arrival_path,
                mapping=mapping_path,
                native_result=native_result,
                command=command,
            )
        )
    manifest = selected / "native_replay_plan.json"
    _write_json(
        manifest,
        {
            "schema_version": 1,
            "kind": "costm_edge_native_replay_plan",
            "experiment_id": contract.experiment_id,
            "workers": [
                {
                    "node_id": worker.node.node_id,
                    "cuda_device": worker.node.cuda_device,
                    "worker_plan": os.fspath(worker.root.relative_to(selected) / "worker_plan.json"),
                }
                for worker in workers
            ],
            "batches": len(seen_batches),
        },
    )
    if len(workers) != 8:
        raise EdgeNativeReplayError("native replay must materialize eight workers")
    return NativeReplayPlan(contract, selected, tuple(workers), manifest, options)


def _mapping_rows(worker: NativeReplayWorker) -> tuple[dict[str, str], ...]:
    with worker.mapping.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != MAPPING_FIELDS:
            raise EdgeNativeReplayError(
                f"native batch mapping columns differ on {worker.node.node_id}"
            )
        rows = tuple(reader)
    identities = {row["local_request_id"] for row in rows}
    if len(identities) != len(rows):
        raise EdgeNativeReplayError(
            f"duplicate native batch identity on {worker.node.node_id}"
        )
    return rows


def _native_rows(worker: NativeReplayWorker) -> tuple[dict[str, str], ...]:
    path = worker.native_result / "request_latency.csv"
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fields = frozenset(reader.fieldnames or ())
        required = frozenset(
            (
                "request_id",
                "model",
                "scheduled_ns",
                "submit_ns",
                "start_ns",
                "complete_ns",
                "queue_wait_ms",
                "service_ms",
                "e2e_ms",
                "status",
                "warmup",
                "forced_switch_squads",
                "unrestricted_chunks",
                "nsp_squads",
                "semi_sp_squads",
            )
        )
        if not required <= fields:
            raise EdgeNativeReplayError(
                f"native request evidence columns differ on {worker.node.node_id}"
            )
        rows = tuple(
            row
            for row in reader
            if str(row.get("warmup", "")).strip().lower() == "false"
        )
    identities = {row["request_id"] for row in rows}
    if len(identities) != len(rows):
        raise EdgeNativeReplayError(
            f"duplicate native request identity on {worker.node.node_id}"
        )
    return rows


def _reconciled_batches(plan: NativeReplayPlan) -> tuple[dict[str, object], ...]:
    reconciled: list[dict[str, object]] = []
    batch_ids: set[str] = set()
    for worker in plan.workers:
        mappings = _mapping_rows(worker)
        native_rows = _native_rows(worker)
        mapping_by_local = {row["local_request_id"]: row for row in mappings}
        native_by_local = {row["request_id"]: row for row in native_rows}
        if set(mapping_by_local) != set(native_by_local):
            raise EdgeNativeReplayError(
                f"native request identities differ on {worker.node.node_id}"
            )
        for local_request_id, mapping in mapping_by_local.items():
            native = native_by_local[local_request_id]
            batch_id = mapping["batch_id"]
            if batch_id in batch_ids:
                raise EdgeNativeReplayError(f"duplicate reconciled batch: {batch_id}")
            batch_ids.add(batch_id)
            if native.get("status") != "completed":
                raise EdgeNativeReplayError(
                    f"native batch did not complete: {batch_id}"
                )
            if native.get("model") != mapping["model_id"]:
                raise EdgeNativeReplayError(
                    f"native batch model differs for {batch_id}"
                )
            timestamps = tuple(
                _integer(native[field], f"{batch_id} {field}")
                for field in (
                    "scheduled_ns",
                    "submit_ns",
                    "start_ns",
                    "complete_ns",
                )
            )
            if tuple(sorted(timestamps)) != timestamps:
                raise EdgeNativeReplayError(
                    f"native batch timestamps are not monotonic: {batch_id}"
                )
            queue_wait = _nonnegative_number(
                native["queue_wait_ms"], f"{batch_id} queue_wait_ms"
            )
            service = _nonnegative_number(
                native["service_ms"], f"{batch_id} service_ms"
            )
            e2e = _nonnegative_number(native["e2e_ms"], f"{batch_id} e2e_ms")
            timestamp_e2e = (timestamps[3] - timestamps[0]) / 1.0e6
            if not math.isclose(e2e, timestamp_e2e, rel_tol=0.0, abs_tol=1.0e-3):
                raise EdgeNativeReplayError(
                    f"native batch e2e differs from timestamps: {batch_id}"
                )
            reconciled.append(
                {
                    "batch_id": batch_id,
                    "node_id": mapping["node_id"],
                    "model_id": mapping["model_id"],
                    "items": _integer(mapping["items"], f"{batch_id} items"),
                    "max_batch": _integer(
                        mapping["max_batch"], f"{batch_id} max_batch"
                    ),
                    "simulated_sm": _integer(mapping["sm"], f"{batch_id} sm"),
                    "simulated_start_ms": _nonnegative_number(
                        mapping["simulated_start_ms"],
                        f"{batch_id} simulated_start_ms",
                    ),
                    "local_request_id": local_request_id,
                    "native_scheduled_ns": timestamps[0],
                    "native_submit_ns": timestamps[1],
                    "native_start_ns": timestamps[2],
                    "native_complete_ns": timestamps[3],
                    "native_queue_wait_ms": queue_wait,
                    "native_service_ms": service,
                    "native_e2e_ms": e2e,
                    "native_forced_switch_squads": _integer(
                        native["forced_switch_squads"],
                        f"{batch_id} forced_switch_squads",
                    ),
                    "native_unrestricted_chunks": _integer(
                        native["unrestricted_chunks"],
                        f"{batch_id} unrestricted_chunks",
                    ),
                    "native_nsp_squads": _integer(
                        native["nsp_squads"], f"{batch_id} nsp_squads"
                    ),
                    "native_semi_sp_squads": _integer(
                        native["semi_sp_squads"],
                        f"{batch_id} semi_sp_squads",
                    ),
                }
            )
    return tuple(
        sorted(
            reconciled,
            key=lambda row: (
                float(row["simulated_start_ms"]),
                str(row["node_id"]),
                str(row["batch_id"]),
            ),
        )
    )


def _request_group_metrics(
    rows: Sequence[Mapping[str, object]], duration_seconds: float
) -> Mapping[str, object]:
    completed = [row for row in rows if row["hybrid_status"] == "completed"]
    values = [float(row["hybrid_e2e_ms"]) for row in completed]
    met = sum(bool(row["hybrid_within_slo"]) for row in completed)
    return {
        "offered": len(rows),
        "completed": len(completed),
        "completion_rate": len(completed) / len(rows),
        "slo_met": met,
        "offered_slo_attainment": met / len(rows),
        "slo_goodput_rps": met / duration_seconds,
        "throughput_rps": len(completed) / duration_seconds,
        "latency": _latency(values),
    }


def reconcile_native_replay(
    plan: NativeReplayPlan,
    request_rows: Sequence[Mapping[str, object]],
) -> tuple[Path, Path, Path]:
    """Join native batch evidence to every offered simulator request, fail closed."""

    batches = _reconciled_batches(plan)
    batch_by_id = {str(row["batch_id"]): row for row in batches}
    if not request_rows:
        raise EdgeNativeReplayError("native request reconciliation is empty")
    references = {batch_id: 0 for batch_id in batch_by_id}
    seen_requests: set[str] = set()
    requests: list[dict[str, object]] = []
    for raw in request_rows:
        request_id = str(raw.get("request_id", ""))
        if not request_id or request_id in seen_requests:
            raise EdgeNativeReplayError("simulated request identities do not reconcile")
        seen_requests.add(request_id)
        status = str(raw.get("status", ""))
        if status not in {"completed", "timed_out", "rejected"}:
            raise EdgeNativeReplayError(
                f"simulated request has invalid terminal status: {request_id}"
            )
        batch_id = str(raw.get("batch_id", ""))
        arrival = _nonnegative_number(raw["arrival_ms"], f"{request_id} arrival_ms")
        response = _nonnegative_number(
            raw["network_response_ms"], f"{request_id} network_response_ms"
        )
        deadline = _nonnegative_number(
            raw["deadline_ms"], f"{request_id} deadline_ms"
        )
        simulated_e2e = _nonnegative_number(
            raw["e2e_ms"], f"{request_id} e2e_ms"
        )
        simulated_within = _boolean(
            raw["within_slo"], f"{request_id} within_slo"
        )
        offloaded = _boolean(raw["offloaded"], f"{request_id} offloaded")
        if status != "completed":
            if batch_id or raw.get("batch_start_ms", "") not in {"", None}:
                raise EdgeNativeReplayError(
                    f"non-completed simulator request has a native batch: {request_id}"
                )
            requests.append(
                {
                    "request_id": request_id,
                    "ingress_node": raw["ingress_node"],
                    "target_node": raw["target_node"],
                    "model_id": raw["model_id"],
                    "simulated_status": status,
                    "hybrid_status": status,
                    "batch_id": "",
                    "arrival_ms": arrival,
                    "deadline_ms": deadline,
                    "simulated_sm": "",
                    "simulated_e2e_ms": simulated_e2e,
                    "simulated_within_slo": simulated_within,
                    "pre_gpu_ms": "",
                    "network_response_ms": response,
                    "native_batch_queue_wait_ms": "",
                    "native_batch_service_ms": "",
                    "native_batch_e2e_ms": "",
                    "hybrid_e2e_ms": "",
                    "hybrid_within_slo": False,
                    "offloaded": offloaded,
                }
            )
            continue
        try:
            batch = batch_by_id[batch_id]
        except KeyError as error:
            raise EdgeNativeReplayError(
                f"simulated request references an unknown native batch: {request_id}"
            ) from error
        if str(raw.get("model_id")) != batch["model_id"]:
            raise EdgeNativeReplayError(
                f"simulated request model differs from native batch: {request_id}"
            )
        references[batch_id] += 1
        batch_start = _nonnegative_number(
            raw["batch_start_ms"], f"{request_id} batch_start_ms"
        )
        if not math.isclose(
            batch_start,
            float(batch["simulated_start_ms"]),
            rel_tol=0.0,
            abs_tol=1.0e-6,
        ):
            raise EdgeNativeReplayError(
                f"simulated request batch start differs: {request_id}"
            )
        if _integer(raw["sm"], f"{request_id} sm") != int(batch["simulated_sm"]):
            raise EdgeNativeReplayError(
                f"simulated request SM differs from native mapping: {request_id}"
            )
        pre_gpu = batch_start - arrival
        if pre_gpu < -1.0e-6:
            raise EdgeNativeReplayError(
                f"simulated request starts before arrival: {request_id}"
            )
        pre_gpu = max(0.0, pre_gpu)
        native_e2e = float(batch["native_e2e_ms"])
        hybrid_e2e = pre_gpu + native_e2e + response
        requests.append(
            {
                "request_id": request_id,
                "ingress_node": raw["ingress_node"],
                "target_node": raw["target_node"],
                "model_id": raw["model_id"],
                "simulated_status": status,
                "hybrid_status": "completed",
                "batch_id": batch_id,
                "arrival_ms": arrival,
                "deadline_ms": deadline,
                "simulated_sm": batch["simulated_sm"],
                "simulated_e2e_ms": simulated_e2e,
                "simulated_within_slo": simulated_within,
                "pre_gpu_ms": pre_gpu,
                "network_response_ms": response,
                "native_batch_queue_wait_ms": batch["native_queue_wait_ms"],
                "native_batch_service_ms": batch["native_service_ms"],
                "native_batch_e2e_ms": native_e2e,
                "hybrid_e2e_ms": hybrid_e2e,
                "hybrid_within_slo": hybrid_e2e <= deadline,
                "offloaded": offloaded,
            }
        )
    for batch_id, count in references.items():
        if count != int(batch_by_id[batch_id]["items"]):
            raise EdgeNativeReplayError(
                f"native batch item count differs for {batch_id}: {count}"
            )
    requests.sort(key=lambda row: (float(row["arrival_ms"]), str(row["request_id"])))
    duration = plan.contract.workload.duration_seconds
    overall = _request_group_metrics(requests, duration)
    per_model = {
        model_id: _request_group_metrics(
            [row for row in requests if row["model_id"] == model_id], duration
        )
        for model_id in sorted({str(row["model_id"]) for row in requests})
    }
    simulated_values = [
        float(row["simulated_e2e_ms"])
        for row in requests
        if row["simulated_status"] == "completed"
    ]
    simulated_met = sum(bool(row["simulated_within_slo"]) for row in requests)
    batch_path = plan.result_dir / "native_batch_reconciliation.csv"
    request_path = plan.result_dir / "native_request_reconciliation.csv"
    metrics_path = plan.result_dir / "native_replay_metrics.json"
    _write_csv(batch_path, BATCH_RECONCILIATION_FIELDS, batches)
    _write_csv(request_path, REQUEST_RECONCILIATION_FIELDS, requests)
    _write_json(
        metrics_path,
        {
            "schema_version": 1,
            "kind": "costm_edge_hardware_in_the_loop_metrics",
            "experiment_id": plan.contract.experiment_id,
            "duration_seconds": duration,
            "method": (
                "simulated arrival/routing/batching delay plus native batch e2e "
                "plus simulated response-network delay"
            ),
            "overall": overall,
            "per_model": per_model,
            "model_slo_fairness": jain_fairness(
                [
                    float(row["offered_slo_attainment"])
                    for row in per_model.values()
                ]
            ),
            "simulator_reference": {
                "offered_slo_attainment": simulated_met / len(requests),
                "latency": _latency(simulated_values),
            },
            "native_batches": {
                "offered": len(batches),
                "completed": len(batches),
                "completion_rate": 1.0,
                "queue_wait_mean_ms": fmean(
                    float(row["native_queue_wait_ms"]) for row in batches
                ),
                "service_latency": _latency(
                    [float(row["native_service_ms"]) for row in batches]
                ),
                "e2e_latency": _latency(
                    [float(row["native_e2e_ms"]) for row in batches]
                ),
            },
            "validation": {
                "all_workers": len(plan.workers) == 8,
                "exact_batch_identity": True,
                "exact_request_identity": True,
                "batch_item_counts_match": True,
                "all_native_batches_completed": True,
            },
            "evidence": {
                "plan": {
                    "path": os.fspath(plan.manifest),
                    "sha256": _sha256(plan.manifest),
                },
                "batch_reconciliation": {
                    "path": os.fspath(batch_path),
                    "sha256": _sha256(batch_path),
                },
                "request_reconciliation": {
                    "path": os.fspath(request_path),
                    "sha256": _sha256(request_path),
                },
                "native_request_files": [
                    {
                        "node_id": worker.node.node_id,
                        "path": os.fspath(
                            worker.native_result / "request_latency.csv"
                        ),
                        "sha256": _sha256(
                            worker.native_result / "request_latency.csv"
                        ),
                    }
                    for worker in plan.workers
                ],
            },
        },
    )
    return batch_path, request_path, metrics_path


class _MPSDaemon:
    def __init__(self, worker: NativeReplayWorker) -> None:
        token = secrets.token_hex(5)
        self.root = Path("/tmp") / (
            f"costm_edge_mps_{os.getpid()}_{worker.node.cuda_device}_{token}"
        )
        self.pipe = self.root / "pipe"
        self.log = self.root / "log"
        self.evidence = worker.root / "mps_evidence"
        self.cuda_device = str(worker.node.cuda_device)
        self.started = False

    def daemon_environment(self) -> dict[str, str]:
        return {
            "CUDA_VISIBLE_DEVICES": self.cuda_device,
            "CUDA_MPS_PIPE_DIRECTORY": os.fspath(self.pipe),
            "CUDA_MPS_LOG_DIRECTORY": os.fspath(self.log),
        }

    def worker_environment(self) -> dict[str, str]:
        selected = self.daemon_environment()
        selected["CUDA_VISIBLE_DEVICES"] = "0"
        return selected

    def _control(self, arguments: Sequence[str], input_text: str | None = None):
        environment = dict(os.environ)
        environment.update(self.daemon_environment())
        return subprocess.run(
            arguments,
            input=input_text,
            text=True,
            capture_output=True,
            check=False,
            timeout=20,
            env=environment,
        )

    def start(self) -> None:
        if self.root.parent != Path("/tmp") or not self.root.name.startswith(
            f"costm_edge_mps_{os.getpid()}_"
        ):
            raise EdgeNativeReplayError(f"unsafe MPS root: {self.root}")
        self.pipe.mkdir(parents=True, exist_ok=False)
        self.log.mkdir()
        self.evidence.mkdir()
        completed = self._control(("nvidia-cuda-mps-control", "-d"))
        (self.evidence / "start.stdout.txt").write_text(completed.stdout, encoding="utf-8")
        (self.evidence / "start.stderr.txt").write_text(completed.stderr, encoding="utf-8")
        if completed.returncode != 0:
            raise EdgeNativeReplayError(f"MPS start failed on GPU {self.cuda_device}")
        self.started = True

    def stop(self) -> None:
        failure = None
        if self.started:
            completed = self._control(("nvidia-cuda-mps-control",), "quit\n")
            (self.evidence / "stop.stdout.txt").write_text(completed.stdout, encoding="utf-8")
            (self.evidence / "stop.stderr.txt").write_text(completed.stderr, encoding="utf-8")
            if completed.returncode != 0:
                failure = EdgeNativeReplayError(f"MPS stop failed on GPU {self.cuda_device}")
        self.started = False
        if self.log.is_dir():
            shutil.copytree(self.log, self.evidence / "daemon_logs", dirs_exist_ok=True)
        if self.root.is_dir() and self.root.parent == Path("/tmp") and self.root.name.startswith(
            f"costm_edge_mps_{os.getpid()}_"
        ):
            shutil.rmtree(self.root)
        if failure is not None:
            raise failure


def run_native_replay(
    plan: NativeReplayPlan,
    request_rows: Sequence[Mapping[str, object]] | None = None,
) -> Path:
    """Launch all eight workers concurrently under isolated per-device MPS daemons."""

    daemons: list[_MPSDaemon] = []
    processes: list[tuple[NativeReplayWorker, subprocess.Popen[str], object, object]] = []
    deadline = time.monotonic() + plan.options.timeout_seconds
    primary: BaseException | None = None
    try:
        for worker in plan.workers:
            daemon = _MPSDaemon(worker)
            daemon.start()
            daemons.append(daemon)
        for worker, daemon in zip(plan.workers, daemons, strict=True):
            stdout = (worker.root / "worker.stdout.txt").open("w", encoding="utf-8")
            stderr = (worker.root / "worker.stderr.txt").open("w", encoding="utf-8")
            environment = dict(os.environ)
            environment.update(daemon.worker_environment())
            process = subprocess.Popen(
                worker.command,
                stdout=stdout,
                stderr=stderr,
                text=True,
                env=environment,
            )
            processes.append((worker, process, stdout, stderr))
        results = []
        for worker, process, stdout, stderr in processes:
            remaining = max(0.1, deadline - time.monotonic())
            try:
                returncode = process.wait(timeout=remaining)
            except subprocess.TimeoutExpired as error:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                raise EdgeNativeReplayError(
                    f"native replay timed out on {worker.node.node_id}"
                ) from error
            stdout.close()
            stderr.close()
            results.append(
                {
                    "node_id": worker.node.node_id,
                    "cuda_device": worker.node.cuda_device,
                    "returncode": returncode,
                    "request_latency": os.fspath(
                        worker.native_result / "request_latency.csv"
                    ),
                    "request_latency_exists": (
                        worker.native_result / "request_latency.csv"
                    ).is_file(),
                }
            )
        if any(row["returncode"] != 0 or not row["request_latency_exists"] for row in results):
            raise EdgeNativeReplayError("one or more native replay workers failed")
        reconciliation = None
        if request_rows is not None:
            batch_path, request_path, metrics_path = reconcile_native_replay(
                plan, request_rows
            )
            reconciliation = {
                "batch_path": os.fspath(batch_path),
                "batch_sha256": _sha256(batch_path),
                "request_path": os.fspath(request_path),
                "request_sha256": _sha256(request_path),
                "metrics_path": os.fspath(metrics_path),
                "metrics_sha256": _sha256(metrics_path),
            }
        summary = plan.result_dir / "native_replay_summary.json"
        _write_json(
            summary,
            {
                "schema_version": 2,
                "kind": "costm_edge_native_replay_result",
                "workers": results,
                "all_workers_succeeded": True,
                "reconciliation": reconciliation,
            },
        )
        return summary
    except BaseException as error:
        primary = error
        raise
    finally:
        for _, process, stdout, stderr in processes:
            if process.poll() is None:
                process.terminate()
            if not stdout.closed:
                stdout.close()
            if not stderr.closed:
                stderr.close()
        failures = []
        for daemon in reversed(daemons):
            try:
                daemon.stop()
            except EdgeNativeReplayError as error:
                failures.append(str(error))
        if failures and primary is None:
            raise EdgeNativeReplayError("; ".join(failures))


__all__ = (
    "BATCH_RECONCILIATION_FIELDS",
    "EdgeNativeReplayError",
    "MAPPING_FIELDS",
    "NativeReplayOptions",
    "NativeReplayPlan",
    "NativeReplayWorker",
    "REQUEST_RECONCILIATION_FIELDS",
    "prepare_native_replay",
    "reconcile_native_replay",
    "run_native_replay",
)
