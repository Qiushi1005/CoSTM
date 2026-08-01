"""Persistent evidence writer for edge simulation runs."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping, Sequence

from .contracts import EdgeContract
from .metrics import summarize_edge_result
from .simulator import EdgeSimulationResult


REQUEST_FIELDS = (
    "request_id",
    "ingress_node",
    "target_node",
    "model_id",
    "load_tier",
    "arrival_ms",
    "absolute_deadline_ms",
    "deadline_ms",
    "status",
    "route_reason",
    "offloaded",
    "route_snapshot_age_ms",
    "network_request_ms",
    "enqueue_ms",
    "batch_ready_ms",
    "batch_wait_ms",
    "batch_id",
    "batch_start_ms",
    "queue_wait_ms",
    "sm",
    "gpu_complete_ms",
    "network_response_ms",
    "response_ms",
    "e2e_ms",
    "predicted_e2e_ms",
    "actual_slowdown",
    "within_slo",
)

ROUTING_FIELDS = (
    "request_id",
    "ingress_node",
    "model_id",
    "candidate_node",
    "selected",
    "local",
    "reason",
    "snapshot_age_ms",
    "network_request_ms",
    "batch_wait_ms",
    "queue_wait_ms",
    "service_ms",
    "context_switch_ms",
    "interference",
    "externality",
    "network_response_ms",
    "predicted_e2e_ms",
    "deadline_ms",
    "within_slo",
)

BATCH_FIELDS = (
    "batch_id",
    "node_id",
    "model_id",
    "request_ids",
    "items",
    "max_batch",
    "fill_ratio",
    "dispatch_reason",
    "sm",
    "start_ms",
    "isolated_service_ms",
    "context_switch_ms",
    "predicted_interference",
    "predicted_tail_interference",
    "interference_provenance",
    "complete_ms",
    "actual_duration_ms",
    "mean_slowdown",
)

RESOURCE_FIELDS = (
    "event",
    "time_ms",
    "node_id",
    "batch_id",
    "model_id",
    "sm",
    "active_sm",
    "free_sm",
    "running_batches",
    "old_sm",
    "new_sm",
)


class EdgeEvidenceError(RuntimeError):
    """Raised when result evidence cannot be written atomically."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _write_json(path: Path, document: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_edge_evidence(
    contract: EdgeContract,
    result: EdgeSimulationResult,
    result_dir: Path,
    *,
    duration_seconds: float,
    wall_time_seconds: float,
    inputs: Mapping[str, Path],
    run_metadata: Mapping[str, object] | None = None,
) -> tuple[Path, ...]:
    selected = result_dir.expanduser().resolve(strict=False)
    try:
        selected.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise EdgeEvidenceError(f"result directory already exists: {selected}") from error
    resolved_inputs: dict[str, Path] = {}
    for name, path in inputs.items():
        try:
            resolved_inputs[name] = path.expanduser().resolve(strict=True)
        except OSError as error:
            raise EdgeEvidenceError(f"input does not exist: {name}={path}") from error
    request_path = selected / "request_events.csv"
    routing_path = selected / "routing_decisions.csv"
    batch_path = selected / "batch_events.csv"
    resource_path = selected / "resource_events.csv"
    state_path = selected / "node_state_events.jsonl"
    summary_path = selected / "summary.json"
    manifest_path = selected / "manifest.json"
    _write_csv(request_path, REQUEST_FIELDS, result.request_rows)
    _write_csv(routing_path, ROUTING_FIELDS, result.routing_rows)
    _write_csv(batch_path, BATCH_FIELDS, result.batch_rows)
    _write_csv(resource_path, RESOURCE_FIELDS, result.resource_rows)
    temporary_state = state_path.with_suffix(state_path.suffix + ".tmp")
    with temporary_state.open("w", encoding="utf-8") as output:
        for row in result.state_rows:
            output.write(json.dumps(row, allow_nan=False, sort_keys=True, separators=(",", ":")))
            output.write("\n")
    temporary_state.replace(state_path)
    summary = summarize_edge_result(
        contract,
        result.request_rows,
        result.batch_rows,
        result.resource_rows,
        result.routing_rows,
        duration_seconds=duration_seconds,
        wall_time_seconds=wall_time_seconds,
    )
    _write_json(summary_path, summary)
    outputs = (
        request_path,
        routing_path,
        batch_path,
        resource_path,
        state_path,
        summary_path,
    )
    _write_json(
        manifest_path,
        {
            "schema_version": 1,
            "kind": "costm_edge_run_manifest",
            "experiment_id": contract.experiment_id,
            "inputs": {
                name: {"basename": path.name, "sha256": _sha256(path)}
                for name, path in sorted(resolved_inputs.items())
            },
            "outputs": [
                {
                    "path": os.fspath(path.relative_to(selected)),
                    "sha256": _sha256(path),
                }
                for path in outputs
            ],
            "request_rows": len(result.request_rows),
            "routing_rows": len(result.routing_rows),
            "batch_rows": len(result.batch_rows),
            "resource_rows": len(result.resource_rows),
            "state_rows": len(result.state_rows),
            "run_metadata": {} if run_metadata is None else dict(run_metadata),
        },
    )
    return (*outputs, manifest_path)


__all__ = (
    "BATCH_FIELDS",
    "EdgeEvidenceError",
    "REQUEST_FIELDS",
    "RESOURCE_FIELDS",
    "ROUTING_FIELDS",
    "write_edge_evidence",
)
