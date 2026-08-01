"""Open-loop N-way experiments for model-owned VMM Context pools."""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import secrets
import statistics
import threading
import time
from typing import Mapping, Sequence

from costm.experiments.arrivals import Arrival, read_manifest, read_manifest_metadata
from costm.experiments.cases import MatrixManifest, load_matrix_manifest
from costm.experiments.resources import ResourceSampler
from costm.runtime.lane_manager import IsolatedMPS
from costm.spatial.config import (
    ExperimentPlan,
    ModelPlanSpec,
    build_plan,
    input_activation,
    runtime_environment,
)
from costm.spatial.deployment import load_parameter_deployment
from costm.spatial.experiment import write_json
from costm.spatial.squad_scheduler import SquadDispatch, SquadScheduler
from costm.spatial.supervisor import ModelContextPool, SegmentPlan


COSTM_ROOT = Path(__file__).resolve().parents[2]
REQUEST_FIELDS = (
    "request_id",
    "client",
    "task_id",
    "role",
    "model",
    "bundle_model",
    "bundle_id",
    "batch_size",
    "status",
    "warmup",
    "scheduled_ns",
    "submit_ns",
    "start_ns",
    "complete_ns",
    "admission_delay_ms",
    "queue_wait_ms",
    "service_ms",
    "e2e_ms",
    "switch_direction",
    "switch_overhead_ms",
    "vmm_publish_ms",
    "vmm_consume_ms",
    "prefix_execution_ms",
    "suffix_execution_ms",
    "output_sha_match",
    "source_context",
    "target_context",
    "source_context_mode",
    "target_context_mode",
    "source_sm",
    "target_sm",
    "prefix_grant_id",
    "prefix_grant_wait_ms",
    "prefix_budget_used_sm",
    "prefix_budget_restricted_sm",
    "prefix_unrestricted_contenders",
    "prefix_active_grants_json",
    "suffix_grant_id",
    "suffix_grant_wait_ms",
    "suffix_budget_used_sm",
    "suffix_budget_restricted_sm",
    "suffix_unrestricted_contenders",
    "suffix_active_grants_json",
    "sm_budget_valid",
)

SM_BUDGET_FIELDS = (
    "request_id",
    "task_id",
    "squad_index",
    "grant_id",
    "grant_mode",
    "grant_sm",
    "queued_ns",
    "acquired_ns",
    "released_ns",
    "wait_ms",
    "execution_ms",
    "budget_sequence",
    "budget_total_sm",
    "budget_used_sm",
    "budget_remaining_sm",
    "budget_mode",
    "budget_restricted_sm",
    "budget_unrestricted_contenders",
    "active_grants_json",
    "budget_valid",
)


class ContextPoolMatrixError(RuntimeError):
    """Raised when an N-way Context-pool run cannot reconcile its evidence."""


@dataclass(frozen=True)
class ContextClient:
    client_id: int
    task_id: str
    role: str
    source_arch: str
    model: ModelPlanSpec
    profiles: tuple[int, int]
    pool: ModelContextPool
    cache_id: str
    reference_sha256: str


@dataclass(frozen=True)
class ContextMatrixSpec:
    scale: str
    matrix_path: Path
    matrix: MatrixManifest
    plan: ExperimentPlan
    native_library: Path
    model_mapping: Mapping[str, str]
    model_profiles: Mapping[str, tuple[int, int]]
    mechanism: str
    transition_policy: str


def _client_model_evidence(client: ContextClient) -> dict[str, object]:
    return {
        "model": client.source_arch,
        "bundle_model": client.model.model_id,
        "bundle_id": client.model.bundle_id,
        "batch_size": client.model.batch_size,
    }


def _read_object(path: Path) -> Mapping[str, object]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, Mapping):
        raise ContextPoolMatrixError(f"configuration must be an object: {path}")
    return document


def _canonical_model_name(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def _validate_matrix_bundle_contracts(
    matrix: MatrixManifest,
    plan: ExperimentPlan,
    model_mapping: Mapping[str, str],
) -> None:
    model_lookup = {model.model_id: model for model in plan.models}
    for client in matrix.clients:
        catalog_id = model_mapping[client.arch]
        try:
            model = model_lookup[catalog_id]
        except KeyError as error:
            raise ContextPoolMatrixError(
                f"client {client.client_id} maps to unresolved catalog model {catalog_id}"
            ) from error
        if _canonical_model_name(client.arch) != _canonical_model_name(
            model.model_name
        ):
            raise ContextPoolMatrixError(
                f"client {client.client_id} model mismatch: matrix arch "
                f"{client.arch!r}, bundle model {model.model_name!r} "
                f"({model.bundle_id})"
            )
        if model.batch_size is None:
            raise ContextPoolMatrixError(
                f"client {client.client_id} bundle {model.bundle_id} has no batch contract"
            )
        if client.batchsize != model.batch_size:
            raise ContextPoolMatrixError(
                f"client {client.client_id} batch mismatch: matrix batch "
                f"{client.batchsize}, bundle batch {model.batch_size} "
                f"({model.bundle_id})"
            )


def load_context_matrix_spec(config_path: Path, scale: str) -> ContextMatrixSpec:
    selected = config_path.expanduser().resolve(strict=True)
    document = _read_object(selected)
    if document.get("schema_version") != 1:
        raise ContextPoolMatrixError("context comparison schema_version must be 1")
    scales = document.get("scales")
    if not isinstance(scales, Mapping) or not isinstance(scales.get(scale), Mapping):
        raise ContextPoolMatrixError(f"unknown Context-pool scale: {scale}")
    scale_row = scales[scale]
    base = selected.parent

    def resolve(value: object, owner: str) -> Path:
        if not isinstance(value, str) or not value:
            raise ContextPoolMatrixError(f"{owner} must be a path")
        path = Path(value).expanduser()
        return (path if path.is_absolute() else base / path).resolve(strict=True)

    matrix_path = resolve(scale_row.get("matrix"), "matrix")
    spatial_config = resolve(document.get("spatial_config"), "spatial_config")
    native_library = resolve(document.get("native_library"), "native_library")
    profiles = scale_row.get("profiles")
    if not isinstance(profiles, list) or len(profiles) != 2:
        raise ContextPoolMatrixError("scale profiles must contain exactly two values")
    mechanism = scale_row.get("mechanism", "context_pool_vmm")
    if mechanism not in {"context_pool_vmm", "costm_bless_transition"}:
        raise ContextPoolMatrixError("scale mechanism is unsupported")
    transition_policy = scale_row.get(
        "transition_policy", "bidirectional_restricted"
    )
    if transition_policy not in {
        "bidirectional_restricted",
        "restricted_to_unrestricted",
    }:
        raise ContextPoolMatrixError("scale transition_policy is unsupported")
    if mechanism == "costm_bless_transition" and transition_policy != "restricted_to_unrestricted":
        raise ContextPoolMatrixError(
            "costm_bless_transition requires restricted_to_unrestricted"
        )
    mapping = document.get("model_mapping")
    if not isinstance(mapping, Mapping) or not all(
        isinstance(key, str)
        and bool(key)
        and isinstance(value, str)
        and bool(value)
        for key, value in mapping.items()
    ):
        raise ContextPoolMatrixError("model_mapping must map source names to catalog IDs")
    matrix = load_matrix_manifest(matrix_path)
    raw_model_profiles = scale_row.get("model_profiles", {})
    if not isinstance(raw_model_profiles, Mapping):
        raise ContextPoolMatrixError("scale model_profiles must be an object")
    normalized_profiles: dict[str, tuple[int, int]] = {}
    for client in matrix.clients:
        raw_pair = raw_model_profiles.get(client.arch, profiles)
        if (
            not isinstance(raw_pair, list)
            or len(raw_pair) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in raw_pair
            )
            or raw_pair[0] == raw_pair[1]
        ):
            raise ContextPoolMatrixError(
                f"model profile pair is invalid for {client.arch}"
            )
        pair = (int(raw_pair[0]), int(raw_pair[1]))
        if transition_policy == "restricted_to_unrestricted" and not (
            pair[0] < 80 and pair[1] == 80
        ):
            raise ContextPoolMatrixError(
                f"V100 restricted_to_unrestricted profile is invalid for {client.arch}"
            )
        normalized_profiles[client.arch] = pair
    try:
        selected_models = tuple(dict.fromkeys(str(mapping[c.arch]) for c in matrix.clients))
    except KeyError as error:
        raise ContextPoolMatrixError(f"no compiled model for {error.args[0]}") from error
    plan_profiles = tuple(
        sorted({profile for pair in normalized_profiles.values() for profile in pair})
    )
    plan = build_plan(
        spatial_config,
        selected_models=selected_models,
        repeats_override=1,
        backend_override="vmm_shared_d2d",
        profiles_override=plan_profiles,
    )
    normalized_mapping = {str(key): str(value) for key, value in mapping.items()}
    _validate_matrix_bundle_contracts(matrix, plan, normalized_mapping)
    return ContextMatrixSpec(
        scale=scale,
        matrix_path=matrix_path,
        matrix=matrix,
        plan=plan,
        native_library=native_library,
        model_mapping=normalized_mapping,
        model_profiles=normalized_profiles,
        mechanism=str(mechanism),
        transition_policy=str(transition_policy),
    )


def expected_arrival_path(arrival_root: Path, load: str, repeat: int) -> Path:
    return arrival_root / "inputs" / "static" / load / f"repeat_{repeat:02d}.csv"


def validate_arrivals(
    matrix: MatrixManifest,
    path: Path,
    *,
    load: str,
    repeat: int,
) -> tuple[Arrival, ...]:
    arrivals = read_manifest(path)
    metadata = read_manifest_metadata(path)
    load_spec = next((row for row in matrix.loads if row.name == load), None)
    if load_spec is None or repeat not in matrix.repeats:
        raise ContextPoolMatrixError("arrival case is absent from the matrix")
    repeat_index = matrix.repeats.index(repeat)
    if metadata.get("client_count") != len(matrix.clients):
        raise ContextPoolMatrixError("arrival client count differs from the matrix")
    if float(metadata.get("measurement_seconds", -1)) != matrix.measurement_seconds:
        raise ContextPoolMatrixError("arrival measurement duration differs from the matrix")
    if float(metadata.get("drain_seconds", -1)) != matrix.drain_seconds:
        raise ContextPoolMatrixError("arrival drain duration differs from the matrix")
    specs = metadata.get("specs")
    if not isinstance(specs, list) or len(specs) != len(matrix.clients):
        raise ContextPoolMatrixError("arrival specs differ from the matrix")
    for client_id, (row, rate) in enumerate(
        zip(specs, load_spec.rps_by_client, strict=True)
    ):
        if not isinstance(row, Mapping):
            raise ContextPoolMatrixError("arrival spec is not an object")
        if (
            row.get("client_id") != client_id
            or float(row.get("rps", -1)) != rate
            or row.get("seed") != matrix.seeds[repeat_index]
        ):
            raise ContextPoolMatrixError("arrival rate or seed differs from the matrix")
    return arrivals


def _timed_out_row(
    client: ContextClient,
    arrival: Arrival,
    scheduled_ns: int,
    submit_ns: int | str,
) -> dict[str, object]:
    row: dict[str, object] = {field: "" for field in REQUEST_FIELDS}
    row.update({
        "request_id": arrival.request_id,
        "client": client.client_id,
        "task_id": client.task_id,
        "role": client.role,
        **_client_model_evidence(client),
        "status": "timed_out",
        "warmup": False,
        "scheduled_ns": scheduled_ns,
        "submit_ns": submit_ns,
        "start_ns": "",
        "complete_ns": "",
        "admission_delay_ms": (
            (submit_ns - scheduled_ns) / 1e6 if isinstance(submit_ns, int) else ""
        ),
    })
    return row


def _execute_client(
    client: ContextClient,
    arrivals: Sequence[Arrival],
    *,
    common_start_ns: int,
    drain_deadline_ns: int,
    transition_policy: str,
    timeout: float,
    scheduler: SquadScheduler,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    low, high = client.profiles
    for position, arrival in enumerate(arrivals):
        scheduled_ns = common_start_ns + int(arrival.offset_seconds * 1e9)
        wait_ns = scheduled_ns - time.monotonic_ns()
        if wait_ns > 0:
            time.sleep(wait_ns / 1e9)
        submit_ns = time.monotonic_ns()
        if submit_ns >= drain_deadline_ns:
            rows.extend(
                _timed_out_row(
                    client,
                    pending,
                    common_start_ns + int(pending.offset_seconds * 1e9),
                    submit_ns if pending is arrival else "",
                )
                for pending in arrivals[position:]
            )
            break
        source, target = (
            (low, high)
            if transition_policy == "restricted_to_unrestricted"
            else ((low, high) if arrival.sequence % 2 == 0 else (high, low))
        )
        start_ns = time.monotonic_ns()
        execution = client.pool.run_vmm_plan(
            request_id=f"{client.task_id}:{arrival.request_id}",
            input_cache_id=client.cache_id,
            plan=(
                SegmentPlan(source, 0, client.model.split_unit),
                SegmentPlan(target, client.model.split_unit, client.model.unit_count),
            ),
            timeout=timeout,
            scheduler=scheduler,
            grant_owner=client.task_id,
        )
        complete_ns = time.monotonic_ns()
        segments = tuple(execution["segments"])
        output = execution["final_output"]
        publish_ns = int(segments[0].get("vmm_publish_ns", 0))
        consume_ns = int(segments[1].get("vmm_consume_ns", 0))
        completed = complete_ns <= drain_deadline_ns
        budgets = tuple(execution["sm_budget"])
        if len(budgets) != 2:
            raise ContextPoolMatrixError("scheduled request has incomplete SM budget evidence")
        prefix_budget, suffix_budget = budgets
        budget_valid = all(
            int(row["budget_used_sm"]) <= int(row["budget_total_sm"])
            and int(row["budget_restricted_sm"]) <= int(row["budget_total_sm"])
            for row in budgets
        )
        rows.append(
            {
                "request_id": arrival.request_id,
                "client": client.client_id,
                "task_id": client.task_id,
                "role": client.role,
                **_client_model_evidence(client),
                "status": "completed" if completed else "timed_out",
                "warmup": False,
                "scheduled_ns": scheduled_ns,
                "submit_ns": submit_ns,
                "start_ns": start_ns,
                "complete_ns": complete_ns,
                "admission_delay_ms": (submit_ns - scheduled_ns) / 1e6,
                "queue_wait_ms": (start_ns - scheduled_ns) / 1e6,
                "service_ms": (complete_ns - start_ns) / 1e6,
                "e2e_ms": (complete_ns - scheduled_ns) / 1e6 if completed else "",
                "switch_direction": f"{source}to{target}",
                "switch_overhead_ms": (publish_ns + consume_ns) / 1e6,
                "vmm_publish_ms": publish_ns / 1e6,
                "vmm_consume_ms": consume_ns / 1e6,
                "prefix_execution_ms": int(segments[0]["execution_ns"]) / 1e6,
                "suffix_execution_ms": int(segments[1]["execution_ns"]) / 1e6,
                "output_sha_match": output.sha256 == client.reference_sha256,
                "source_context": segments[0]["context_handle"],
                "target_context": segments[1]["context_handle"],
                "source_context_mode": segments[0]["context_mode"],
                "target_context_mode": segments[1]["context_mode"],
                "source_sm": source,
                "target_sm": target,
                "prefix_grant_id": prefix_budget["grant_id"],
                "prefix_grant_wait_ms": int(prefix_budget["wait_ns"]) / 1e6,
                "prefix_budget_used_sm": prefix_budget["budget_used_sm"],
                "prefix_budget_restricted_sm": prefix_budget[
                    "budget_restricted_sm"
                ],
                "prefix_unrestricted_contenders": prefix_budget[
                    "budget_unrestricted_contenders"
                ],
                "prefix_active_grants_json": json.dumps(
                    prefix_budget["active_grants"], sort_keys=True
                ),
                "suffix_grant_id": suffix_budget["grant_id"],
                "suffix_grant_wait_ms": int(suffix_budget["wait_ns"]) / 1e6,
                "suffix_budget_used_sm": suffix_budget["budget_used_sm"],
                "suffix_budget_restricted_sm": suffix_budget[
                    "budget_restricted_sm"
                ],
                "suffix_unrestricted_contenders": suffix_budget[
                    "budget_unrestricted_contenders"
                ],
                "suffix_active_grants_json": json.dumps(
                    suffix_budget["active_grants"], sort_keys=True
                ),
                "sm_budget_valid": budget_valid,
            }
        )
    return rows


def _overlap_count(rows: Sequence[Mapping[str, object]]) -> int:
    completed = [
        row
        for row in rows
        if row.get("status") == "completed"
        and isinstance(row.get("start_ns"), int)
        and isinstance(row.get("complete_ns"), int)
    ]
    count = 0
    for index, first in enumerate(completed):
        for second in completed[index + 1 :]:
            if first["client"] == second["client"]:
                continue
            if max(int(first["start_ns"]), int(second["start_ns"])) < min(
                int(first["complete_ns"]), int(second["complete_ns"])
            ):
                count += 1
    return count


def _write_requests(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUEST_FIELDS)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in REQUEST_FIELDS} for row in rows
        )


def _write_budget_trace(
    path: Path,
    rows: Sequence[SquadDispatch],
    task_by_owner: Mapping[str, str],
) -> None:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SM_BUDGET_FIELDS)
        writer.writeheader()
        for row in rows:
            snapshot = row.acquire_snapshot
            writer.writerow(
                {
                    "request_id": row.request_id,
                    "task_id": task_by_owner.get(row.grant.model_id, row.grant.model_id),
                    "squad_index": row.squad_index,
                    "grant_id": row.grant.grant_id,
                    "grant_mode": row.grant.mode,
                    "grant_sm": row.grant.sm_count,
                    "queued_ns": row.queued_ns,
                    "acquired_ns": row.acquired_ns,
                    "released_ns": row.released_ns,
                    "wait_ms": row.wait_ns / 1e6,
                    "execution_ms": row.execution_ns / 1e6,
                    "budget_sequence": snapshot.sequence,
                    "budget_total_sm": snapshot.total_sm,
                    "budget_used_sm": snapshot.used_sm,
                    "budget_remaining_sm": snapshot.remaining_sm,
                    "budget_mode": snapshot.mode,
                    "budget_restricted_sm": snapshot.restricted_sm,
                    "budget_unrestricted_contenders": snapshot.unrestricted_contenders,
                    "active_grants_json": json.dumps(
                        [
                            {
                                "grant_id": grant.grant_id,
                                "owner": grant.model_id,
                                "sm_count": grant.sm_count,
                                "mode": grant.mode,
                            }
                            for grant in snapshot.active_grants
                        ],
                        sort_keys=True,
                    ),
                    "budget_valid": (
                        snapshot.used_sm <= snapshot.total_sm
                        and snapshot.restricted_sm <= snapshot.total_sm
                    ),
                }
            )


def _run_case(
    spec: ContextMatrixSpec,
    clients: Sequence[ContextClient],
    arrivals: Sequence[Arrival],
    output: Path,
    *,
    load: str,
    repeat: int,
    scheduler: SquadScheduler,
) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=False)
    resource_path = output / "resources.csv"
    sampler = ResourceSampler(resource_path, interval_seconds=0.1)
    common_start_ns = time.monotonic_ns() + int(0.5e9)
    drain_deadline_ns = common_start_ns + int(
        (spec.matrix.measurement_seconds + spec.matrix.drain_seconds) * 1e9
    )
    arrivals_by_client = {
        client.client_id: tuple(
            arrival for arrival in arrivals if arrival.client_id == client.client_id
        )
        for client in clients
    }
    sampler.start()
    budget_start = len(scheduler.records())
    try:
        with ThreadPoolExecutor(max_workers=len(clients)) as executor:
            futures = [
                executor.submit(
                    _execute_client,
                    client,
                    arrivals_by_client[client.client_id],
                    common_start_ns=common_start_ns,
                    drain_deadline_ns=drain_deadline_ns,
                    transition_policy=spec.transition_policy,
                    timeout=spec.plan.timeout_seconds,
                    scheduler=scheduler,
                )
                for client in clients
            ]
            rows = [row for future in futures for row in future.result()]
    finally:
        sampler.stop()
    rows.sort(key=lambda row: (int(row["scheduled_ns"]), int(row["client"])))
    if len(rows) != len(arrivals):
        raise ContextPoolMatrixError("Context requests do not reconcile with arrivals")
    completed = [row for row in rows if row["status"] == "completed"]
    if any(row["output_sha_match"] is not True for row in completed):
        raise ContextPoolMatrixError("Context-pool output differs from its fixed reference")
    if any(row["sm_budget_valid"] is not True for row in completed):
        raise ContextPoolMatrixError("Context-pool request exceeded the global SM budget")
    workers = [
        {"task_id": client.task_id, "model_id": client.model.model_id, **dict(endpoint.status(30))}
        for client in clients
        for endpoint in client.pool.endpoints.values()
    ]
    _write_requests(output / "request_latency.csv", rows)
    budget_rows = scheduler.records()[budget_start:]
    _write_budget_trace(
        output / "sm_budget_trace.csv",
        budget_rows,
        {client.task_id: client.task_id for client in clients},
    )
    switch_values = [float(row["switch_overhead_ms"]) for row in completed]
    summary = {
        "schema_version": 1,
        "mechanism": spec.mechanism,
        "backend": "tvm_relax_compiled",
        "scale": spec.scale,
        "load": load,
        "repeat": repeat,
        "measurement_seconds": spec.matrix.measurement_seconds,
        "drain_seconds": spec.matrix.drain_seconds,
        "profiles": list(spec.plan.profiles),
        "profiles_by_client": {
            str(client.client_id): list(client.profiles) for client in clients
        },
        "transition_policy": spec.transition_policy,
        "reference_mode": "isolated_default_context_full_model",
        "warmup_mode": (
            "measured_segments_only"
            if spec.transition_policy == "restricted_to_unrestricted"
            else "full_model_per_context"
        ),
        "clients": [
            {
                "client_id": client.client_id,
                "task_id": client.task_id,
                "source_arch": client.source_arch,
                **_client_model_evidence(client),
                "role": client.role,
            }
            for client in clients
        ],
        "offered": len(rows),
        "completed": len(completed),
        "timed_out": len(rows) - len(completed),
        "request_throughput_per_second": len(completed) / spec.matrix.measurement_seconds,
        "sample_throughput_per_second": sum(
            int(row["batch_size"]) for row in completed
        )
        / spec.matrix.measurement_seconds,
        "switch_overhead_p50_ms": statistics.median(switch_values) if switch_values else None,
        "cross_model_overlap_pairs": _overlap_count(rows),
        "all_outputs_match": all(row["output_sha_match"] is True for row in completed),
        "sm_budget_trace_rows": len(budget_rows),
        "max_active_sm": max(
            (row.acquire_snapshot.used_sm for row in budget_rows), default=0
        ),
        "max_restricted_sm": max(
            (row.acquire_snapshot.restricted_sm for row in budget_rows), default=0
        ),
        "max_unrestricted_contenders": max(
            (
                row.acquire_snapshot.unrestricted_contenders
                for row in budget_rows
            ),
            default=0,
        ),
        "all_sm_budgets_valid": all(
            row.acquire_snapshot.used_sm <= row.acquire_snapshot.total_sm
            and row.acquire_snapshot.restricted_sm <= row.acquire_snapshot.total_sm
            for row in budget_rows
        ),
        "workers": workers,
    }
    write_json(output / "summary.json", summary)
    return summary


def _fixed_reference_sha256(
    spec: ContextMatrixSpec,
    model: ModelPlanSpec,
    activation,
    profile: int,
    environment: Mapping[str, str],
    log_dir: Path,
) -> str:
    pool = ModelContextPool.start(
        model_id=model.model_id,
        profiles=(profile,),
        bundle_dir=model.bundle,
        helper_lib=spec.plan.helper_library,
        python=spec.plan.python,
        interceptor_lib=spec.plan.interceptor_library,
        costm_root=COSTM_ROOT,
        log_dir=log_dir,
        environment=environment,
        timeout=spec.plan.timeout_seconds,
    )
    try:
        if load_parameter_deployment(model.bundle) is not None:
            pool.install_shared_parameters(
                spec.native_library,
                owner_sm=profile,
                timeout=spec.plan.timeout_seconds,
            )
        pool.warmup(
            activation,
            timeout=spec.plan.timeout_seconds,
            repeats=spec.plan.warmup_repeats,
        )
        result = pool.run_reference(
            request_id=f"{model.model_id}__isolated_reference",
            activation=activation,
            sm=profile,
            timeout=spec.plan.timeout_seconds,
        )
        return result.final_output.sha256
    finally:
        pool.stop()


def run_context_pool_matrix(
    spec: ContextMatrixSpec,
    arrival_root: Path,
    output_root: Path,
) -> dict[str, object]:
    """Precreate all pools once, then execute every load/repeat case."""

    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    mps_root = Path("/tmp") / f"costm_mps_{os.getpid()}_{secrets.token_hex(4)}"
    mps = IsolatedMPS(mps_root, output_root / "mps_evidence")
    pools: list[ModelContextPool] = []
    clients: list[ContextClient] = []
    cleanup_errors: list[str] = []
    case_summaries: list[dict[str, object]] = []
    scheduler = SquadScheduler(total_sm=80)
    model_lookup = {model.model_id: model for model in spec.plan.models}
    try:
        mps.start()
        environment = runtime_environment(spec.plan, mps)
        for matrix_client in spec.matrix.clients:
            model = model_lookup[spec.model_mapping[matrix_client.arch]]
            client_profiles = spec.model_profiles[matrix_client.arch]
            task_id = f"client{matrix_client.client_id}_{model.model_id}"
            activation = input_activation(
                model, spec.plan.input_seed + matrix_client.client_id * 100_000
            )
            reference_sha256 = _fixed_reference_sha256(
                spec,
                model,
                activation,
                client_profiles[-1],
                environment,
                output_root / "reference_logs" / task_id,
            )
            pool = ModelContextPool.start(
                model_id=model.model_id,
                profiles=client_profiles,
                bundle_dir=model.bundle,
                helper_lib=spec.plan.helper_library,
                python=spec.plan.python,
                interceptor_lib=spec.plan.interceptor_library,
                costm_root=COSTM_ROOT,
                log_dir=output_root / "worker_logs" / task_id,
                environment=environment,
                timeout=spec.plan.timeout_seconds,
            )
            pools.append(pool)
            context_modes = {
                sm: endpoint.attestation.context_mode
                for sm, endpoint in pool.endpoints.items()
            }
            if spec.transition_policy == "restricted_to_unrestricted":
                expected_modes = {
                    client_profiles[0]: "restricted",
                    client_profiles[1]: "unrestricted",
                }
                if context_modes != expected_modes:
                    raise ContextPoolMatrixError(
                        f"worker Context modes differ: {context_modes} != {expected_modes}"
                    )
            elif set(context_modes.values()) != {"restricted"}:
                raise ContextPoolMatrixError(
                    "bidirectional restricted control received an unrestricted Context"
                )
            if load_parameter_deployment(model.bundle) is not None:
                pool.install_shared_parameters(
                    spec.native_library,
                    owner_sm=client_profiles[0],
                    timeout=spec.plan.timeout_seconds,
                )
            cache_id = f"{task_id}__input"
            pool.cache_input(cache_id, activation, timeout=spec.plan.timeout_seconds)
            pool.install_vmm(
                model.handoff_bytes,
                spec.native_library,
                owner_sm=client_profiles[0],
                timeout=spec.plan.timeout_seconds,
            )
            if spec.transition_policy == "restricted_to_unrestricted":
                warmup_hashes = set()
                for warmup_index in range(spec.plan.warmup_repeats):
                    warmup = pool.run_vmm_plan(
                        request_id=f"{task_id}__vmm_warmup_{warmup_index}",
                        input_cache_id=cache_id,
                        plan=(
                            SegmentPlan(
                                client_profiles[0], 0, model.split_unit
                            ),
                            SegmentPlan(
                                client_profiles[1],
                                model.split_unit,
                                model.unit_count,
                            ),
                        ),
                        timeout=spec.plan.timeout_seconds,
                    )
                    warmup_hashes.add(warmup["final_output"].sha256)
                if warmup_hashes != {reference_sha256}:
                    raise ContextPoolMatrixError(
                        f"VMM warmup output differs from fixed reference for {task_id}"
                    )
            else:
                pool.warmup(
                    activation,
                    timeout=spec.plan.timeout_seconds,
                    repeats=spec.plan.warmup_repeats,
                )
            clients.append(
                ContextClient(
                    client_id=matrix_client.client_id,
                    task_id=task_id,
                    role=matrix_client.role,
                    source_arch=matrix_client.arch,
                    model=model,
                    profiles=client_profiles,
                    pool=pool,
                    cache_id=cache_id,
                    reference_sha256=reference_sha256,
                )
            )
        for repeat in spec.matrix.repeats:
            for load in spec.matrix.loads:
                arrival_path = expected_arrival_path(arrival_root, load.name, repeat)
                arrivals = validate_arrivals(
                    spec.matrix, arrival_path, load=load.name, repeat=repeat
                )
                case_summaries.append(
                    _run_case(
                        spec,
                        clients,
                        arrivals,
                        output_root / spec.scale / load.name / f"repeat_{repeat:02d}",
                        load=load.name,
                        repeat=repeat,
                        scheduler=scheduler,
                    )
                )
    finally:
        for pool in reversed(pools):
            try:
                pool.stop()
            except Exception as error:
                cleanup_errors.append(f"pool: {type(error).__name__}: {error}")
        try:
            mps.stop()
        except Exception as error:
            cleanup_errors.append(f"mps: {type(error).__name__}: {error}")
        try:
            mps.cleanup_owned_root()
        except Exception as error:
            cleanup_errors.append(f"mps-root: {type(error).__name__}: {error}")
        write_json(
            output_root / "cleanup.json",
            {
                "passed": not cleanup_errors,
                "errors": cleanup_errors,
                "mps_root_removed": not mps_root.exists(),
            },
        )
    if cleanup_errors:
        raise ContextPoolMatrixError("; ".join(cleanup_errors))
    document = {
        "schema_version": 1,
        "mechanism": spec.mechanism,
        "scale": spec.scale,
        "matrix": os.fspath(spec.matrix_path),
        "case_count": len(case_summaries),
        "all_cases_passed": all(
            row["all_outputs_match"]
            and row["all_sm_budgets_valid"]
            and row["offered"] == row["completed"] + row["timed_out"]
            for row in case_summaries
        ),
        "cases": case_summaries,
    }
    write_json(output_root / "matrix_summary.json", document)
    return document


__all__ = (
    "ContextPoolMatrixError",
    "ContextMatrixSpec",
    "expected_arrival_path",
    "load_context_matrix_spec",
    "run_context_pool_matrix",
    "validate_arrivals",
)
