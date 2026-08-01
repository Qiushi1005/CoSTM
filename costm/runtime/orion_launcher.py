"""Fail-closed launcher for the staged CoSTM Orion runtime."""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

from costm.experiments.arrivals import (
    ArrivalManifestError,
    read_manifest,
    read_manifest_metadata,
)
from costm.runtime.orion_artifacts import (
    OrionArtifactError,
    build_shared_artifact_contract,
    encode_shared_artifact_contracts,
)
from costm.runtime.contracts import RuntimeLayout, assert_clean_runtime_path
from costm.native.catalog import load_catalog


DEFAULT_PYTHON = Path(os.environ.get("COSTM_PYTHON", sys.executable))
VISION_ARCHES = {
    "bert_base_qa",
    "convnext_tiny",
    "densenet121",
    "distilbert_qa",
    "efficientnet_b0",
    "mobilenet_v2",
    "resnet18",
    "resnet34",
    "resnet50",
    "resnet101",
    "roberta_base_qa",
    "shufflenet_v2_x1_0",
    "squeezenet1_1",
    "vgg16",
    "vit_b_16",
    "yolov5s",
}


class OrionLaunchError(RuntimeError):
    """Raised when a config/build/runtime violates the clean-launch contract."""


@dataclass(frozen=True)
class LaunchPlan:
    command: tuple[str, ...]
    cwd: Path
    environment: Mapping[str, str]
    runtime_config: Path
    result_dir: Path
    expected_sm_count: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise OrionLaunchError(f"invalid JSON {path}: {error}") from error


def _profile_rows(path: Path) -> int:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise OrionLaunchError(f"cannot read V100 profile {path}: {error}") from error
    if not lines or lines[0].strip() != "Name,Profile,Memory_footprint,SM_usage,Duration":
        raise OrionLaunchError(f"invalid Orion profile header: {path}")
    rows = sum(1 for line in lines[1:] if line.strip())
    if rows <= 0:
        raise OrionLaunchError(f"empty Orion profile: {path}")
    return rows


def _client_model_id(client: Mapping[str, Any], arch: str, batchsize: int) -> str:
    raw_model_id = client.get("model_id")
    try:
        catalog = load_catalog()
        if raw_model_id is not None:
            if not isinstance(raw_model_id, str) or not raw_model_id:
                raise OrionLaunchError("client model_id must be a non-empty string")
            spec = catalog.model(raw_model_id)
            if spec.architecture != arch or spec.batch != batchsize:
                raise OrionLaunchError(
                    f"client model_id {raw_model_id} differs from {arch} batch-{batchsize}"
                )
            return spec.id
    except (OSError, RuntimeError, ValueError) as error:
        if isinstance(error, OrionLaunchError):
            raise
        raise OrionLaunchError(f"cannot resolve client model: {error}") from error
    matches = tuple(
        spec
        for spec in catalog.models
        if spec.architecture == arch and spec.batch == batchsize
    )
    if len(matches) != 1:
        raise OrionLaunchError(
            f"client requires explicit model_id for {arch} batch-{batchsize}"
        )
    return matches[0].id


def validate_config(document: Any, staged_root: Path) -> tuple[dict[str, Any], ...]:
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise OrionLaunchError("runtime config must use schema_version=1")
    if document.get("algo") != "orion":
        raise OrionLaunchError("runtime config must select Orion")
    num_iters = document.get("num_iters")
    if not isinstance(num_iters, int) or num_iters <= 10:
        raise OrionLaunchError("num_iters must exceed the 10 Orion warmup requests")
    clients = document.get("clients")
    if not isinstance(clients, list) or not clients:
        raise OrionLaunchError("CoSTM Orion requires at least one client")
    normalized: list[dict[str, Any]] = []
    for index, client in enumerate(clients):
        if not isinstance(client, dict) or client.get("client_id") != index:
            raise OrionLaunchError("client ids must be contiguous and ordered")
        arch = client.get("arch")
        if arch not in VISION_ARCHES:
            raise OrionLaunchError(f"unsupported vision client: {arch}")
        role = client.get("role")
        expected_role = "HP" if index == len(clients) - 1 else "BE"
        if role != expected_role:
            raise OrionLaunchError(
                f"client {index} must be {expected_role}; Orion treats the last client as HP"
            )
        profile_text = client.get("profile")
        if not isinstance(profile_text, str):
            raise OrionLaunchError(f"client {index} profile is missing")
        profile_relative = Path(profile_text)
        if profile_relative.is_absolute() or ".." in profile_relative.parts:
            raise OrionLaunchError(f"client {index} profile must be staged-relative")
        if "model_kernels/v100/" not in profile_relative.as_posix():
            raise OrionLaunchError(f"client {index} does not use a V100 profile")
        profile = (staged_root / profile_relative).resolve(strict=False)
        try:
            profile.relative_to(staged_root.resolve(strict=True))
        except ValueError as error:
            raise OrionLaunchError(f"client {index} profile escapes staged root") from error
        rows = _profile_rows(profile.resolve(strict=True))
        schedulable_operations = rows - 1
        if schedulable_operations <= 0:
            raise OrionLaunchError(f"client {index} profile has no schedulable operations")
        batchsize = client.get("batchsize")
        rps = client.get("rps")
        if not isinstance(batchsize, int) or batchsize <= 0:
            raise OrionLaunchError(f"client {index} batchsize must be positive")
        if not isinstance(rps, (int, float)) or rps < 0:
            raise OrionLaunchError(f"client {index} rps must be nonnegative")
        model_id = _client_model_id(client, str(arch), batchsize)
        normalized.append(
            {
                "arch": arch,
                "kernel_file": os.fspath(profile),
                "num_kernels": schedulable_operations,
                "num_iters": num_iters,
                "profile_rows": rows,
                "profile_terminal_offset": 1,
                "args": {
                    "model_name": arch,
                    "model_id": model_id,
                    "batchsize": batchsize,
                    "rps": rps,
                    "uniform": bool(document.get("uniform", True)),
                    "dummy_data": True,
                    "train": False,
                    "role": role,
                },
            }
        )
    return tuple(normalized)


def _validate_build(layout: RuntimeLayout) -> dict[str, Any]:
    manifest_path = layout.build_root / "build_manifest.json"
    manifest = _load_json(manifest_path)
    if not isinstance(manifest, dict):
        raise OrionLaunchError("build manifest must be a JSON object")
    stage_manifest = _load_json(layout.build_root / "stage_manifest.json")
    if manifest.get("source_commit") != stage_manifest.get("source_commit"):
        raise OrionLaunchError("build/stage source commits disagree")
    if manifest.get("patch_sha256") != _sha256(layout.patch_path):
        raise OrionLaunchError("native build is stale relative to the runtime patch")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise OrionLaunchError("build manifest has no native outputs")
    for name in ("capture", "scheduler"):
        metadata = outputs.get(name)
        if not isinstance(metadata, dict):
            raise OrionLaunchError(f"build manifest has no {name} output")
        path = assert_clean_runtime_path(Path(str(metadata.get("path", ""))))
        if not path.is_file() or metadata.get("sha256") != _sha256(path):
            raise OrionLaunchError(f"native output hash mismatch: {name}")
    validation = manifest.get("validation")
    if not isinstance(validation, dict) or not all(
        validation.get(name) is True
        for name in ("ldd_no_missing", "loaded_after_torch", "no_cuda_11_needed")
    ):
        raise OrionLaunchError("native build validation is incomplete")
    return manifest


def _duration_contract(
    config_path: Path,
    document: Mapping[str, Any],
    runtime_clients: tuple[dict[str, Any], ...],
) -> tuple[tuple[dict[str, Any], ...], dict[str, object] | None]:
    raw_phases = document.get("phase_manifests")
    if raw_phases is not None:
        if document.get("arrival_manifest") is not None:
            raise OrionLaunchError("select arrival_manifest or phase_manifests")
        if not isinstance(raw_phases, list) or not raw_phases:
            raise OrionLaunchError("phase_manifests must be a non-empty list")
        normalized_phases: list[dict[str, object]] = []
        counts = [0] * len(runtime_clients)
        names: set[str] = set()
        previous_start = -1.0
        for index, raw_phase in enumerate(raw_phases):
            if not isinstance(raw_phase, Mapping) or set(raw_phase) != {
                "name", "start_seconds", "arrival_manifest", "rps_by_client"
            }:
                raise OrionLaunchError(f"phase manifest {index} has invalid fields")
            name = raw_phase["name"]
            start_seconds = raw_phase["start_seconds"]
            rates = raw_phase["rps_by_client"]
            if not isinstance(name, str) or not name or name in names:
                raise OrionLaunchError("phase names must be unique and non-empty")
            if (
                isinstance(start_seconds, bool)
                or not isinstance(start_seconds, (int, float))
                or float(start_seconds) <= previous_start
            ):
                raise OrionLaunchError("phase starts must be strictly increasing")
            if not isinstance(rates, list) or len(rates) != len(runtime_clients):
                raise OrionLaunchError(f"phase {name} requires one RPS per client")
            unresolved = Path(str(raw_phase["arrival_manifest"])).expanduser()
            if not unresolved.is_absolute():
                unresolved = config_path.parent / unresolved
            try:
                path = unresolved.resolve(strict=True)
                metadata = read_manifest_metadata(path)
                arrivals = read_manifest(path)
            except (OSError, ArrivalManifestError) as error:
                raise OrionLaunchError(f"invalid phase arrival manifest: {error}") from error
            specs = metadata["specs"]
            if not isinstance(specs, list) or len(specs) != len(runtime_clients):
                raise OrionLaunchError(f"phase {name} client count differs")
            for client, (rate, spec) in enumerate(zip(rates, specs, strict=True)):
                if float(rate) != float(spec.get("rps", -1)):
                    raise OrionLaunchError(f"phase {name} RPS differs for client {client}")
                counts[client] += sum(
                    arrival.client_id == client for arrival in arrivals
                )
            duration_seconds = float(metadata["measurement_seconds"])
            normalized_phases.append(
                {
                    "name": name,
                    "start_seconds": float(start_seconds),
                    "duration_seconds": duration_seconds,
                    "manifest_path": os.fspath(path),
                }
            )
            names.add(name)
            previous_start = float(start_seconds)
        normalized_clients: list[dict[str, Any]] = []
        for client, count in zip(runtime_clients, counts, strict=True):
            row = dict(client)
            row["num_iters"] = 10 + count
            normalized_clients.append(row)
        measurement_seconds = document.get("measurement_seconds")
        drain_seconds = document.get("drain_seconds")
        if (
            isinstance(measurement_seconds, bool)
            or not isinstance(measurement_seconds, (int, float))
            or float(measurement_seconds) <= 0
            or isinstance(drain_seconds, bool)
            or not isinstance(drain_seconds, (int, float))
            or float(drain_seconds) <= 0
        ):
            raise OrionLaunchError("phased duration requires positive measurement/drain seconds")
        final_end = max(
            float(phase["start_seconds"]) + float(phase["duration_seconds"])
            for phase in normalized_phases
        )
        if final_end > float(measurement_seconds):
            raise OrionLaunchError("phase manifests exceed measurement_seconds")
        return tuple(normalized_clients), {
            "phase_manifests": normalized_phases,
            "measurement_seconds": float(measurement_seconds),
            "drain_seconds": float(drain_seconds),
        }
    manifest_text = document.get("arrival_manifest")
    if manifest_text is None:
        return runtime_clients, None
    if not isinstance(manifest_text, str) or not manifest_text.strip():
        raise OrionLaunchError("arrival_manifest must be a non-empty path")
    unresolved = Path(manifest_text).expanduser()
    if not unresolved.is_absolute():
        unresolved = config_path.parent / unresolved
    try:
        manifest_path = unresolved.resolve(strict=True)
        metadata = read_manifest_metadata(manifest_path)
        arrivals = read_manifest(manifest_path)
    except (OSError, ArrivalManifestError) as error:
        raise OrionLaunchError(f"invalid arrival manifest: {error}") from error

    raw_specs = metadata["specs"]
    if not isinstance(raw_specs, list) or len(raw_specs) != len(runtime_clients):
        raise OrionLaunchError(
            "arrival manifest client count differs from the Orion config"
        )
    configured_distribution = document.get("arrival_distribution")
    if configured_distribution is None:
        expected_distribution = (
            "uniform" if document.get("uniform", True) else "exponential"
        )
    elif configured_distribution in {
        "uniform",
        "exponential",
        "poisson",
        "rotating_hotspot",
    }:
        expected_distribution = str(configured_distribution)
    else:
        raise OrionLaunchError(
            "arrival_distribution must be uniform, exponential, poisson, or "
            "rotating_hotspot"
        )
    normalized: list[dict[str, Any]] = []
    for index, (config_client, runtime_client, raw_spec) in enumerate(
        zip(document["clients"], runtime_clients, raw_specs, strict=True)
    ):
        if not isinstance(raw_spec, Mapping) or raw_spec.get("client_id") != index:
            raise OrionLaunchError("arrival manifest client IDs differ from the Orion config")
        if float(raw_spec.get("rps", -1)) != float(config_client["rps"]):
            raise OrionLaunchError(f"arrival manifest RPS differs for client {index}")
        if raw_spec.get("distribution") != expected_distribution:
            raise OrionLaunchError(
                f"arrival manifest distribution differs for client {index}"
            )
        offered_count = raw_spec.get("offered_count")
        if isinstance(offered_count, bool) or not isinstance(offered_count, int):
            raise OrionLaunchError(f"arrival manifest count is invalid for client {index}")
        actual_count = sum(1 for arrival in arrivals if arrival.client_id == index)
        if offered_count != actual_count:
            raise OrionLaunchError(f"arrival manifest count differs for client {index}")
        row = dict(runtime_client)
        row["num_iters"] = 10 + offered_count
        normalized.append(row)

    measurement_seconds = float(metadata["measurement_seconds"])
    drain_seconds = float(metadata["drain_seconds"])
    for field, expected in (
        ("measurement_seconds", measurement_seconds),
        ("drain_seconds", drain_seconds),
    ):
        configured = document.get(field, expected)
        if (
            isinstance(configured, bool)
            or not isinstance(configured, (int, float))
            or float(configured) != expected
        ):
            raise OrionLaunchError(
                f"config {field} differs from the arrival manifest"
            )
    return tuple(normalized), {
        "manifest_path": manifest_path,
        "measurement_seconds": measurement_seconds,
        "drain_seconds": drain_seconds,
    }


def _shared_artifact_contracts(
    config_path: Path,
    document: Mapping[str, Any],
    runtime_clients: tuple[dict[str, Any], ...],
    *,
    duration_enabled: bool,
) -> tuple[dict[str, object], ...]:
    raw_artifacts = document.get("shared_artifacts")
    if not duration_enabled:
        if raw_artifacts is not None:
            raise OrionLaunchError("shared_artifacts requires a duration workload")
        return ()
    if not isinstance(raw_artifacts, list) or len(raw_artifacts) != len(runtime_clients):
        raise OrionLaunchError(
            "duration Orion requires one shared_artifacts path per client"
        )

    bindings: list[dict[str, object]] = []
    for index, (raw_path, client) in enumerate(
        zip(raw_artifacts, runtime_clients, strict=True)
    ):
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise OrionLaunchError(f"shared artifact {index} must be a non-empty path")
        unresolved = Path(raw_path).expanduser()
        if not unresolved.is_absolute():
            unresolved = config_path.parent / unresolved
        try:
            binding = build_shared_artifact_contract(
                unresolved,
                client_id=index,
                architecture=str(client["arch"]),
                batch=int(client["args"]["batchsize"]),
                model_id=str(client["args"]["model_id"]),
            )
        except (OSError, OrionArtifactError, RuntimeError, ValueError) as error:
            raise OrionLaunchError(f"shared artifact {index} is invalid: {error}") from error
        bindings.append(binding)
    return tuple(bindings)


def create_launch_plan(
    config_path: Path,
    result_dir: Path,
    *,
    costm_root: Path | None = None,
    python_executable: Path = DEFAULT_PYTHON,
    expected_sm_count: int | None = None,
    base_environment: Mapping[str, str] | None = None,
) -> LaunchPlan:
    root = (costm_root or Path(__file__).resolve().parents[2]).resolve(strict=True)
    layout = RuntimeLayout.from_costm_root(root)
    manifest = _validate_build(layout)
    selected_config = config_path.expanduser().resolve(strict=True)
    config_document = _load_json(selected_config)
    runtime_clients = validate_config(config_document, layout.staged_root)
    runtime_clients, duration = _duration_contract(
        selected_config, config_document, runtime_clients
    )
    artifact_bindings = _shared_artifact_contracts(
        selected_config,
        config_document,
        runtime_clients,
        duration_enabled=duration is not None,
    )
    configured_sm = config_document.get("expected_sm_count")
    actual_expected_sm = expected_sm_count if expected_sm_count is not None else configured_sm
    if not isinstance(actual_expected_sm, int) or actual_expected_sm <= 0:
        raise OrionLaunchError("expected SM count must be positive")
    result = assert_clean_runtime_path(result_dir).resolve(strict=False)
    result.mkdir(parents=True, exist_ok=True)
    runtime_config = result / "orion_runtime_config.json"
    runtime_config.write_text(
        json.dumps(runtime_clients, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    outputs = manifest["outputs"]
    capture = Path(outputs["capture"]["path"]).resolve(strict=True)
    scheduler = Path(outputs["scheduler"]["path"]).resolve(strict=True)
    environment = dict(base_environment if base_environment is not None else os.environ)
    environment.pop("COSTM_SHARED_ARTIFACT_ROOT", None)
    environment.pop("COSTM_SHARED_ARTIFACTS_JSON", None)
    existing_pythonpath = environment.get("PYTHONPATH", "")
    environment.update(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": os.pathsep.join(
                item
                for item in (
                    os.fspath(layout.staged_root),
                    os.fspath(root),
                    existing_pythonpath,
                )
                if item
            ),
            "LD_PRELOAD": os.fspath(capture),
            "COSTM_ORION_CAPTURE_LIB": os.fspath(capture),
            "COSTM_ORION_SCHEDULER_LIB": os.fspath(scheduler),
            "COSTM_RESULT_DIR": os.fspath(result),
            "COSTM_EXPECTED_SM_COUNT": str(actual_expected_sm),
        }
    )
    if duration is not None:
        environment.update(
            {
                "COSTM_MEASUREMENT_SECONDS": str(duration["measurement_seconds"]),
                "COSTM_DRAIN_SECONDS": str(duration["drain_seconds"]),
                "COSTM_SHARED_ARTIFACTS_JSON": encode_shared_artifact_contracts(
                    artifact_bindings
                ),
            }
        )
        (result / "shared_artifacts.json").write_text(
            json.dumps(artifact_bindings, allow_nan=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        if "phase_manifests" in duration:
            environment["COSTM_PHASE_MANIFESTS_JSON"] = json.dumps(
                duration["phase_manifests"], sort_keys=True
            )
        else:
            environment["COSTM_ARRIVAL_MANIFEST"] = os.fspath(
                duration["manifest_path"]
            )
    for key in (
        "LD_PRELOAD",
        "PYTHONPATH",
        "COSTM_ORION_CAPTURE_LIB",
        "COSTM_ORION_SCHEDULER_LIB",
    ):
        for value in environment[key].split(os.pathsep):
            if value:
                assert_clean_runtime_path(Path(value))
    selected_python = python_executable.expanduser().absolute()
    if not selected_python.is_file() or not os.access(selected_python, os.X_OK):
        raise OrionLaunchError(f"selected Python is not executable: {selected_python}")
    command = (
        os.fspath(selected_python),
        os.fspath(layout.staged_root / "benchmarking" / "launch_jobs.py"),
        "--algo",
        "orion",
        "--orion_max_be_duration",
        str(config_document.get("orion_max_be_duration", 1)),
        "--config_file",
        os.fspath(runtime_config),
    )
    plan = LaunchPlan(
        command=command,
        cwd=layout.staged_root,
        environment=environment,
        runtime_config=runtime_config,
        result_dir=result,
        expected_sm_count=actual_expected_sm,
    )
    _write_plan(plan, selected_config, manifest)
    return plan


def _write_plan(plan: LaunchPlan, config_path: Path, manifest: Mapping[str, Any]) -> None:
    public_environment = {
        key: plan.environment.get(key)
        for key in (
            "CUDA_VISIBLE_DEVICES",
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
            "CUDA_MPS_PIPE_DIRECTORY",
            "CUDA_MPS_LOG_DIRECTORY",
            "LD_PRELOAD",
            "PYTHONPATH",
            "COSTM_CONTEXT_AUDIT_LIB",
            "COSTM_CONTROL_FD",
            "COSTM_ARRIVAL_MANIFEST",
            "COSTM_MEASUREMENT_SECONDS",
            "COSTM_DRAIN_SECONDS",
            "COSTM_PHASE_MANIFESTS_JSON",
            "COSTM_EXPECTED_SM_COUNT",
            "COSTM_ORION_CAPTURE_LIB",
            "COSTM_ORION_SCHEDULER_LIB",
            "COSTM_RESULT_DIR",
            "COSTM_SHARED_ARTIFACTS_JSON",
        )
    }
    (plan.result_dir / "launch_plan.json").write_text(
        json.dumps(
            {
                "build_patch_sha256": manifest.get("patch_sha256"),
                "command": list(plan.command),
                "config": os.fspath(config_path.resolve(strict=True)),
                "cwd": os.fspath(plan.cwd),
                "expected_sm_count": plan.expected_sm_count,
                "runtime_config": os.fspath(plan.runtime_config),
                "shared_artifacts": (
                    os.fspath(plan.result_dir / "shared_artifacts.json")
                    if (plan.result_dir / "shared_artifacts.json").is_file()
                    else None
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (plan.result_dir / "launch_environment.json").write_text(
        json.dumps(public_environment, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def configure_scheduler_abi(library: ctypes.CDLL) -> None:
    library.sched_init.argtypes = []
    library.sched_init.restype = ctypes.c_void_p
    library.setup.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_bool),
        ctypes.c_bool,
        ctypes.c_bool,
    ]
    library.setup.restype = ctypes.c_int
    library.setup_change.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    library.setup_change.restype = None
    library.schedule.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_bool,
        ctypes.c_int,
        ctypes.c_bool,
        ctypes.c_int,
        ctypes.c_bool,
        ctypes.c_bool,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    library.schedule.restype = ctypes.c_void_p
    library.reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.reset.restype = ctypes.c_void_p
    library.costm_orion_counter_version.argtypes = []
    library.costm_orion_counter_version.restype = ctypes.c_int
    for name in (
        "costm_orion_get_enqueue_count",
        "costm_orion_get_dequeue_count",
        "costm_orion_get_launch_count",
        "costm_orion_get_compute_count",
    ):
        function = getattr(library, name)
        function.argtypes = []
        function.restype = ctypes.c_ulonglong
    library.costm_orion_reset_counters.argtypes = []
    library.costm_orion_reset_counters.restype = ctypes.c_int


def abi_smoke(costm_root: Path | None = None) -> dict[str, Any]:
    root = (costm_root or Path(__file__).resolve().parents[2]).resolve(strict=True)
    layout = RuntimeLayout.from_costm_root(root)
    manifest = _validate_build(layout)
    capture_path = Path(manifest["outputs"]["capture"]["path"])
    scheduler_path = Path(manifest["outputs"]["scheduler"]["path"])
    ctypes.CDLL(os.fspath(capture_path), mode=ctypes.RTLD_GLOBAL)
    scheduler = ctypes.CDLL(os.fspath(scheduler_path), mode=ctypes.RTLD_GLOBAL)
    configure_scheduler_abi(scheduler)
    pointer = scheduler.sched_init()
    version = scheduler.costm_orion_counter_version()
    if not pointer or version != 2:
        raise OrionLaunchError(
            f"Orion ABI smoke failed: pointer={pointer!r}, counter_version={version}"
        )
    return {
        "counter_version": version,
        "dequeue": scheduler.costm_orion_get_dequeue_count(),
        "enqueue": scheduler.costm_orion_get_enqueue_count(),
        "launch": scheduler.costm_orion_get_launch_count(),
        "compute": scheduler.costm_orion_get_compute_count(),
        "scheduler_pointer": pointer,
    }


def run_plan(plan: LaunchPlan) -> int:
    stdout_path = plan.result_dir / "launcher_child.stdout.txt"
    stderr_path = plan.result_dir / "launcher_child.stderr.txt"
    control_fd_text = plan.environment.get("COSTM_CONTROL_FD")
    pass_fds: tuple[int, ...] = ()
    if control_fd_text is not None:
        control_fd = int(control_fd_text)
        if control_fd < 0:
            raise OrionLaunchError("COSTM_CONTROL_FD must be nonnegative")
        pass_fds = (control_fd,)
    with stdout_path.open("w", encoding="utf-8") as stdout_handle, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr_handle:
        completed = subprocess.run(
            list(plan.command),
            cwd=plan.cwd,
            env=dict(plan.environment),
            stdout=stdout_handle,
            stderr=stderr_handle,
            text=True,
            check=False,
            pass_fds=pass_fds,
        )
    (plan.result_dir / "launcher_exit.json").write_text(
        json.dumps({"exit_code": completed.returncode}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    sys.stdout.write(stdout_path.read_text(encoding="utf-8", errors="replace"))
    sys.stderr.write(stderr_path.read_text(encoding="utf-8", errors="replace"))
    return completed.returncode


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--result-dir", type=Path)
    parser.add_argument("--costm-root", type=Path)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--expected-sm", type=int)
    parser.add_argument("action", choices=("plan", "run", "abi-smoke"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.action == "abi-smoke":
            result = abi_smoke(args.costm_root)
            print(json.dumps(result, sort_keys=True))
            return 0
        if args.config is None or args.result_dir is None:
            raise OrionLaunchError("--config and --result-dir are required")
        plan = create_launch_plan(
            args.config,
            args.result_dir,
            costm_root=args.costm_root,
            python_executable=args.python,
            expected_sm_count=args.expected_sm,
        )
        if args.action == "plan":
            print(plan.result_dir / "launch_plan.json")
            return 0
        return run_plan(plan)
    except (OSError, OrionLaunchError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
