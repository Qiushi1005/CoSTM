#!/usr/bin/env python3
"""Generate and audit an eager PyTorch Orion kernel profile.

The command path is deliberately split from profiling and parsing.  Creating a
plan is CPU-only; a GPU host executes the recorded commands and then runs the
parser.  Missing Nsight fields, changed inputs, or ambiguous kernel ordering
are fatal rather than being silently guessed.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any, Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))
DEFAULT_CATALOG = COSTM_ROOT / "models/catalog.json"
ORION_ROOT = COSTM_ROOT / "third_party/orion"
PROFILE_COLUMNS = ("Name", "Profile", "Memory_footprint", "SM_usage", "Duration")
CANONICAL_NCU_COLUMNS = (
    "Kernel_Name",
    "Duration(ns)",
    "Block",
    "Grid",
    "Compute(SM)(%)",
    "DRAM_Throughput(%)",
    "Registers_Per_Thread",
    "Static_shmem_per_block",
    "Number_of_threads",
    "Number_of_registers",
    "SM_needed",
    "AI(flops/bytes)",
    "Roofline_prof",
)
SCRIPT_VERSION = "costm-orion-eager-profile-v6"
SCHEMA_VERSION = 1
EXCLUDED_KERNEL_SUBSTRINGS = ("memcpy", "memset")
ORION_GROUPING_SOURCE = ORION_ROOT / "profiling/postprocessing/generate_file.py"
LEGACY_CLASSIFIER_ARCHITECTURES = frozenset(
    {
        "densenet121",
        "efficientnet_b0",
        "mobilenet_v2",
        "resnet101",
        "resnet50",
        "shufflenet_v2_x1_0",
        "squeezenet1_1",
    }
)
LEGACY_CATALOG_RECORD_KEYS = frozenset(
    {
        "path",
        "sha256",
        "model_id",
        "architecture",
        "batch",
        "dtype",
        "input_shape",
        "seed",
    }
)
LEGACY_PROFILE_GENERATORS = frozenset(
    {
        "costm-orion-eager-profile-v3",
        "costm-orion-eager-profile-v4",
    }
)


class ProfilePipelineError(ValueError):
    """Raised when an eager profile cannot be proven correct."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise ProfilePipelineError(f"cannot hash {path}: {error}") from error
    return digest.hexdigest()


def _canonical_json(document: Mapping[str, object]) -> str:
    try:
        return json.dumps(
            document,
            allow_nan=False,
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
            separators=(",", ": "),
        ) + "\n"
    except (TypeError, ValueError) as error:
        raise ProfilePipelineError(f"document is not canonical JSON: {error}") from error


def _write_json(path: Path, document: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_canonical_json(document), encoding="utf-8")


def _read_json(path: Path, label: str) -> dict[str, object]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProfilePipelineError(f"invalid {label} {path}: {error}") from error
    if not isinstance(document, dict):
        raise ProfilePipelineError(f"{label} must be a JSON object: {path}")
    return document


def _resolve_regular_file(path: Path, label: str) -> Path:
    try:
        resolved = path.expanduser().resolve(strict=True)
    except OSError as error:
        raise ProfilePipelineError(f"{label} does not exist: {path}") from error
    if not resolved.is_file() or resolved.is_symlink():
        raise ProfilePipelineError(f"{label} is not a regular file: {path}")
    return resolved


def _resolve_executable(path: Path, label: str) -> Path:
    expanded = path.expanduser()
    absolute = expanded if expanded.is_absolute() else Path.cwd() / expanded
    normalized = Path(os.path.abspath(os.fspath(absolute)))
    if not normalized.exists() or not normalized.is_file():
        raise ProfilePipelineError(f"{label} does not exist: {path}")
    if not os.access(normalized, os.X_OK):
        raise ProfilePipelineError(f"{label} is not executable: {path}")
    return normalized


def _resolve_directory(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve(strict=False)
    if resolved.exists() and (not resolved.is_dir() or resolved.is_symlink()):
        raise ProfilePipelineError(f"{label} is not a directory: {path}")
    return resolved


def _require_sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ProfilePipelineError(f"{label} must be a SHA-256 string")
    try:
        int(value, 16)
    except ValueError as error:
        raise ProfilePipelineError(f"{label} is not hexadecimal") from error
    return value


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ProfilePipelineError(f"{label} must be a positive integer")
    return value


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProfilePipelineError(f"{label} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise ProfilePipelineError(f"{label} must be finite")
    return result


def _integer_field(value: object, label: str, *, positive: bool = False) -> int:
    if isinstance(value, bool):
        raise ProfilePipelineError(f"{label} must be an integer")
    text = str(value).strip()
    try:
        parsed = int(text)
    except (TypeError, ValueError) as error:
        raise ProfilePipelineError(f"{label} must be an integer: {value!r}") from error
    if positive and parsed <= 0:
        raise ProfilePipelineError(f"{label} must be positive")
    return parsed


def _catalog_spec(catalog_path: Path, model_id: str) -> Any:
    try:
        from costm.native.catalog import load_catalog

        return load_catalog(catalog_path).model(model_id)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise ProfilePipelineError(f"cannot load model catalog: {error}") from error


def _catalog_record(
    catalog_path: Path,
    spec: Any,
    *,
    implementation: Mapping[str, object],
) -> dict[str, object]:
    return {
        "path": os.fspath(catalog_path),
        "sha256": sha256_file(catalog_path),
        "model_id": spec.id,
        "architecture": spec.architecture,
        "batch": spec.batch,
        "dtype": spec.dtype,
        "input_shape": list(spec.input_shape),
        "inputs": [
            {"name": tensor.name, "shape": list(tensor.shape), "dtype": tensor.dtype}
            for tensor in getattr(spec, "inputs", ())
        ]
        or [{"name": "input", "shape": list(spec.input_shape), "dtype": spec.dtype}],
        "outputs": [
            {"name": tensor.name, "shape": list(tensor.shape), "dtype": tensor.dtype}
            for tensor in getattr(spec, "outputs", ())
        ]
        or [{"name": "logits", "shape": [spec.batch, 1000], "dtype": spec.dtype}],
        "implementation": dict(implementation),
        "seed": spec.seed,
    }


def _legacy_classifier_identity(spec: Any) -> bool:
    return (
        spec.architecture in LEGACY_CLASSIFIER_ARCHITECTURES
        and spec.id == f"{spec.architecture}_bs{spec.batch}"
    )


def _legacy_classifier_profile_contract(
    *,
    generator_name: object,
    spec: Any,
    catalog_record: Mapping[str, object],
    artifact_record: Mapping[str, object],
) -> bool:
    return (
        generator_name in LEGACY_PROFILE_GENERATORS
        and _legacy_classifier_identity(spec)
        and set(catalog_record) == LEGACY_CATALOG_RECORD_KEYS
        and "inputs" not in artifact_record
        and "outputs" not in artifact_record
        and "implementation" not in artifact_record
        and len(spec.inputs) == 1
        and spec.inputs[0].name == "input"
        and spec.inputs[0].shape == spec.input_shape
        and spec.inputs[0].dtype == "float32"
        and len(spec.outputs) == 1
        and spec.outputs[0].name == "logits"
        and spec.outputs[0].shape == (spec.batch, 1000)
        and spec.outputs[0].dtype == "float32"
    )


def _metadata_output_contract(
    *,
    spec: Any,
    artifact_record: Mapping[str, object],
    legacy_classifier_contract: bool,
) -> list[dict[str, object]]:
    artifact_outputs = artifact_record.get("outputs")
    if artifact_outputs is None and legacy_classifier_contract:
        return [
            {
                "name": tensor.name,
                "shape": list(tensor.shape),
                "dtype": tensor.dtype,
            }
            for tensor in spec.outputs
        ]
    if not isinstance(artifact_outputs, list) or not artifact_outputs:
        raise ProfilePipelineError("artifact output contract is missing")
    normalized: list[dict[str, object]] = []
    for index, row in enumerate(artifact_outputs):
        if not isinstance(row, Mapping):
            raise ProfilePipelineError(
                f"artifact output contract row {index} is malformed"
            )
        name = row.get("name")
        shape = row.get("shape")
        dtype = row.get("dtype")
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(shape, list)
            or not shape
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in shape
            )
            or not isinstance(dtype, str)
            or not dtype
        ):
            raise ProfilePipelineError(
                f"artifact output contract row {index} is malformed"
            )
        normalized.append({"name": name, "shape": list(shape), "dtype": dtype})
    return normalized


def _validate_workload_metadata_contract(
    metadata: Mapping[str, object],
    *,
    label: str,
    generator_name: object,
    spec: Any,
    catalog_record: Mapping[str, object],
    artifact_record: Mapping[str, object],
    workload: Mapping[str, object],
    expected_repeats: int,
) -> None:
    legacy_classifier_contract = _legacy_classifier_profile_contract(
        generator_name=generator_name,
        spec=spec,
        catalog_record=catalog_record,
        artifact_record=artifact_record,
    )
    expected_fields: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "model_id": spec.id,
        "architecture": spec.architecture,
        "batch": spec.batch,
        "seed": spec.seed,
        "artifact_manifest_sha256": artifact_record.get("manifest_sha256"),
        "input_sha256": artifact_record.get("input_sha256"),
        "weights_sha256": artifact_record.get("weights_sha256"),
        "warmups": workload.get("warmups"),
        "repeats": expected_repeats,
    }
    if "outputs" in metadata or not legacy_classifier_contract:
        expected_fields["outputs"] = _metadata_output_contract(
            spec=spec,
            artifact_record=artifact_record,
            legacy_classifier_contract=legacy_classifier_contract,
        )
    if dict(metadata) != expected_fields:
        raise ProfilePipelineError(
            f"{label} metadata differs from command/artifact contract"
        )


def _artifact_contract(
    artifact_path: Path,
    *,
    spec: Any,
    verify_model_state: bool,
) -> dict[str, object]:
    root = _resolve_directory(artifact_path, "artifact")
    try:
        from costm.runtime.orion_artifacts import build_shared_artifact_contract

        shared = build_shared_artifact_contract(
            root,
            client_id=0,
            architecture=spec.architecture,
            batch=spec.batch,
            model_id=spec.id,
        )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise ProfilePipelineError(f"artifact contract validation failed: {error}") from error
    manifest_path = _resolve_regular_file(root / "manifest.json", "artifact manifest")
    checkpoint_sha = str(shared["checkpoint_sha256"])
    weights_sha = str(shared["weights_sha256"])

    if verify_model_state:
        try:
            from costm.native.catalog import instantiate_model, state_dict_sha256

            model_instance = instantiate_model(spec)
            actual_weights = state_dict_sha256(model_instance)
        except (ImportError, RuntimeError, ValueError, TypeError) as error:
            raise ProfilePipelineError(
                f"cannot materialize catalog model for weight verification: {error}"
            ) from error
        if actual_weights != weights_sha:
            raise ProfilePipelineError(
                "artifact weights hash does not match catalog seed materialization"
            )

    return {
        "root": os.fspath(root),
        "manifest": os.fspath(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "model_id": spec.id,
        "architecture": spec.architecture,
        "batch": spec.batch,
        "dtype": spec.dtype,
        "input_shape": list(spec.input_shape),
        "inputs": shared["inputs"],
        "outputs": shared["outputs"],
        "implementation": shared["implementation"],
        "seed": spec.seed,
        "checkpoint_sha256": checkpoint_sha,
        "weights_sha256": weights_sha,
        "input_sha256": shared["input_sha256"],
        "reference_output_sha256": shared["reference_output_sha256"],
        "weights_verified_from_catalog_seed": bool(verify_model_state),
    }


def _script_hash(path: Path) -> dict[str, object]:
    resolved = _resolve_regular_file(path, "pipeline script")
    return {"path": os.fspath(resolved), "sha256": sha256_file(resolved)}


def _command_record(argv: Sequence[str], *, stdout: str | None = None) -> dict[str, object]:
    record: dict[str, object] = {"argv": [os.fspath(value) for value in argv]}
    if stdout is not None:
        record["stdout"] = stdout
    return record


def _workload_args(
    *,
    python: Path,
    script: Path,
    catalog: Path,
    artifact: Path,
    model_id: str,
    warmups: int,
    repeats: int,
    metadata: Path,
) -> list[str]:
    return [
        os.fspath(python),
        os.fspath(script),
        "workload",
        "--catalog",
        os.fspath(catalog),
        "--artifact",
        os.fspath(artifact),
        "--model-id",
        model_id,
        "--warmups",
        str(warmups),
        "--repeats",
        str(repeats),
        "--metadata",
        os.fspath(metadata),
    ]


def build_command_manifest(
    *,
    model_id: str,
    catalog_path: Path,
    artifact_path: Path,
    output_dir: Path,
    python: Path,
    nsys: str,
    ncu: str,
    nvidia_smi: str,
    warmups: int,
    repeats: int,
    max_threads_sm: int,
    max_shmem_sm: int,
    max_regs_sm: int,
    ai_threshold: float,
    expected_sm_clock_mhz: int = 1380,
) -> dict[str, object]:
    if warmups <= 0 or repeats <= 0:
        raise ProfilePipelineError("warmups and repeats must be positive")
    if max_threads_sm <= 0 or max_shmem_sm <= 0 or max_regs_sm <= 0:
        raise ProfilePipelineError("GPU resource limits must be positive")
    if not math.isfinite(ai_threshold) or ai_threshold <= 0:
        raise ProfilePipelineError("ai_threshold must be positive and finite")
    if isinstance(expected_sm_clock_mhz, bool) or not isinstance(expected_sm_clock_mhz, int) or expected_sm_clock_mhz <= 0:
        raise ProfilePipelineError("expected_sm_clock_mhz must be a positive integer")
    catalog = _resolve_regular_file(catalog_path, "model catalog")
    spec = _catalog_spec(catalog, model_id)
    artifact = _resolve_directory(artifact_path, "artifact")
    artifact_contract = _artifact_contract(artifact, spec=spec, verify_model_state=True)
    python_path = _resolve_executable(python, "Python executable")
    output = _resolve_directory(output_dir, "output directory")
    output.mkdir(parents=True, exist_ok=True)

    script = _resolve_regular_file(Path(__file__), "profile pipeline script")
    grouping_source = _resolve_regular_file(ORION_GROUPING_SOURCE, "Orion generate_file.py")
    command_manifest_path = output / "profile_command.json"
    environment_path = output / "profile_environment.json"
    ncu_raw = output / "output_ncu.raw.csv"
    ncu_csv = output / "output_ncu.csv"
    nsys_prefix = output / "output_nsys"
    nsys_stats_prefix = output / "nsys_stats"
    nsys_csv = output / "output_nsys_gputrace.csv"
    enriched = output / "output_ncu_sms_roofline.csv"
    aggregated_profile = output / f"{model_id}_orion.aggregated.profile"
    final_profile = output / f"{model_id}_orion.profile"
    nsys_workload_metadata = output / "workload_nsys.json"
    ncu_workload_metadata = output / "workload_ncu.json"
    workload_nsys = _workload_args(
        python=python_path,
        script=script,
        catalog=catalog,
        artifact=artifact,
        model_id=model_id,
        warmups=warmups,
        repeats=repeats,
        metadata=nsys_workload_metadata,
    )
    commands: dict[str, object] = {
        "record_environment": _command_record(
            [
                os.fspath(python_path),
                os.fspath(script),
                "record-environment",
                "--command-manifest",
                os.fspath(command_manifest_path),
                "--output",
                os.fspath(environment_path),
                "--nsys",
                nsys,
                "--ncu",
                ncu,
                "--nvidia-smi",
                nvidia_smi,
                "--expected-sm-clock-mhz",
                str(expected_sm_clock_mhz),
            ]
        ),
        "verify_environment": _command_record(
            [
                os.fspath(python_path),
                os.fspath(script),
                "verify-environment",
                "--command-manifest",
                os.fspath(command_manifest_path),
                "--environment",
                os.fspath(environment_path),
                "--nsys",
                nsys,
                "--ncu",
                ncu,
                "--nvidia-smi",
                nvidia_smi,
                "--expected-sm-clock-mhz",
                str(expected_sm_clock_mhz),
            ]
        ),
        "nsys_profile": _command_record(
            [
                nsys,
                "profile",
                "-w",
                "true",
                "-t",
                "cuda,nvtx,osrt,cudnn,cublas",
                "-s",
                "none",
                "-o",
                os.fspath(nsys_prefix),
                "--cudabacktrace=true",
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop",
                "--force-overwrite=true",
                "-x",
                "true",
                *workload_nsys,
            ]
        ),
        "nsys_stats": _command_record(
            [
                nsys,
                "stats",
                "--report",
                "gputrace",
                "--format",
                "csv,column",
                "--output",
                os.fspath(nsys_stats_prefix),
                f"{nsys_prefix}.nsys-rep",
            ]
        ),
        "normalize_nsys": _command_record(
            [
                os.fspath(python_path),
                os.fspath(script),
                "normalize-nsys",
                "--directory",
                os.fspath(output),
                "--prefix",
                os.fspath(nsys_stats_prefix),
                "--output",
                os.fspath(nsys_csv),
            ]
        ),
        "ncu_profile": _command_record(
            [
                ncu,
                "--csv",
                "--clock-control",
                "none",
                "--set",
                "detailed",
                "--profile-from-start",
                "off",
                "--page",
                "raw",
                "--metrics",
                ",".join(
                    (
                        "gpu__time_duration.sum",
                        "launch__block_size",
                        "launch__grid_size",
                        "launch__registers_per_thread",
                        "launch__shared_mem_per_block_static",
                        "launch__thread_count",
                        "launch__occupancy_limit_blocks",
                        "launch__occupancy_limit_registers",
                        "launch__occupancy_limit_shared_mem",
                        "launch__occupancy_limit_warps",
                        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
                        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
                    )
                ),
                "--force-overwrite",
                *_workload_args(
                    python=python_path,
                    script=script,
                    catalog=catalog,
                    artifact=artifact,
                    model_id=model_id,
                    warmups=warmups,
                    repeats=1,
                    metadata=ncu_workload_metadata,
                ),
            ],
            stdout=os.fspath(ncu_raw),
        ),
        "normalize_ncu": _command_record(
            [
                os.fspath(python_path),
                os.fspath(script),
                "normalize-ncu",
                "--input",
                os.fspath(ncu_raw),
                "--output",
                os.fspath(ncu_csv),
            ]
        ),
        "derive_ncu": _command_record(
            [
                os.fspath(python_path),
                os.fspath(script),
                "derive-ncu",
                "--input",
                os.fspath(ncu_csv),
                "--output",
                os.fspath(enriched),
                "--max-threads-sm",
                str(max_threads_sm),
                "--max-shmem-sm",
                str(max_shmem_sm),
                "--max-regs-sm",
                str(max_regs_sm),
                "--ai-threshold",
                str(ai_threshold),
            ]
        ),
        "generate_profile": _command_record(
            [
                os.fspath(python_path),
                os.fspath(script),
                "group-profile",
                "--input",
                os.fspath(enriched),
                "--output",
                os.fspath(aggregated_profile),
                "--model-type",
                (
                    "bert"
                    if spec.architecture
                    in {"bert_base_qa", "distilbert_qa", "roberta_base_qa"}
                    else "vision"
                ),
            ]
        ),
        "canonicalize_profile": _command_record(
            [
                os.fspath(python_path),
                os.fspath(script),
                "canonicalize-profile",
                "--input",
                os.fspath(aggregated_profile),
                "--output",
                os.fspath(final_profile),
            ]
        ),
        "append_terminal": _command_record(
            [
                os.fspath(python_path),
                os.fspath(script),
                "append-terminal",
                "--profile",
                os.fspath(final_profile),
            ]
        ),
        "parse": _command_record(
            [
                os.fspath(python_path),
                os.fspath(script),
                "parse",
                "--command-manifest",
                os.fspath(command_manifest_path),
                "--environment",
                os.fspath(environment_path),
                "--raw-ncu",
                os.fspath(ncu_raw),
                "--normalized-ncu",
                os.fspath(ncu_csv),
                "--enriched-ncu",
                os.fspath(enriched),
                "--nsys-csv",
                os.fspath(nsys_csv),
                "--profile",
                os.fspath(final_profile),
                "--output-manifest",
                os.fspath(output / "profile_manifest.json"),
            ]
        ),
    }
    document: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "orion_eager_profile_command",
        "generator": {"name": SCRIPT_VERSION, "script": _script_hash(script)},
        "catalog": _catalog_record(
            catalog,
            spec,
            implementation=artifact_contract["implementation"],
        ),
        "artifact": artifact_contract,
        "workload": {
            "script": _script_hash(script),
            "python": os.fspath(python_path),
            "warmups": warmups,
            "nsys_repeats": repeats,
            "ncu_repeats": 1,
            "capture_api": "cudaProfilerApi",
            "inference": "catalog eager eval with exact packed artifact inputs",
        },
        "tools": {
            "profile_pipeline": _script_hash(script),
            "upstream_orion_generate_file": _script_hash(grouping_source),
        },
        "commands": commands,
        "outputs": {
            "output_dir": os.fspath(output),
            "raw_ncu_csv": os.fspath(ncu_raw),
            "normalized_ncu_csv": os.fspath(ncu_csv),
            "nsys_gpu_trace_csv": os.fspath(nsys_csv),
            "enriched_ncu_csv": os.fspath(enriched),
            "aggregated_profile": os.fspath(aggregated_profile),
            "profile": os.fspath(final_profile),
            "environment": os.fspath(environment_path),
            "profile_manifest": os.fspath(output / "profile_manifest.json"),
            "command_manifest": os.fspath(command_manifest_path),
            "run_script": os.fspath(output / "run_profile.sh"),
        },
        "filtering": {
            "excluded_name_substrings": list(EXCLUDED_KERNEL_SUBSTRINGS),
            "name_normalization": ["replace <unnamed> with (anonymous namespace)", "strip template suffix after <"],
        },
        "resources": {
            "max_threads_sm": max_threads_sm,
            "max_shmem_sm": max_shmem_sm,
            "max_regs_sm": max_regs_sm,
            "ai_threshold": ai_threshold,
            "expected_sm_clock_mhz": expected_sm_clock_mhz,
        },
    }
    _write_json(command_manifest_path, document)
    _write_run_script(document, command_manifest_path, output / "run_profile.sh")
    return document


def _write_run_script(
    document: Mapping[str, object], command_manifest_path: Path, script_path: Path
) -> None:
    commands = document.get("commands")
    outputs = document.get("outputs")
    if not isinstance(commands, Mapping) or not isinstance(outputs, Mapping):
        raise ProfilePipelineError("command manifest has no commands/outputs")
    output_dir = str(outputs["output_dir"])
    command_path = os.fspath(command_manifest_path)
    environment_path = str(outputs["environment"])
    markers = {
        "environment": os.path.join(output_dir, ".stage.environment.done"),
        "nsys": os.path.join(output_dir, ".stage.nsys.done"),
        "ncu_capture": os.path.join(output_dir, ".stage.ncu_capture.done"),
        "ncu_postprocess": os.path.join(output_dir, ".stage.ncu_postprocess.done"),
        "parse": os.path.join(output_dir, ".stage.parse.done"),
    }

    def rendered_command(name: str) -> str:
        record = commands.get(name)
        if not isinstance(record, Mapping) or not isinstance(record.get("argv"), list):
            raise ProfilePipelineError(f"command {name} is malformed")
        argv = [str(value) for value in record["argv"]]
        rendered = shlex.join(argv)
        if name == "ncu_profile":
            stdout = record.get("stdout")
            if not isinstance(stdout, str):
                raise ProfilePipelineError("ncu_profile has no stdout path")
            return f"{rendered} > {shlex.quote(stdout)} 2> {shlex.quote(stdout + '.stderr')}"
        return rendered

    def stage_body(names: Sequence[str], marker: str, *, guard: bool = True) -> list[str]:
        body: list[str] = []
        command_names = list(names)
        if command_names and command_names[0] == "verify_environment":
            body.append(f"  {rendered_command(command_names.pop(0))}")
        if guard:
            body.extend(
                [
                    f"  if [[ -f {shlex.quote(marker)} ]]; then",
                    "    return",
                    "  fi",
                ]
            )
        body.extend(f"  {rendered_command(name)}" for name in command_names)
        body.append(f"  touch {shlex.quote(marker)}")
        return body

    def stage_function(name: str, names: Sequence[str], marker: str) -> list[str]:
        return [
            f"{name}() {{",
            *stage_body(names, marker),
            "}",
            "",
        ]

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"OUT={shlex.quote(output_dir)}",
        f"COMMAND_MANIFEST={shlex.quote(command_path)}",
        f"ENVIRONMENT={shlex.quote(environment_path)}",
        "mkdir -p \"$OUT\"",
        "MODE=${1:-all}",
        "",
        *stage_function("stage_environment", ("record_environment",), markers["environment"]),
        *stage_function(
            "stage_nsys",
            ("verify_environment", "nsys_profile", "nsys_stats", "normalize_nsys"),
            markers["nsys"],
        ),
        *stage_function(
            "stage_ncu_capture",
            ("verify_environment", "ncu_profile"),
            markers["ncu_capture"],
        ),
        *stage_function(
            "stage_ncu_postprocess",
            (
                "verify_environment",
                "normalize_ncu",
                "derive_ncu",
                "generate_profile",
                "canonicalize_profile",
                "append_terminal",
            ),
            markers["ncu_postprocess"],
        ),
        "stage_ncu() {",
        "  stage_ncu_capture",
        "  stage_ncu_postprocess",
        "}",
        "",
        *stage_function("stage_parse", ("verify_environment", "parse"), markers["parse"]),
        "case \"$MODE\" in",
        "  all)",
        "    stage_environment",
        "    stage_nsys",
        "    stage_ncu",
        "    stage_parse",
        "    ;;",
        "  environment)",
        "    stage_environment",
        "    ;;",
        "  nsys)",
        "    stage_environment",
        "    stage_nsys",
        "    ;;",
        "  ncu)",
        "    stage_environment",
        "    stage_ncu",
        "    ;;",
        "  parse)",
        "    stage_environment",
        "    stage_parse",
        "    ;;",
        "  resume)",
        "    if [[ ! -f \"$ENVIRONMENT\" ]]; then",
        "      rm -f " + shlex.quote(markers["environment"]),
        "      stage_environment",
        "    else",
        f"      {rendered_command('verify_environment')}",
        "    fi",
        "    stage_nsys",
        "    stage_ncu_capture",
        "    stage_ncu_postprocess",
        "    stage_parse",
        "    ;;",
        "  *)",
        "    echo \"usage: $0 [all|environment|nsys|ncu|parse|resume]\" >&2",
        "    exit 2",
        "    ;;",
        "esac",
        "",
    ]
    script_path.write_text("\n".join(lines), encoding="utf-8")
    script_path.chmod(0o755)


def _run_checked(argv: Sequence[str]) -> str:
    try:
        result = subprocess.run(
            list(argv),
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as error:
        raise ProfilePipelineError(f"cannot execute {' '.join(argv)}: {error}") from error
    if result.returncode != 0:
        details = "\n".join(value for value in (result.stdout.strip(), result.stderr.strip()) if value)
        raise ProfilePipelineError(f"command failed ({result.returncode}): {' '.join(argv)}\n{details}")
    return result.stdout.strip()


def record_environment(
    *,
    command_manifest_path: Path,
    output_path: Path,
    nsys: str,
    ncu: str,
    nvidia_smi: str,
    expected_sm_clock_mhz: int = 1380,
) -> dict[str, object]:
    if isinstance(expected_sm_clock_mhz, bool) or not isinstance(expected_sm_clock_mhz, int) or expected_sm_clock_mhz <= 0:
        raise ProfilePipelineError("expected_sm_clock_mhz must be a positive integer")
    command_manifest = _read_json(command_manifest_path, "command manifest")
    expected_hash = sha256_file(_resolve_regular_file(command_manifest_path, "command manifest"))
    resources = command_manifest.get("resources")
    if (
        isinstance(resources, Mapping)
        and "expected_sm_clock_mhz" in resources
        and resources.get("expected_sm_clock_mhz") != expected_sm_clock_mhz
    ):
        raise ProfilePipelineError("expected SM clock differs from command manifest")
    nsys_version = _run_checked((nsys, "--version"))
    ncu_version = _run_checked((ncu, "--version"))
    gpu_query = _run_checked(
        (
            nvidia_smi,
            "--query-gpu=uuid,clocks.max.sm,driver_version",
            "--format=csv,noheader,nounits",
        )
    )
    rows = [line.strip() for line in gpu_query.splitlines() if line.strip()]
    fields = [part.strip() for part in rows[0].split(",")] if len(rows) == 1 else []
    if len(fields) != 3:
        raise ProfilePipelineError(
            "nvidia-smi must return exactly one UUID/max-SM-clock/driver row"
        )
    gpu_uuid, max_clock_text, driver_version = fields
    if not gpu_uuid or gpu_uuid.lower() in {"n/a", "unknown"}:
        raise ProfilePipelineError("nvidia-smi returned no GPU UUID")
    max_clock = _integer_field(max_clock_text, "GPU maximum SM clock", positive=True)
    if expected_sm_clock_mhz > max_clock:
        raise ProfilePipelineError(
            f"expected SM clock {expected_sm_clock_mhz} exceeds GPU maximum {max_clock}"
        )
    if not driver_version or driver_version.lower() in {"n/a", "unknown"}:
        raise ProfilePipelineError("nvidia-smi returned no driver version")
    document = {
        "schema_version": SCHEMA_VERSION,
        "kind": "orion_eager_profile_environment",
        "command_manifest_sha256": expected_hash,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "tools": {
            "nsys": {"executable": nsys, "version": nsys_version},
            "ncu": {"executable": ncu, "version": ncu_version},
            "nvidia_smi": {"executable": nvidia_smi, "version": driver_version},
        },
        "gpu": {
            "uuid": gpu_uuid,
            "max_sm_clock_mhz": max_clock,
            "expected_sm_clock_mhz": expected_sm_clock_mhz,
        },
    }
    _write_json(output_path, document)
    if _read_json(command_manifest_path, "command manifest") != command_manifest:
        raise ProfilePipelineError("command manifest changed while recording environment")
    return document


def verify_environment(
    *,
    command_manifest_path: Path,
    environment_path: Path,
    nsys: str,
    ncu: str,
    nvidia_smi: str,
    expected_sm_clock_mhz: int = 1380,
) -> dict[str, object]:
    """Verify the immutable GPU/tool contract before resuming a stage."""

    command_path = _resolve_regular_file(command_manifest_path, "command manifest")
    if isinstance(expected_sm_clock_mhz, bool) or not isinstance(expected_sm_clock_mhz, int) or expected_sm_clock_mhz <= 0:
        raise ProfilePipelineError("expected_sm_clock_mhz must be a positive integer")
    command_manifest = _read_json(command_path, "command manifest")
    resources = command_manifest.get("resources")
    if not isinstance(resources, Mapping) or resources.get("expected_sm_clock_mhz") != expected_sm_clock_mhz:
        raise ProfilePipelineError("expected SM clock differs from command manifest")
    environment = _validate_environment(
        environment_path,
        command_manifest_hash=sha256_file(command_path),
    )
    expected_tools = {
        "nsys": nsys,
        "ncu": ncu,
        "nvidia_smi": nvidia_smi,
    }
    for name, executable in expected_tools.items():
        recorded = environment["tools"][name]
        if not isinstance(recorded, Mapping):
            raise ProfilePipelineError(f"profile environment has malformed {name} record")
        if str(recorded.get("executable")) != executable:
            raise ProfilePipelineError(
                f"{name} executable differs from recorded environment: "
                f"{executable!r} != {recorded.get('executable')!r}"
            )
        if name != "nvidia_smi":
            current_version = _run_checked((executable, "--version"))
            if current_version != str(recorded.get("version")):
                raise ProfilePipelineError(f"{name} version changed after environment recording")
    expected_gpu = environment["gpu"]
    if not isinstance(expected_gpu, Mapping):
        raise ProfilePipelineError("profile environment has malformed GPU record")
    legacy_clock = "sm_clock_mhz" in expected_gpu
    clock_query = "clocks.sm" if legacy_clock else "clocks.max.sm"
    query = _run_checked(
        (
            nvidia_smi,
            f"--query-gpu=uuid,{clock_query},driver_version",
            "--format=csv,noheader,nounits",
        )
    )
    rows = [line.strip() for line in query.splitlines() if line.strip()]
    fields = [part.strip() for part in rows[0].split(",")] if len(rows) == 1 else []
    if len(fields) != 3:
        raise ProfilePipelineError("nvidia-smi must return exactly one GPU identity/clock/driver row")
    gpu_uuid, clock_text, driver_version = fields
    if gpu_uuid != str(expected_gpu.get("uuid")):
        raise ProfilePipelineError("GPU UUID changed after environment recording")
    clock = _integer_field(clock_text, "GPU SM clock", positive=True)
    if legacy_clock:
        recorded_clock = _integer_field(
            expected_gpu.get("sm_clock_mhz"), "recorded GPU SM clock", positive=True
        )
        if clock != recorded_clock:
            raise ProfilePipelineError("SM clock changed after environment recording")
    else:
        recorded_max = _integer_field(
            expected_gpu.get("max_sm_clock_mhz"), "recorded GPU maximum SM clock", positive=True
        )
        if clock != recorded_max:
            raise ProfilePipelineError("GPU maximum SM clock changed after environment recording")
        recorded_target = _integer_field(
            expected_gpu.get("expected_sm_clock_mhz"), "recorded target SM clock", positive=True
        )
        if recorded_target != expected_sm_clock_mhz or expected_sm_clock_mhz > clock:
            raise ProfilePipelineError("target SM clock is incompatible with GPU maximum")
    recorded_driver = str(environment["tools"]["nvidia_smi"].get("version"))
    if driver_version != recorded_driver:
        raise ProfilePipelineError("GPU driver version changed after environment recording")
    return environment


def _csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    resolved = _resolve_regular_file(path, "CSV input")
    try:
        text = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ProfilePipelineError(f"cannot read CSV {path}: {error}") from error
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if reader.fieldnames is None:
        raise ProfilePipelineError(f"CSV has no header: {path}")
    headers = [str(value) for value in reader.fieldnames]
    rows: list[dict[str, str]] = []
    for line_number, row in enumerate(reader, start=2):
        if None in row:
            raise ProfilePipelineError(f"CSV row {line_number} has extra fields: {path}")
        if any(value is None for value in row.values()):
            raise ProfilePipelineError(f"CSV row {line_number} has missing fields: {path}")
        rows.append({str(key): str(value) for key, value in row.items()})
    if not rows:
        raise ProfilePipelineError(f"CSV has no data rows: {path}")
    return headers, rows


def _name_column(headers: Sequence[str], label: str) -> str:
    for candidate in ("Kernel_Name", "Kernel Name", "Name", "name"):
        if candidate in headers:
            return candidate
    raise ProfilePipelineError(f"{label} has no kernel-name column")


def normalize_kernel_name(value: str) -> str:
    name = value.strip().replace("<unnamed>", "(anonymous namespace)")
    if "<" in name:
        name = name.split("<", 1)[0]
    name = " ".join(name.split())
    # Nsight Compute 2025 and Nsight Systems 2022 demangle the same CUDA
    # symbols with different optional implementation namespaces.  Normalize
    # only those known spelling differences so the strict order check still
    # catches an actual kernel mismatch.
    name = name.replace("at::native::", "at::")
    for namespace in ("engines_precompiled::", "winograd::"):
        name = name.replace(f"cudnn::{namespace}", namespace)
    return name


def _filtered_kernel_names(headers: Sequence[str], rows: Sequence[Mapping[str, str]], label: str) -> list[str]:
    column = _name_column(headers, label)
    names: list[str] = []
    for index, row in enumerate(rows):
        raw_name = row.get(column, "").strip()
        if not raw_name:
            # Nsight Compute's raw page emits one units row immediately after
            # the header. It has no kernel name and is not a record.
            if index == 0:
                continue
            raise ProfilePipelineError(f"{label} row {index} has an empty kernel name")
        if any(token in raw_name.lower() for token in EXCLUDED_KERNEL_SUBSTRINGS):
            continue
        names.append(normalize_kernel_name(raw_name))
    if not names:
        raise ProfilePipelineError(f"{label} has no schedulable kernels after filtering")
    return names


def _hash_names(names: Sequence[str]) -> str:
    payload = "\n".join(names).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _compare_order(expected: Sequence[str], actual: Sequence[str], label: str) -> None:
    if len(expected) != len(actual):
        raise ProfilePipelineError(
            f"kernel count mismatch for {label}: expected {len(expected)}, found {len(actual)}"
        )
    for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
        if left != right:
            raise ProfilePipelineError(
                f"kernel order mismatch for {label} at index {index}: {left!r} != {right!r}"
            )


@dataclass(frozen=True)
class KernelRows:
    headers: tuple[str, ...]
    rows: tuple[dict[str, str], ...]
    names: tuple[str, ...]


def _read_enriched_ncu(path: Path) -> KernelRows:
    headers, rows = _csv_rows(path)
    required = ("Kernel_Name", "Duration(ns)", "SM_needed", "Roofline_prof")
    missing = [field for field in required if field not in headers]
    if missing:
        raise ProfilePipelineError(
            f"enriched NCU CSV is missing required fields {missing}; run the recorded postprocessors"
        )
    filtered_rows: list[dict[str, str]] = []
    for index, row in enumerate(rows):
        raw_name = row["Kernel_Name"]
        if not raw_name.strip():
            if index == 0:
                continue
            raise ProfilePipelineError(f"enriched NCU row {index} has an empty kernel name")
        if any(token in raw_name.lower() for token in EXCLUDED_KERNEL_SUBSTRINGS):
            continue
        duration = _integer_field(row["Duration(ns)"], f"enriched NCU Duration row {index}", positive=True)
        sm_needed = _integer_field(row["SM_needed"], f"enriched NCU SM_needed row {index}", positive=True)
        roofline = _integer_field(row["Roofline_prof"], f"enriched NCU Roofline_prof row {index}")
        if roofline not in (-1, 0, 1):
            raise ProfilePipelineError(f"enriched NCU Roofline_prof row {index} is not -1/0/1")
        normalized = dict(row)
        normalized["Duration(ns)"] = str(duration)
        normalized["SM_needed"] = str(sm_needed)
        normalized["Roofline_prof"] = str(roofline)
        filtered_rows.append(normalized)
    names = tuple(normalize_kernel_name(row["Kernel_Name"]) for row in filtered_rows)
    if not names:
        raise ProfilePipelineError("enriched NCU has no schedulable rows")
    return KernelRows(tuple(headers), tuple(filtered_rows), names)


def _read_kernel_trace(path: Path, label: str) -> tuple[str, ...]:
    headers, rows = _csv_rows(path)
    names: list[str] = []
    column = _name_column(headers, label)
    for index, row in enumerate(rows):
        raw_name = row.get(column, "").strip()
        if not raw_name:
            if index == 0:
                continue
            raise ProfilePipelineError(f"{label} row {index} has an empty kernel name")
        if any(token in raw_name.lower() for token in EXCLUDED_KERNEL_SUBSTRINGS):
            continue
        names.append(normalize_kernel_name(raw_name))
    if not names:
        raise ProfilePipelineError(f"{label} has no schedulable kernels")
    return tuple(names)


def _profile_rows(path: Path) -> tuple[list[dict[str, str]], str]:
    headers, rows = _csv_rows(path)
    if tuple(headers) != PROFILE_COLUMNS:
        raise ProfilePipelineError(
            f"final Orion profile header differs: expected {PROFILE_COLUMNS}, found {tuple(headers)}"
        )
    for index, row in enumerate(rows):
        profile = _integer_field(row["Profile"], f"profile Profile row {index}")
        if profile not in (-1, 0, 1):
            raise ProfilePipelineError(f"profile Profile row {index} is not -1/0/1")
        _integer_field(row["Memory_footprint"], f"profile Memory_footprint row {index}")
        _integer_field(row["SM_usage"], f"profile SM_usage row {index}", positive=True)
        _integer_field(row["Duration"], f"profile Duration row {index}", positive=True)
        if not row["Name"].strip():
            raise ProfilePipelineError(f"profile Name row {index} is empty")
    return rows, sha256_file(_resolve_regular_file(path, "final Orion profile"))


def normalize_ncu_csv(input_path: Path, output_path: Path) -> dict[str, object]:
    source = _resolve_regular_file(input_path, "raw NCU CSV")
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise ProfilePipelineError(f"cannot read raw NCU output: {error}") from error
    header_index: int | None = None
    header: list[str] | None = None
    for index, line in enumerate(lines):
        try:
            candidate = next(csv.reader([line]))
        except csv.Error:
            continue
        if "Kernel Name" in candidate or "Kernel_Name" in candidate:
            header_index = index
            header = candidate
            break
    if header_index is None or header is None:
        raise ProfilePipelineError("raw NCU output has no CSV header containing Kernel Name")
    data_lines = lines[header_index:]
    reader = csv.reader(io.StringIO("\n".join(data_lines), newline=""))
    parsed = list(reader)
    if not parsed or parsed[0] != header:
        raise ProfilePipelineError("raw NCU CSV header could not be parsed")
    for line_number, row in enumerate(parsed[1:], start=header_index + 2):
        if len(row) != len(header):
            raise ProfilePipelineError(
                f"raw NCU CSV row {line_number} has {len(row)} columns; expected {len(header)}"
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(data_lines) + "\n", encoding="utf-8")
    return {
        "input": os.fspath(source),
        "input_sha256": sha256_file(source),
        "output": os.fspath(output_path.resolve()),
        "output_sha256": sha256_file(output_path.resolve(strict=True)),
        "row_count": len(parsed) - 1,
    }


def normalize_nsys_csv(directory: Path, prefix: Path, output_path: Path) -> dict[str, object]:
    """Resolve Nsight Systems' version-dependent stats filename."""

    root = _resolve_directory(directory, "Nsight Systems output directory")
    prefix_path = Path(prefix)
    candidates = [
        prefix_path.with_suffix(".csv"),
        Path(f"{prefix_path}_gputrace.csv"),
        Path(f"{prefix_path}_gputrace_gputrace.csv"),
        Path(f"{prefix_path}_cuda_gpu_trace.csv"),
        Path(f"{prefix_path}_cuda_gpu_trace_cuda_gpu_trace.csv"),
    ]
    existing = [path.resolve() for path in candidates if path.is_file()]
    if not existing:
        stem = prefix_path.name
        existing = sorted(
            path.resolve()
            for pattern in (f"{stem}*gputrace*.csv", f"{stem}*cuda_gpu_trace*.csv")
            for path in root.glob(pattern)
            if path.is_file()
        )
    if len(existing) != 1:
        raise ProfilePipelineError(
            f"expected exactly one Nsight Systems GPU trace CSV, found {existing}"
        )
    source = existing[0]
    headers, rows = _csv_rows(source)
    _name_column(headers, "NSYS GPU trace CSV")
    names = _read_kernel_trace(source, "NSYS GPU trace CSV")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(source.read_bytes())
    return {
        "input": os.fspath(source),
        "input_sha256": sha256_file(source),
        "output": os.fspath(output_path.resolve()),
        "output_sha256": sha256_file(output_path.resolve(strict=True)),
        "kernel_count": len(names),
    }


def _raw_ncu_kernel_names(path: Path) -> tuple[str, ...]:
    source = _resolve_regular_file(path, "raw NCU CSV")
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise ProfilePipelineError(f"cannot read raw NCU CSV: {error}") from error
    header_index: int | None = None
    for index, line in enumerate(lines):
        try:
            candidate = next(csv.reader([line]))
        except csv.Error:
            continue
        if "Kernel Name" in candidate or "Kernel_Name" in candidate:
            header_index = index
            break
    if header_index is None:
        raise ProfilePipelineError("raw NCU output has no kernel-name header")
    parsed = list(csv.DictReader(io.StringIO("\n".join(lines[header_index:]), newline="")))
    if not parsed:
        raise ProfilePipelineError("raw NCU output has no rows")
    headers = list(parsed[0])
    return tuple(_filtered_kernel_names(headers, parsed, "raw NCU CSV"))


def _numeric_value(value: object, label: str, *, positive: bool = False) -> float:
    text = str(value).strip().replace(",", "")
    if not text or text.lower() in {"nan", "n/a", "na", "--", "no data", "inf", "+inf", "-inf"}:
        raise ProfilePipelineError(f"{label} is missing or non-finite: {value!r}")
    try:
        number = float(text)
    except ValueError as error:
        raise ProfilePipelineError(f"{label} is not numeric: {value!r}") from error
    if not math.isfinite(number) or positive and number <= 0:
        raise ProfilePipelineError(f"{label} is not a valid number: {value!r}")
    return number


def _row_value(row: Mapping[str, str], names: Sequence[str], label: str, *, positive: bool = False) -> float:
    for name in names:
        if name in row and str(row[name]).strip():
            return _numeric_value(row[name], f"{label} ({name})", positive=positive)
    raise ProfilePipelineError(f"{label} is absent from the NCU output")


def _metric_rows_to_wide(
    rows: Sequence[Mapping[str, str]], name_column: str
) -> list[dict[str, str]]:
    required = {"Metric Name", "Metric Value"}
    if not rows or not required.issubset(rows[0]):
        return [dict(row) for row in rows]
    grouped: dict[str, dict[str, str]] = {}
    order: list[str] = []
    for index, row in enumerate(rows):
        kernel_name = str(row.get(name_column, "")).strip()
        metric_name = str(row.get("Metric Name", "")).strip()
        metric_value = str(row.get("Metric Value", "")).strip()
        if not kernel_name or not metric_name or not metric_value:
            raise ProfilePipelineError(f"NCU metric row {index} is incomplete")
        identifier = str(row.get("ID", "")).strip()
        key = identifier or kernel_name
        if key not in grouped:
            grouped[key] = {name_column: kernel_name, **{str(k): str(v) for k, v in row.items()}}
            order.append(key)
        elif grouped[key][name_column] != kernel_name:
            raise ProfilePipelineError(f"NCU kernel ID {key!r} maps to multiple names")
        if metric_name in grouped[key] and metric_name not in {"ID", name_column, "Metric Name", "Metric Value"}:
            raise ProfilePipelineError(f"NCU kernel {key!r} repeats metric {metric_name!r}")
        grouped[key][metric_name] = metric_value
    return [grouped[key] for key in order]


def _tuple_product(value: object, label: str) -> float:
    text = str(value).strip()
    if not (text.startswith("(") and text.endswith(")")):
        return _numeric_value(text, label, positive=True)
    try:
        parts = [int(part.strip()) for part in text[1:-1].split(",")]
    except (TypeError, ValueError) as error:
        raise ProfilePipelineError(f"{label} is not a dimension tuple: {value!r}") from error
    if len(parts) != 3 or any(part <= 0 for part in parts):
        raise ProfilePipelineError(f"{label} has invalid dimensions: {value!r}")
    return float(math.prod(parts))


def _row_dimension_product(
    row: Mapping[str, str], scalar_names: Sequence[str], tuple_names: Sequence[str], label: str
) -> int:
    for name in scalar_names:
        if name in row and str(row[name]).strip():
            return _integer_field(round(_numeric_value(row[name], f"{label} ({name})", positive=True)), label, positive=True)
    for name in tuple_names:
        if name in row and str(row[name]).strip():
            return _integer_field(round(_tuple_product(row[name], f"{label} ({name})")), label, positive=True)
    raise ProfilePipelineError(f"{label} is absent from the NCU output")


def _derive_sm_needed(
    *,
    grid: int,
    block: int,
    registers: int,
    shared_memory: int,
    row: Mapping[str, str],
    max_threads_sm: int,
    max_shmem_sm: int,
    max_regs_sm: int,
) -> int:
    occupancy_names = (
        "launch__occupancy_limit_blocks",
        "launch__occupancy_limit_registers",
        "launch__occupancy_limit_shared_mem",
        "launch__occupancy_limit_warps",
    )
    occupancy: list[int] = []
    for name in occupancy_names:
        if name in row and str(row[name]).strip():
            occupancy.append(_integer_field(round(_numeric_value(row[name], name, positive=True)), name, positive=True))
    if len(occupancy) == len(occupancy_names):
        blocks_per_sm = min(occupancy)
    else:
        if block <= 0 or registers <= 0 or shared_memory < 0:
            raise ProfilePipelineError("invalid launch resources for SM derivation")
        by_threads = max_threads_sm // block
        by_regs = max_regs_sm // (registers * block)
        by_shared = max_shmem_sm // shared_memory if shared_memory else by_threads
        blocks_per_sm = min(by_threads, by_regs, by_shared)
    if blocks_per_sm <= 0:
        raise ProfilePipelineError("launch cannot fit one block per SM")
    return max(1, math.ceil(grid / blocks_per_sm))


def derive_ncu_csv(
    input_path: Path,
    output_path: Path,
    *,
    max_threads_sm: int,
    max_shmem_sm: int,
    max_regs_sm: int,
    ai_threshold: float,
) -> dict[str, object]:
    if max_threads_sm <= 0 or max_shmem_sm <= 0 or max_regs_sm <= 0:
        raise ProfilePipelineError("SM resource limits must be positive")
    if not math.isfinite(ai_threshold) or ai_threshold <= 0:
        raise ProfilePipelineError("ai_threshold must be positive and finite")
    headers, rows = _csv_rows(input_path)
    name_column = _name_column(headers, "normalized NCU CSV")
    rows = _metric_rows_to_wide(rows, name_column)
    canonical_rows: list[dict[str, object]] = []
    for index, row in enumerate(rows):
        raw_name = row.get(name_column, "").strip()
        if not raw_name:
            if index == 0:
                continue
            raise ProfilePipelineError(f"normalized NCU row {index} has no kernel name")
        if any(token in raw_name.lower() for token in EXCLUDED_KERNEL_SUBSTRINGS):
            continue
        duration = _row_value(row, ("gpu__time_duration.sum", "Duration(ns)", "Duration"), "Duration", positive=True)
        block = _row_dimension_product(row, ("launch__block_size",), ("Block Size", "Block"), "Block")
        grid = _row_dimension_product(row, ("launch__grid_size",), ("Grid Size", "Grid"), "Grid")
        registers = _integer_field(round(_row_value(row, ("launch__registers_per_thread", "Registers Per Thread", "Registers_Per_Thread"), "registers per thread", positive=True)), "registers per thread", positive=True)
        shared = _integer_field(round(_row_value(row, ("launch__shared_mem_per_block_static", "Static Shared Memory Per Block", "Static_shmem_per_block"), "static shared memory", positive=False)), "static shared memory")
        threads = _row_dimension_product(row, ("launch__thread_count",), ("Number_of_threads",), "thread count")
        number_registers = threads * registers
        compute = _row_value(row, ("sm__throughput.avg.pct_of_peak_sustained_elapsed", "Compute (SM) Throughput", "Compute(SM)(%)"), "SM throughput")
        dram = _row_value(row, ("dram__throughput.avg.pct_of_peak_sustained_elapsed", "DRAM Throughput", "DRAM_Throughput(%)"), "DRAM throughput")
        roofline = 1 if compute >= 60.0 else 0 if dram >= 60.0 else -1
        sm_needed = _derive_sm_needed(
            grid=grid,
            block=block,
            registers=registers,
            shared_memory=shared,
            row=row,
            max_threads_sm=max_threads_sm,
            max_shmem_sm=max_shmem_sm,
            max_regs_sm=max_regs_sm,
        )
        canonical_rows.append(
            {
                "Kernel_Name": raw_name,
                "Duration(ns)": int(round(duration)),
                "Block": block,
                "Grid": grid,
                "Compute(SM)(%)": compute,
                "DRAM_Throughput(%)": dram,
                "Registers_Per_Thread": registers,
                "Static_shmem_per_block": shared,
                "Number_of_threads": threads,
                "Number_of_registers": number_registers,
                "SM_needed": sm_needed,
                "AI(flops/bytes)": "",
                "Roofline_prof": roofline,
            }
        )
    if not canonical_rows:
        raise ProfilePipelineError("NCU output has no schedulable kernels")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CANONICAL_NCU_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(canonical_rows)
    return {
        "input": os.fspath(Path(input_path).resolve()),
        "input_sha256": sha256_file(Path(input_path).resolve()),
        "output": os.fspath(output_path.resolve()),
        "output_sha256": sha256_file(output_path.resolve(strict=True)),
        "kernel_count": len(canonical_rows),
        "kernel_name_sha256": _hash_names([normalize_kernel_name(str(row["Kernel_Name"])) for row in canonical_rows]),
    }


def _orion_group_profile(profile_values: Sequence[int], main_profile: int) -> int:
    values = set(profile_values)
    values.discard(-1)
    if not values:
        return -1
    if values == {0}:
        return 0
    if values == {1}:
        return 1
    if values == {0, 1}:
        return main_profile
    raise ProfilePipelineError(f"unsupported Orion roofline profile set: {sorted(values)}")


def _orion_profile_row(
    name: str,
    profile: int,
    sm_usage: int,
    duration: int,
) -> dict[str, object]:
    return {
        "Name": name,
        "Profile": profile,
        "Memory_footprint": 0,
        "SM_usage": sm_usage,
        "Duration": duration,
    }


def group_orion_profile(
    input_path: Path,
    output_path: Path,
    *,
    model_type: str = "vision",
) -> dict[str, object]:
    """Reproduce Orion's vision/BERT grouping with strict, CSV-safe output.

    The vendored Orion postprocessor writes rows by joining strings with commas,
    which corrupts kernels whose C++ signatures contain commas.  This function
    keeps its grouping decisions and ordering but validates every input field
    and writes with ``csv.DictWriter``.
    """

    if model_type not in {"vision", "bert"}:
        raise ProfilePipelineError(
            "CSV-safe Orion grouping supports model_type=vision or bert, "
            f"got {model_type!r}"
        )
    source = _resolve_regular_file(input_path, "enriched NCU CSV")
    enriched = _read_enriched_ncu(source)
    processed: list[dict[str, object]] = []
    pending_conv: list[tuple[int, int, int]] = []
    convolution_triggers = (
        "scudnn",
        "implicit_convolve_sgemm",
        "explicit_convolve_sgemm",
        "dgrad_engine",
        "wgrad_alg0_engine",
        "wgrad_alg1_engine_NHWC",
        "dgrad2d_alg1_1",
        "wgrad2d_grouped_direct_kernel",
        "dgrad2d_grouped_direct_kernel",
        "conv2d_grouped_direct_kernel",
        "convolve_common_engine_float_NHWC",
        "cutlass_cudnn::Kernel",
        "xmma_cudnn::gemm::kernel",
        "precomputed_convolve_sgemm",
    )
    # cuDNN 9 on Ada emits generic CUTLASS/XMMA kernel names for convolution
    # engines.  Restrict these triggers to the cuDNN branch below so native
    # PyTorch CUTLASS kernels keep their original operation granularity.
    cudnn9_convolution_triggers = (
        "cutlass::Kernel",
        "cutlass__5x_cudnn::Kernel",
        "xmma",
    )
    convolution_parts = (
        "cudnn::winograd",
        "winograd::",
        "cudnn::gemm",
        "computeOffsetsKernel",
        "computeBOffsetsKernel",
        "scalePackedTensor_kernel",
        "fft",
        "nchwToNhwcKernel",
        "nhwcToNchwKernel",
        "nhwcToFoldedNhwcKernel",
        "foldedNhwcToNhwcKernel",
        "nhwcAddPaddingKernel",
        "im2col4d_kernel",
        "init_device_workspace_kernel",
        "kern_precompute_indices",
    )

    def append_conv(row: Mapping[str, str]) -> None:
        pending_conv.append(
            (
                _integer_field(row["SM_needed"], "SM_needed", positive=True),
                _integer_field(row["Duration(ns)"], "Duration(ns)", positive=True),
                _integer_field(row["Roofline_prof"], "Roofline_prof"),
            )
        )

    def emit_conv(main_profile: int) -> None:
        if not pending_conv:
            raise ProfilePipelineError("Orion Conv trigger has no preceding kernel rows")
        sm_usage = max(item[0] for item in pending_conv)
        duration = sum(item[1] for item in pending_conv)
        profile = _orion_group_profile([item[2] for item in pending_conv], main_profile)
        processed.append(_orion_profile_row("Conv", profile, sm_usage, duration))
        pending_conv.clear()

    for row in enriched.rows:
        raw_name = row["Kernel_Name"]
        name = raw_name.replace("<unnamed>", "(anonymous namespace)")
        profile = _integer_field(row["Roofline_prof"], "Roofline_prof")
        sm_usage = _integer_field(row["SM_needed"], "SM_needed", positive=True)
        duration = _integer_field(row["Duration(ns)"], "Duration(ns)", positive=True)
        if "cudnn" in name and "LSTM" not in name:
            if "bn_fw" in name or "bn_bw" in name:
                processed.append(_orion_profile_row("BatchNorm", profile, sm_usage, duration))
            elif any(
                token in name
                for token in (*convolution_triggers, *cudnn9_convolution_triggers)
            ):
                append_conv(row)
                emit_conv(profile)
            elif any(token in name for token in convolution_parts):
                append_conv(row)
            else:
                processed.append(_orion_profile_row(name, profile, sm_usage, duration))
        elif any(token in name for token in convolution_parts):
            # cuDNN 9 drops the top-level ``cudnn`` namespace from helper
            # kernels such as engines_precompiled::{nchw,nhwc} transforms.
            append_conv(row)
        elif any(token in name for token in convolution_triggers):
            append_conv(row)
            emit_conv(profile)
        elif model_type == "vision" and (
            "volta_sgemm_128x64_nn" in name or "volta_sgemm_128x64_nt" in name
        ):
            processed.append(_orion_profile_row("Conv", profile, sm_usage, duration))
        elif "splitKreduce_kernel" in name:
            continue
        else:
            processed.append(_orion_profile_row(name.split("<", 1)[0], profile, sm_usage, duration))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PROFILE_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(processed)
    return {
        "input": os.fspath(source),
        "input_sha256": sha256_file(source),
        "output": os.fspath(output_path.resolve()),
        "output_sha256": sha256_file(output_path.resolve(strict=True)),
        "row_count": len(processed),
        "unflushed_conv_rows": len(pending_conv),
        "semantics": f"orion-generate-file-{model_type}-v1",
    }


def canonicalize_profile(input_path: Path, output_path: Path) -> dict[str, object]:
    source = _resolve_regular_file(input_path, "aggregated Orion profile")
    headers, rows = _csv_rows(source)
    if tuple(headers) != PROFILE_COLUMNS:
        raise ProfilePipelineError(
            f"aggregated profile header differs: expected {PROFILE_COLUMNS}, found {tuple(headers)}"
        )
    normalized: list[dict[str, object]] = []
    for index, row in enumerate(rows):
        name = normalize_kernel_name(row["Name"])
        if not name:
            raise ProfilePipelineError(f"aggregated profile row {index} has an empty name")
        profile = _integer_field(row["Profile"], f"Profile row {index}")
        memory = _integer_field(row["Memory_footprint"], f"Memory_footprint row {index}")
        sm_usage = _integer_field(row["SM_usage"], f"SM_usage row {index}", positive=True)
        duration = _numeric_value(row["Duration"], f"Duration row {index}", positive=True)
        normalized.append(
            {
                "Name": name,
                "Profile": profile,
                "Memory_footprint": memory,
                "SM_usage": sm_usage,
                "Duration": int(duration) if duration.is_integer() else duration,
            }
        )
    if not normalized:
        raise ProfilePipelineError("aggregated Orion profile has no rows")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PROFILE_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(normalized)
    return {
        "input": os.fspath(source),
        "input_sha256": sha256_file(source),
        "output": os.fspath(output_path.resolve()),
        "output_sha256": sha256_file(output_path.resolve(strict=True)),
        "row_count": len(normalized),
    }


def append_terminal_operation(profile_path: Path) -> dict[str, object]:
    """Append Orion's required final unscheduled operation.

    The clean runtime intentionally dispatches ``data_rows - 1`` operations.
    The final row is therefore a real profiled operation, but only the prefix
    is consumed by the scheduler before the request boundary is reported.
    """

    profile = _resolve_regular_file(profile_path, "canonical Orion profile")
    headers, rows = _csv_rows(profile)
    if tuple(headers) != PROFILE_COLUMNS or not rows:
        raise ProfilePipelineError("cannot append terminal operation to an invalid profile")
    terminal = rows[-1]
    if str(terminal.get("Name", "")).startswith("COSTM_TERMINAL::"):
        raise ProfilePipelineError("profile already contains a terminal operation")
    terminal_row = {
        "Name": f"COSTM_TERMINAL::{terminal['Name']}",
        "Profile": terminal["Profile"],
        "Memory_footprint": terminal["Memory_footprint"],
        "SM_usage": terminal["SM_usage"],
        "Duration": terminal["Duration"],
    }
    with profile.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PROFILE_COLUMNS), lineterminator="\n")
        writer.writerow(terminal_row)
    return {
        "path": os.fspath(profile),
        "sha256": sha256_file(profile),
        "row_count": len(rows) + 1,
        "schedulable_operations": len(rows),
        "terminal_source_operation": len(rows) - 1,
    }


def _validate_environment(
    path: Path, *, command_manifest_hash: str
) -> dict[str, object]:
    environment = _read_json(path, "profile environment")
    if environment.get("schema_version") != SCHEMA_VERSION:
        raise ProfilePipelineError("profile environment schema is unsupported")
    if environment.get("command_manifest_sha256") != command_manifest_hash:
        raise ProfilePipelineError("profile environment is bound to a different command manifest")
    tools = environment.get("tools")
    gpu = environment.get("gpu")
    if not isinstance(tools, Mapping) or not isinstance(gpu, Mapping):
        raise ProfilePipelineError("profile environment has no tools/gpu records")
    for tool in ("nsys", "ncu", "nvidia_smi"):
        record = tools.get(tool)
        if not isinstance(record, Mapping) or not str(record.get("version", "")).strip():
            raise ProfilePipelineError(f"profile environment has no {tool} version")
    uuid = str(gpu.get("uuid", "")).strip()
    if not uuid or uuid.lower() in {"n/a", "unknown"}:
        raise ProfilePipelineError("profile environment has no GPU UUID")
    if "max_sm_clock_mhz" in gpu:
        max_clock = _integer_field(
            gpu.get("max_sm_clock_mhz"), "profile GPU maximum SM clock", positive=True
        )
        target_clock = _integer_field(
            gpu.get("expected_sm_clock_mhz"), "profile target SM clock", positive=True
        )
    else:
        max_clock = _integer_field(
            gpu.get("sm_clock_mhz"), "profile GPU SM clock", positive=True
        )
        target_clock = max_clock
    if target_clock > max_clock:
        raise ProfilePipelineError("profile target SM clock exceeds GPU maximum")
    return environment


def parse_profile(
    *,
    command_manifest_path: Path,
    environment_path: Path,
    raw_ncu_path: Path,
    normalized_ncu_path: Path,
    enriched_ncu_path: Path,
    nsys_csv_path: Path,
    profile_path: Path,
    output_manifest_path: Path,
) -> dict[str, object]:
    command_path = _resolve_regular_file(command_manifest_path, "command manifest")
    command_manifest = _read_json(command_path, "command manifest")
    if command_manifest.get("schema_version") != SCHEMA_VERSION or command_manifest.get("kind") != "orion_eager_profile_command":
        raise ProfilePipelineError("unsupported command manifest")
    command_hash = sha256_file(command_path)
    command_generator = command_manifest.get("generator")
    catalog_record = command_manifest.get("catalog")
    artifact_record = command_manifest.get("artifact")
    if (
        not isinstance(command_generator, Mapping)
        or not isinstance(catalog_record, Mapping)
        or not isinstance(artifact_record, Mapping)
    ):
        raise ProfilePipelineError("command manifest has no catalog/artifact contract")
    catalog_path = _resolve_regular_file(Path(str(catalog_record.get("path", ""))), "catalog")
    if sha256_file(catalog_path) != catalog_record.get("sha256"):
        raise ProfilePipelineError("catalog changed after command generation")
    spec = _catalog_spec(catalog_path, str(catalog_record.get("model_id", "")))
    if spec.architecture != catalog_record.get("architecture") or spec.batch != catalog_record.get("batch") or spec.seed != catalog_record.get("seed"):
        raise ProfilePipelineError("catalog model identity changed after command generation")
    current_artifact = _artifact_contract(Path(str(artifact_record.get("root", ""))), spec=spec, verify_model_state=True)
    if current_artifact != dict(artifact_record):
        raise ProfilePipelineError("artifact contract changed after command generation")
    environment = _validate_environment(environment_path, command_manifest_hash=command_hash)

    raw_ncu = _resolve_regular_file(raw_ncu_path, "raw NCU CSV")
    normalized_ncu = _resolve_regular_file(normalized_ncu_path, "normalized NCU CSV")
    enriched_ncu = _resolve_regular_file(enriched_ncu_path, "enriched NCU CSV")
    nsys_csv = _resolve_regular_file(nsys_csv_path, "NSYS GPU trace CSV")
    profile = _resolve_regular_file(profile_path, "final Orion profile")
    raw_headers, raw_rows = _csv_rows(normalized_ncu)
    raw_names = tuple(_filtered_kernel_names(raw_headers, raw_rows, "normalized NCU CSV"))
    raw_ncu_names = _raw_ncu_kernel_names(raw_ncu)
    _compare_order(raw_ncu_names, raw_names, "raw NCU vs normalized NCU")
    enriched = _read_enriched_ncu(enriched_ncu)
    _compare_order(raw_names, enriched.names, "normalized NCU vs enriched NCU")
    nsys_names = _read_kernel_trace(nsys_csv, "NSYS GPU trace CSV")
    workload = command_manifest.get("workload")
    if not isinstance(workload, Mapping):
        raise ProfilePipelineError("command manifest has no workload contract")
    nsys_repeats = _positive_int(workload.get("nsys_repeats"), "NSYS repeats")
    ncu_repeats = _positive_int(workload.get("ncu_repeats"), "NCU repeats")
    if len(raw_names) % ncu_repeats != 0 or len(nsys_names) % nsys_repeats != 0:
        raise ProfilePipelineError("captured kernel counts are not divisible by workload repeats")
    ncu_per_forward = len(raw_names) // ncu_repeats
    nsys_per_forward = len(nsys_names) // nsys_repeats
    if ncu_per_forward != nsys_per_forward or ncu_per_forward <= 0:
        raise ProfilePipelineError(
            "NCU and NSYS per-forward kernel counts differ: "
            f"{ncu_per_forward} != {nsys_per_forward}"
        )
    ncu_forward = raw_names[:ncu_per_forward]
    nsys_forward = nsys_names[:nsys_per_forward]
    for repeat in range(ncu_repeats):
        begin = repeat * ncu_per_forward
        _compare_order(
            ncu_forward,
            raw_names[begin : begin + ncu_per_forward],
            f"NCU repeat {repeat}",
        )
    for repeat in range(nsys_repeats):
        begin = repeat * nsys_per_forward
        _compare_order(
            nsys_forward,
            nsys_names[begin : begin + nsys_per_forward],
            f"NSYS repeat {repeat}",
        )
    _compare_order(ncu_forward, nsys_forward, "NCU vs NSYS first forward")
    if len(enriched.names) != ncu_per_forward:
        raise ProfilePipelineError(
            "canonical NCU rows must represent exactly one eager forward"
        )
    output_contract = command_manifest.get("outputs")
    if not isinstance(output_contract, Mapping):
        raise ProfilePipelineError("command manifest has no output contract")
    output_root = Path(str(output_contract.get("output_dir", "")))
    expected_nsys_metadata = output_root / "workload_nsys.json"
    expected_ncu_metadata = output_root / "workload_ncu.json"
    workload_metadata: dict[str, dict[str, object]] = {}
    for label, path, expected_repeats in (
        ("workload_nsys", expected_nsys_metadata, nsys_repeats),
        ("workload_ncu", expected_ncu_metadata, ncu_repeats),
    ):
        metadata_path = _resolve_regular_file(path, f"{label} metadata")
        metadata = _read_json(metadata_path, f"{label} metadata")
        _validate_workload_metadata_contract(
            metadata,
            label=label,
            generator_name=command_generator.get("name"),
            spec=spec,
            catalog_record=catalog_record,
            artifact_record=artifact_record,
            workload=workload,
            expected_repeats=expected_repeats,
        )
        workload_metadata[label] = {**metadata, "path": os.fspath(metadata_path), "sha256": sha256_file(metadata_path)}
    profile_rows, profile_hash = _profile_rows(profile)
    if len(profile_rows) < 2:
        raise ProfilePipelineError("Orion profile requires a schedulable prefix and terminal row")
    terminal_name = profile_rows[-1].get("Name", "")
    if not terminal_name.startswith("COSTM_TERMINAL::"):
        raise ProfilePipelineError("Orion profile has no explicit terminal operation")

    source_rows: dict[str, object] = {}
    environment_file = _resolve_regular_file(environment_path, "profile environment")
    for label, path in (
        ("command_manifest", command_path),
        ("environment", environment_file),
        ("raw_ncu_csv", raw_ncu),
        ("normalized_ncu_csv", normalized_ncu),
        ("enriched_ncu_csv", enriched_ncu),
        ("nsys_gpu_trace_csv", nsys_csv),
        ("profile", profile),
        ("workload_nsys", expected_nsys_metadata.resolve(strict=True)),
        ("workload_ncu", expected_ncu_metadata.resolve(strict=True)),
    ):
        source_rows[label] = {
            "path": os.fspath(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    document: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "orion_eager_profile",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": {
            "name": SCRIPT_VERSION,
            "command_manifest_path": os.fspath(command_path),
            "command_manifest_sha256": command_hash,
            "script": _script_hash(Path(__file__).resolve()),
            "upstream_orion_generate_file": _script_hash(ORION_GROUPING_SOURCE),
        },
        "catalog": dict(catalog_record),
        "artifact": dict(artifact_record),
        "environment": environment,
        "workload_metadata": workload_metadata,
        "sources": source_rows,
        "filtering": command_manifest.get("filtering"),
        "kernel_contract": {
            "raw_ncu_kernel_count": len(raw_names),
            "raw_ncu_report_kernel_count": len(raw_ncu_names),
            "enriched_ncu_kernel_count": len(enriched.names),
            "nsys_kernel_count": len(nsys_names),
            "ncu_repeats": ncu_repeats,
            "nsys_repeats": nsys_repeats,
            "kernels_per_forward": ncu_per_forward,
            "order_match": True,
            "normalized_name_sha256": _hash_names(ncu_forward),
        },
        "profile": {
            "path": os.fspath(profile),
            "sha256": profile_hash,
            "row_count": len(profile_rows),
            "header": list(PROFILE_COLUMNS),
            "operation_count": len(profile_rows) - 1,
            "terminal_offset": 1,
            "terminal_source_operation": len(profile_rows) - 2,
        },
    }
    _write_json(output_manifest_path, document)
    return document


def validate_profile_manifest(path: Path) -> dict[str, object]:
    manifest_path = _resolve_regular_file(path, "profile manifest")
    manifest = _read_json(manifest_path, "profile manifest")
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("kind") != "orion_eager_profile":
        raise ProfilePipelineError("unsupported profile manifest")
    generator = manifest.get("generator")
    if not isinstance(generator, Mapping):
        raise ProfilePipelineError("profile manifest has no generator record")
    command_path_text = generator.get("command_manifest_path")
    command_hash = generator.get("command_manifest_sha256")
    if not isinstance(command_hash, str):
        raise ProfilePipelineError("profile manifest has no command manifest hash")
    sources = manifest.get("sources")
    if not isinstance(sources, Mapping):
        raise ProfilePipelineError("profile manifest has no source records")
    resolved_sources: dict[str, Path] = {}
    for label, record in sources.items():
        if not isinstance(record, Mapping):
            raise ProfilePipelineError(f"source record {label} is malformed")
        source = _resolve_regular_file(Path(str(record.get("path", ""))), f"source {label}")
        if source.stat().st_size != record.get("bytes") or sha256_file(source) != record.get("sha256"):
            raise ProfilePipelineError(f"source hash changed: {label}")
        resolved_sources[str(label)] = source
    profile_record = manifest.get("profile")
    if not isinstance(profile_record, Mapping):
        raise ProfilePipelineError("profile manifest has no profile record")
    profile = _resolve_regular_file(Path(str(profile_record.get("path", ""))), "final profile")
    rows, profile_hash = _profile_rows(profile)
    if profile_hash != profile_record.get("sha256") or len(rows) != profile_record.get("row_count"):
        raise ProfilePipelineError("final profile changed after manifest generation")
    if command_path_text is None:
        raise ProfilePipelineError("profile manifest has no command manifest path")
    command_path = _resolve_regular_file(Path(str(command_path_text)), "command manifest")
    if sha256_file(command_path) != command_hash:
        raise ProfilePipelineError("command manifest changed after profile generation")
    if resolved_sources.get("command_manifest") != command_path:
        raise ProfilePipelineError("command manifest source record differs")
    command_manifest = _read_json(command_path, "command manifest")
    catalog_record = command_manifest.get("catalog")
    artifact_record = command_manifest.get("artifact")
    if not isinstance(catalog_record, Mapping) or not isinstance(artifact_record, Mapping):
        raise ProfilePipelineError("command manifest has no catalog/artifact contract")
    if (
        manifest.get("catalog") != dict(catalog_record)
        or manifest.get("artifact") != dict(artifact_record)
    ):
        raise ProfilePipelineError(
            "embedded catalog/artifact contract differs from command manifest"
        )
    catalog_path = _resolve_regular_file(Path(str(catalog_record.get("path", ""))), "catalog")
    spec = _catalog_spec(catalog_path, str(catalog_record.get("model_id", "")))
    current_artifact = _artifact_contract(
        Path(str(artifact_record.get("root", ""))),
        spec=spec,
        verify_model_state=True,
    )
    current_catalog_record = _catalog_record(
        catalog_path,
        spec,
        implementation=current_artifact["implementation"],
    )
    current_catalog_identity = {
        "model_id": spec.id,
        "architecture": spec.architecture,
        "batch": spec.batch,
        "dtype": spec.dtype,
        "input_shape": list(spec.input_shape),
        "seed": spec.seed,
    }
    recorded_catalog_identity = {
        key: catalog_record.get(key) for key in current_catalog_identity
    }
    legacy_classifier_contract = _legacy_classifier_profile_contract(
        generator_name=generator.get("name"),
        spec=spec,
        catalog_record=catalog_record,
        artifact_record=artifact_record,
    )
    if legacy_classifier_contract:
        catalog_matches = current_catalog_identity == recorded_catalog_identity
    else:
        catalog_matches = dict(catalog_record) == current_catalog_record
    if not catalog_matches:
        raise ProfilePipelineError("catalog changed after profile generation")
    artifact_matches = current_artifact == dict(artifact_record)
    if legacy_classifier_contract:
        artifact_matches = {
            key: value
            for key, value in current_artifact.items()
            if key not in {"inputs", "outputs", "implementation"}
        } == dict(artifact_record)
    if not artifact_matches:
        raise ProfilePipelineError("artifact contract changed after profile generation")
    environment_path = resolved_sources.get("environment")
    if environment_path is None:
        raise ProfilePipelineError("profile manifest has no environment source")
    environment = _validate_environment(environment_path, command_manifest_hash=command_hash)
    if environment != manifest.get("environment"):
        raise ProfilePipelineError("embedded profile environment differs from its source")
    workload_metadata = manifest.get("workload_metadata")
    if not isinstance(workload_metadata, Mapping):
        raise ProfilePipelineError("profile manifest has no workload metadata")
    workload = command_manifest.get("workload")
    if not isinstance(workload, Mapping):
        raise ProfilePipelineError("command manifest has no workload contract")
    for label, repeats_key in (
        ("workload_nsys", "nsys_repeats"),
        ("workload_ncu", "ncu_repeats"),
    ):
        metadata_path = resolved_sources.get(label)
        embedded = workload_metadata.get(label)
        if metadata_path is None or not isinstance(embedded, Mapping):
            raise ProfilePipelineError(f"profile manifest has no {label} evidence")
        actual = _read_json(metadata_path, f"{label} metadata")
        _validate_workload_metadata_contract(
            actual,
            label=label,
            generator_name=generator.get("name"),
            spec=spec,
            catalog_record=catalog_record,
            artifact_record=artifact_record,
            workload=workload,
            expected_repeats=_positive_int(
                workload.get(repeats_key), f"{label} repeats"
            ),
        )
        expected = {key: value for key, value in embedded.items() if key not in {"path", "sha256"}}
        if (
            actual != expected
            or embedded.get("path") != os.fspath(metadata_path)
            or embedded.get("sha256") != sha256_file(metadata_path)
        ):
            raise ProfilePipelineError(f"embedded {label} metadata differs from its source")

    required_sources = {
        "raw_ncu_csv",
        "normalized_ncu_csv",
        "enriched_ncu_csv",
        "nsys_gpu_trace_csv",
    }
    if not required_sources.issubset(resolved_sources):
        raise ProfilePipelineError("profile manifest is missing trace source records")
    raw_names = _raw_ncu_kernel_names(resolved_sources["raw_ncu_csv"])
    headers, normalized_rows = _csv_rows(resolved_sources["normalized_ncu_csv"])
    normalized_names = tuple(
        _filtered_kernel_names(headers, normalized_rows, "normalized NCU CSV")
    )
    enriched_names = _read_enriched_ncu(
        resolved_sources["enriched_ncu_csv"]
    ).names
    nsys_names = _read_kernel_trace(
        resolved_sources["nsys_gpu_trace_csv"], "NSYS GPU trace CSV"
    )
    _compare_order(raw_names, normalized_names, "raw NCU vs normalized NCU")
    _compare_order(raw_names, enriched_names, "raw NCU vs enriched NCU")
    nsys_repeats = _positive_int(workload.get("nsys_repeats"), "NSYS repeats")
    ncu_repeats = _positive_int(workload.get("ncu_repeats"), "NCU repeats")
    if len(raw_names) % ncu_repeats != 0 or len(nsys_names) % nsys_repeats != 0:
        raise ProfilePipelineError("captured kernel counts are not divisible by workload repeats")
    kernels_per_forward = len(raw_names) // ncu_repeats
    if kernels_per_forward <= 0 or len(nsys_names) // nsys_repeats != kernels_per_forward:
        raise ProfilePipelineError("NCU and NSYS per-forward kernel counts differ")
    if len(enriched_names) != kernels_per_forward:
        raise ProfilePipelineError(
            "canonical NCU rows must represent exactly one eager forward"
        )
    canonical_forward = raw_names[:kernels_per_forward]
    for repeat in range(ncu_repeats):
        begin = repeat * kernels_per_forward
        _compare_order(
            canonical_forward,
            raw_names[begin : begin + kernels_per_forward],
            f"NCU repeat {repeat}",
        )
    for repeat in range(nsys_repeats):
        begin = repeat * kernels_per_forward
        _compare_order(
            canonical_forward,
            nsys_names[begin : begin + kernels_per_forward],
            f"NSYS repeat {repeat}",
        )
    kernel_contract = manifest.get("kernel_contract")
    expected_kernel_contract = {
        "raw_ncu_kernel_count": len(raw_names),
        "raw_ncu_report_kernel_count": len(raw_names),
        "enriched_ncu_kernel_count": len(enriched_names),
        "nsys_kernel_count": len(nsys_names),
        "ncu_repeats": ncu_repeats,
        "nsys_repeats": nsys_repeats,
        "kernels_per_forward": kernels_per_forward,
        "order_match": True,
        "normalized_name_sha256": _hash_names(canonical_forward),
    }
    if kernel_contract != expected_kernel_contract:
        raise ProfilePipelineError("kernel contract differs from trace evidence")
    if (
        not rows
        or not rows[-1].get("Name", "").startswith("COSTM_TERMINAL::")
        or profile_record.get("operation_count") != len(rows) - 1
        or profile_record.get("terminal_offset") != 1
    ):
        raise ProfilePipelineError("profile terminal operation contract differs")
    return manifest


def _run_workload(args: argparse.Namespace) -> int:
    try:
        import numpy as np
        import torch
    except ImportError as error:
        raise ProfilePipelineError(f"PyTorch and NumPy are required for workload: {error}") from error
    catalog_path = _resolve_regular_file(args.catalog, "model catalog")
    spec = _catalog_spec(catalog_path, args.model_id)
    if args.seed is not None and args.seed != spec.seed:
        raise ProfilePipelineError("workload seed differs from catalog seed")
    artifact_contract = _artifact_contract(args.artifact, spec=spec, verify_model_state=True)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device.index)
    torch.backends.cudnn.benchmark = False
    from costm.native.models import invoke_model, normalize_outputs

    model = __import__("costm.native.catalog", fromlist=["instantiate_model"]).instantiate_model(spec)
    model = model.to(device)
    input_bytes = Path(artifact_contract["root"]).joinpath("reference/input.bin").read_bytes()
    inputs: dict[str, object] = {}
    numpy_dtypes = {"float32": np.float32, "int64": np.int64}
    for row in artifact_contract["inputs"]:
        offset = int(row["offset"])
        byte_count = int(row["bytes"])
        payload = input_bytes[offset : offset + byte_count]
        if hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise ProfilePipelineError(f"artifact input slice changed: {row['name']}")
        shape = tuple(int(value) for value in row["shape"])
        array = np.frombuffer(payload, dtype=numpy_dtypes[row["dtype"]]).reshape(shape).copy()
        inputs[str(row["name"])] = torch.from_numpy(array).to(device)
    with torch.inference_mode():
        for _ in range(args.warmups):
            invoke_model(model, spec, inputs)
        torch.cuda.synchronize()
        torch.cuda.profiler.cudart().cudaProfilerStart()
        for _ in range(args.repeats):
            output = invoke_model(model, spec, inputs)
        torch.cuda.synchronize()
        torch.cuda.profiler.cudart().cudaProfilerStop()
    normalized_outputs = normalize_outputs(spec, output)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "model_id": spec.id,
        "architecture": spec.architecture,
        "batch": spec.batch,
        "seed": spec.seed,
        "artifact_manifest_sha256": artifact_contract["manifest_sha256"],
        "input_sha256": artifact_contract["input_sha256"],
        "weights_sha256": artifact_contract["weights_sha256"],
        "outputs": [
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).removeprefix("torch."),
            }
            for name, tensor in normalized_outputs
        ],
        "warmups": args.warmups,
        "repeats": args.repeats,
    }
    _write_json(args.metadata, metadata)
    return 0


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    command = subparsers.add_parser("command", help="generate a reproducible profile command plan")
    command.add_argument("--model-id", required=True)
    command.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    command.add_argument("--artifact", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--python", type=Path, default=Path(sys.executable))
    command.add_argument("--nsys", default="nsys")
    command.add_argument("--ncu", default="ncu")
    command.add_argument("--nvidia-smi", default="nvidia-smi")
    command.add_argument("--warmups", type=int, default=10)
    command.add_argument("--repeats", type=int, default=50)
    command.add_argument("--max-threads-sm", type=int, default=2048)
    command.add_argument("--max-shmem-sm", type=int, default=65536)
    command.add_argument("--max-regs-sm", type=int, default=65536)
    command.add_argument("--ai-threshold", type=float, default=9.2)
    command.add_argument("--expected-sm-clock-mhz", type=int, required=True)

    environment = subparsers.add_parser("record-environment", help="record Nsight and GPU identity")
    environment.add_argument("--command-manifest", type=Path, required=True)
    environment.add_argument("--output", type=Path, required=True)
    environment.add_argument("--nsys", default="nsys")
    environment.add_argument("--ncu", default="ncu")
    environment.add_argument("--nvidia-smi", default="nvidia-smi")
    environment.add_argument("--expected-sm-clock-mhz", type=int, required=True)

    verify = subparsers.add_parser("verify-environment", help="verify the recorded GPU/tool contract")
    verify.add_argument("--command-manifest", type=Path, required=True)
    verify.add_argument("--environment", type=Path, required=True)
    verify.add_argument("--nsys", default="nsys")
    verify.add_argument("--ncu", default="ncu")
    verify.add_argument("--nvidia-smi", default="nvidia-smi")
    verify.add_argument("--expected-sm-clock-mhz", type=int, required=True)

    normalize = subparsers.add_parser("normalize-ncu", help="strip Nsight preamble and validate CSV")
    normalize.add_argument("--input", type=Path, required=True)
    normalize.add_argument("--output", type=Path, required=True)

    normalize_nsys = subparsers.add_parser("normalize-nsys", help="resolve Nsight Systems stats CSV")
    normalize_nsys.add_argument("--directory", type=Path, required=True)
    normalize_nsys.add_argument("--prefix", type=Path, required=True)
    normalize_nsys.add_argument("--output", type=Path, required=True)

    parse = subparsers.add_parser("parse", help="validate traces and write profile manifest")
    parse.add_argument("--command-manifest", type=Path, required=True)
    parse.add_argument("--environment", type=Path, required=True)
    parse.add_argument("--raw-ncu", type=Path, required=True)
    parse.add_argument("--normalized-ncu", type=Path, required=True)
    parse.add_argument("--enriched-ncu", type=Path, required=True)
    parse.add_argument("--nsys-csv", type=Path, required=True)
    parse.add_argument("--profile", type=Path, required=True)
    parse.add_argument("--output-manifest", type=Path, required=True)

    validate = subparsers.add_parser("validate", help="revalidate a profile manifest")
    validate.add_argument("--manifest", type=Path, required=True)

    derive = subparsers.add_parser("derive-ncu", help="convert NCU wide CSV to canonical kernel rows")
    derive.add_argument("--input", type=Path, required=True)
    derive.add_argument("--output", type=Path, required=True)
    derive.add_argument("--max-threads-sm", type=int, default=2048)
    derive.add_argument("--max-shmem-sm", type=int, default=65536)
    derive.add_argument("--max-regs-sm", type=int, default=65536)
    derive.add_argument("--ai-threshold", type=float, default=9.2)

    canonical = subparsers.add_parser("canonicalize-profile", help="canonicalize Orion's five-column profile")
    canonical.add_argument("--input", type=Path, required=True)
    canonical.add_argument("--output", type=Path, required=True)

    group = subparsers.add_parser("group-profile", help="CSV-safe Orion vision grouping")
    group.add_argument("--input", type=Path, required=True)
    group.add_argument("--output", type=Path, required=True)
    group.add_argument("--model-type", default="vision")

    terminal = subparsers.add_parser("append-terminal", help="append Orion's terminal profile row")
    terminal.add_argument("--profile", type=Path, required=True)

    workload = subparsers.add_parser("workload", help="run the deterministic eager workload")
    workload.add_argument("--model-id", required=True)
    workload.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    workload.add_argument("--artifact", type=Path, required=True)
    workload.add_argument("--seed", type=int)
    workload.add_argument("--warmups", type=int, required=True)
    workload.add_argument("--repeats", type=int, required=True)
    workload.add_argument("--metadata", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.command == "command":
            document = build_command_manifest(
                model_id=args.model_id,
                catalog_path=args.catalog,
                artifact_path=args.artifact,
                output_dir=args.output_dir,
                python=args.python,
                nsys=args.nsys,
                ncu=args.ncu,
                nvidia_smi=args.nvidia_smi,
                warmups=args.warmups,
                repeats=args.repeats,
                max_threads_sm=args.max_threads_sm,
                max_shmem_sm=args.max_shmem_sm,
                max_regs_sm=args.max_regs_sm,
                ai_threshold=args.ai_threshold,
                expected_sm_clock_mhz=args.expected_sm_clock_mhz,
            )
            print(json.dumps({"command_manifest": document["outputs"]["command_manifest"]}, sort_keys=True))
            return 0
        if args.command == "record-environment":
            record_environment(
                command_manifest_path=args.command_manifest,
                output_path=args.output,
                nsys=args.nsys,
                ncu=args.ncu,
                nvidia_smi=args.nvidia_smi,
                expected_sm_clock_mhz=args.expected_sm_clock_mhz,
            )
            return 0
        if args.command == "verify-environment":
            print(
                json.dumps(
                    verify_environment(
                        command_manifest_path=args.command_manifest,
                        environment_path=args.environment,
                        nsys=args.nsys,
                        ncu=args.ncu,
                        nvidia_smi=args.nvidia_smi,
                        expected_sm_clock_mhz=args.expected_sm_clock_mhz,
                    ),
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "normalize-ncu":
            print(json.dumps(normalize_ncu_csv(args.input, args.output), sort_keys=True))
            return 0
        if args.command == "normalize-nsys":
            print(
                json.dumps(
                    normalize_nsys_csv(args.directory, args.prefix, args.output),
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "parse":
            parse_profile(
                command_manifest_path=args.command_manifest,
                environment_path=args.environment,
                raw_ncu_path=args.raw_ncu,
                normalized_ncu_path=args.normalized_ncu,
                enriched_ncu_path=args.enriched_ncu,
                nsys_csv_path=args.nsys_csv,
                profile_path=args.profile,
                output_manifest_path=args.output_manifest,
            )
            return 0
        if args.command == "derive-ncu":
            print(
                json.dumps(
                    derive_ncu_csv(
                        args.input,
                        args.output,
                        max_threads_sm=args.max_threads_sm,
                        max_shmem_sm=args.max_shmem_sm,
                        max_regs_sm=args.max_regs_sm,
                        ai_threshold=args.ai_threshold,
                    ),
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "canonicalize-profile":
            print(json.dumps(canonicalize_profile(args.input, args.output), sort_keys=True))
            return 0
        if args.command == "group-profile":
            print(
                json.dumps(
                    group_orion_profile(
                        args.input,
                        args.output,
                        model_type=args.model_type,
                    ),
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "append-terminal":
            print(json.dumps(append_terminal_operation(args.profile), sort_keys=True))
            return 0
        if args.command == "validate":
            validate_profile_manifest(args.manifest)
            return 0
        if args.command == "workload":
            return _run_workload(args)
        raise ProfilePipelineError(f"unsupported command {args.command}")
    except ProfilePipelineError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EXCLUDED_KERNEL_SUBSTRINGS",
    "PROFILE_COLUMNS",
    "ProfilePipelineError",
    "SCRIPT_VERSION",
    "build_command_manifest",
    "append_terminal_operation",
    "canonicalize_profile",
    "derive_ncu_csv",
    "group_orion_profile",
    "normalize_kernel_name",
    "normalize_ncu_csv",
    "normalize_nsys_csv",
    "parse_profile",
    "record_environment",
    "verify_environment",
    "sha256_file",
    "validate_profile_manifest",
]
