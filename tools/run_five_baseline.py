#!/usr/bin/env python3
"""Prepare, run, and report the real single-GPU five-baseline matrix."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from typing import Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.runtime.lane_manager import IsolatedMPS  # noqa: E402


SETS = ("n3", "n5", "n7")
MECHANISMS = ("costm", "bless", "igniter", "orion", "mps")
REPORT_LABELS = {
    "costm": "CoSTM",
    "bless": "BLESS",
    "igniter": "iGniter",
    "orion": "Orion",
    "mps": "MPS-limited",
}
READERS = {
    "costm": "request_csv",
    "bless": "request_csv",
    "igniter": "request_csv",
    "orion": "orion_jsonl",
    "mps": "request_csv",
}
MPS_QUOTAS = {
    "n3": (18, 18, 18),
    "n5": (14, 14, 14, 14, 14),
    "n7": (10, 10, 10, 10, 10, 10, 10),
}
IGNITER_QUOTAS = {
    "n3": (26, 16, 12),
    "n5": (6, 14, 26, 20, 6),
    "n7": (8, 12, 18, 10, 10, 8, 6),
}
STATIC_BASELINE_SM_BOUNDS = {
    "n3": (54, 54),
    "n5": (70, 72),
    "n7": (70, 72),
}
DEFAULT_ORION_MAX_BE_DURATION = 400000
MPS_ENVIRONMENT = (
    "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
    "CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING",
    "CUDA_MPS_LOG_DIRECTORY",
    "CUDA_MPS_PIPE_DIRECTORY",
    "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT",
)


class MatrixError(RuntimeError):
    """Raised when the formal five-baseline contract is incomplete."""


@dataclass(frozen=True)
class Cell:
    set_name: str
    mechanism: str
    repeat: int


def _json(path: Path) -> dict[str, object]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise MatrixError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(document, dict):
        raise MatrixError(f"JSON root must be an object: {path}")
    return document


def _write_json(path: Path, document: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _models(case: Mapping[str, object]) -> list[Mapping[str, object]]:
    raw = case.get("models")
    if not isinstance(raw, list) or not raw or any(
        not isinstance(model, Mapping) for model in raw
    ):
        raise MatrixError("case model list is invalid")
    return list(raw)  # type: ignore[return-value]


def _arrival_specs(case: Mapping[str, object]) -> list[Mapping[str, object]]:
    metadata = case.get("arrival_metadata")
    raw = metadata.get("specs") if isinstance(metadata, Mapping) else None
    if not isinstance(raw, list) or any(not isinstance(spec, Mapping) for spec in raw):
        raise MatrixError("case arrival metadata is invalid")
    return list(raw)  # type: ignore[return-value]


def _case_path(case_root: Path, set_name: str) -> Path:
    return case_root / f"{set_name}_low" / "case.json"


def _load_cases(
    case_root: Path,
    physical_sm: int,
    selected_sets: Sequence[str] = SETS,
) -> dict[str, dict[str, object]]:
    cases: dict[str, dict[str, object]] = {}
    for set_name in selected_sets:
        path = _case_path(case_root, set_name).resolve(strict=True)
        case = _json(path)
        models = _models(case)
        specs = _arrival_specs(case)
        expected_count = int(set_name[1:])
        gpu = case.get("gpu_contract")
        arrival = Path(str(case.get("arrival", ""))).resolve(strict=True)
        if (
            len(models) != expected_count
            or len(specs) != expected_count
            or not isinstance(gpu, Mapping)
            or gpu.get("physical_sm") != physical_sm
            or _sha256(arrival) != case.get("arrival_sha256")
        ):
            raise MatrixError(f"case contract differs for {set_name}: {path}")
        expected_roles = ["BE"] * (expected_count - 1) + ["HP"]
        if [model.get("role") for model in models] != expected_roles:
            raise MatrixError(f"case role order differs for {set_name}")
        for client_id, model in enumerate(models):
            if (
                model.get("client_id") != client_id
                or model.get("batch") != 4
                or not Path(str(model.get("artifact", ""))).is_dir()
                or not Path(str(model.get("profile", ""))).is_file()
            ):
                raise MatrixError(f"case model binding is invalid: {set_name}/{client_id}")
        cases[set_name] = case
    return cases


def _stage_profiles(
    cases: Mapping[str, Mapping[str, object]],
    *,
    profile_root: Path,
    staged_root: Path,
) -> dict[str, str]:
    relative_root = Path("benchmarking/model_kernels/v100/ada4090_costm")
    destination_root = staged_root / relative_root
    destination_root.mkdir(parents=True, exist_ok=True)
    staged: dict[str, str] = {}
    unique_models = {
        str(model["model_id"]): model
        for case in cases.values()
        for model in _models(case)
    }
    for model_id in sorted(unique_models):
        source = (profile_root / model_id / f"{model_id}_orion.profile").resolve(
            strict=True
        )
        destination = destination_root / f"{model_id}.profile"
        if not destination.is_file() or _sha256(destination) != _sha256(source):
            shutil.copy2(source, destination)
        if _sha256(destination) != _sha256(source):
            raise MatrixError(f"staged Orion profile hash mismatch: {model_id}")
        staged[model_id] = (relative_root / destination.name).as_posix()
    return staged


def _matrix_document(
    set_name: str,
    mechanism: str,
    case: Mapping[str, object],
    *,
    physical_sm: int,
) -> dict[str, object]:
    models = _models(case)
    specs = _arrival_specs(case)
    quotas = IGNITER_QUOTAS[set_name] if mechanism == "igniter" else MPS_QUOTAS[set_name]
    sm_floor, sm_cap = STATIC_BASELINE_SM_BOUNDS[set_name]
    if (
        len(quotas) != len(models)
        or min(quotas) <= 0
        or sum(quotas) > sm_cap
        or sum(quotas) < sm_floor
    ):
        raise MatrixError(f"invalid bounded quota vector: {mechanism}/{set_name}")
    return {
        "schema_version": 1,
        "name": f"ada4090_{mechanism}_{set_name}_low",
        "full_sm_count": physical_sm,
        "warmup_requests": 10,
        "measurement_seconds": float(case["measurement_seconds"]),
        "drain_seconds": 30.0,
        "repeats": [1, 2, 3],
        "seeds": [int(case["seed"])] * 3,
        "clients": [
            {
                "client_id": int(model["client_id"]),
                "arch": str(model["architecture"]),
                "model_id": str(model["model_id"]),
                "role": str(model["role"]),
                "batchsize": int(model["batch"]),
                "profile": str(model["profile"]),
            }
            for model in models
        ],
        "loads": [
            {
                "name": "low",
                "rps_by_client": [float(spec["rps"]) for spec in specs],
            }
        ],
        "mechanisms": [
            {
                "name": REPORT_LABELS[mechanism],
                "kind": "traditional-mps",
                "sm_counts": list(quotas),
                "allow_bounded_undercommit": True,
                "undercommit_floor_fraction": sm_floor / physical_sm,
            }
        ],
    }


def _orion_document(
    set_name: str,
    case: Mapping[str, object],
    staged_profiles: Mapping[str, str],
    *,
    physical_sm: int,
    orion_max_be_duration: int,
) -> dict[str, object]:
    models = _models(case)
    specs = _arrival_specs(case)
    offered = [int(spec["offered_count"]) for spec in specs]
    return {
        "schema_version": 1,
        "name": f"ada4090_orion_{set_name}_low",
        "algo": "orion",
        "uniform": True,
        "arrival_distribution": "uniform",
        "expected_sm_count": physical_sm,
        "orion_max_be_duration": orion_max_be_duration,
        "num_iters": 10 + max(offered),
        "arrival_manifest": str(case["arrival"]),
        "measurement_seconds": float(case["measurement_seconds"]),
        "drain_seconds": 30.0,
        "shared_artifacts": [str(model["artifact"]) for model in models],
        "clients": [
            {
                "client_id": int(model["client_id"]),
                "arch": str(model["architecture"]),
                "model_id": str(model["model_id"]),
                "role": str(model["role"]),
                "batchsize": int(model["batch"]),
                "profile": staged_profiles[str(model["model_id"])],
                "rps": float(spec["rps"]),
            }
            for model, spec in zip(models, specs, strict=True)
        ],
    }


def _run_dir(result_root: Path, cell: Cell) -> Path:
    return result_root / "runs" / cell.mechanism / cell.set_name / f"repeat_{cell.repeat:02d}"


def _report_manifest(
    cases: Mapping[str, Mapping[str, object]], result_root: Path
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "sets": {
            set_name: {
                "arrival_manifest": str(case["arrival"]),
                "models": [
                    {
                        "client_id": int(model["client_id"]),
                        "architecture": str(model["architecture"]),
                        "model_id": str(model["model_id"]),
                        "batch": int(model["batch"]),
                    }
                    for model in _models(case)
                ],
                "mechanisms": {
                    REPORT_LABELS[mechanism]: {
                        "reader": READERS[mechanism],
                        "runs": [
                            str(_run_dir(result_root, Cell(set_name, mechanism, repeat)))
                            for repeat in (1, 2, 3)
                        ],
                    }
                    for mechanism in MECHANISMS
                },
            }
            for set_name, case in cases.items()
        },
    }


def prepare(
    cases: Mapping[str, Mapping[str, object]],
    *,
    profile_root: Path,
    staged_root: Path,
    result_root: Path,
    physical_sm: int,
    orion_max_be_duration: int,
) -> None:
    staged_profiles = _stage_profiles(
        cases, profile_root=profile_root, staged_root=staged_root
    )
    config_root = result_root / "configs"
    for set_name, case in cases.items():
        for mechanism in ("igniter", "mps"):
            _write_json(
                config_root / f"{mechanism}_{set_name}.json",
                _matrix_document(
                    set_name, mechanism, case, physical_sm=physical_sm
                ),
            )
        _write_json(
            config_root / f"orion_{set_name}.json",
            _orion_document(
                set_name,
                case,
                staged_profiles,
                physical_sm=physical_sm,
                orion_max_be_duration=orion_max_be_duration,
            ),
        )
    _write_json(result_root / "report_manifest.json", _report_manifest(cases, result_root))
    _write_json(
        result_root / "prepared_manifest.json",
        {
            "schema_version": 1,
            "physical_sm": physical_sm,
            "profile_root": str(profile_root.resolve(strict=True)),
            "staged_root": str(staged_root.resolve(strict=True)),
            "mps_quotas": {key: list(value) for key, value in MPS_QUOTAS.items()},
            "igniter_quotas": {
                key: list(value) for key, value in IGNITER_QUOTAS.items()
            },
            "static_baseline_sm_bounds": {
                key: list(value) for key, value in STATIC_BASELINE_SM_BOUNDS.items()
            },
            "orion_max_be_duration": orion_max_be_duration,
            "cells": len(cases) * len(MECHANISMS) * 3,
            "repeats": 3,
        },
    )


def _model_argument(model: Mapping[str, object]) -> str:
    restricted = model.get("restricted_sms")
    if not isinstance(restricted, list) or not restricted:
        raise MatrixError(f"model has no restricted contexts: {model.get('model_id')}")
    return ",".join(
        (
            str(model["client_id"]),
            str(model["role"]),
            str(model["artifact"]),
            str(model["profile"]),
            "|".join(str(sm) for sm in restricted),
            "isolated" if model.get("nsp_isolation") is True else "shared",
        )
    )


def _native_command(
    cell: Cell,
    case: Mapping[str, object],
    *,
    binary: Path,
    result_dir: Path,
    context_handoff_us: float,
    costm_hp_policy: str = "resnet50_bs4",
) -> tuple[str, ...]:
    command = [
        str(binary),
        "--arrival",
        str(case["arrival"]),
        "--result-dir",
        str(result_dir),
        "--mode",
        "adaptive",
    ]
    for model in _models(case):
        command.extend(("--model", _model_argument(model)))
    command.extend(
        (
            "--squad-kernels",
            "100",
            "--be-only-kernels",
            "100" if cell.mechanism == "costm" else "50",
            "--hp-u-quantum-us",
            "2000",
            "--be-u-quantum-us",
            "500",
            "--max-hp-squads",
            "4",
            "--context-handoff-us",
            str(context_handoff_us),
            "--context-handoff-source",
            "timing-certificate",
        )
    )
    if cell.mechanism == "costm":
        model_ids = {str(model.get("model_id")) for model in _models(case)}
        if costm_hp_policy not in {"binding", "auto"} and (
            not costm_hp_policy or costm_hp_policy not in model_ids
        ):
            raise MatrixError(
                f"unsupported CoSTM HP policy: {costm_hp_policy}"
            )
        command.extend(
            (
                "--prefer-be-completion",
                "--hp-policy",
                costm_hp_policy,
                "--max-per-model-nsp-slowdown",
                "1.10",
            )
        )
    elif cell.mechanism == "bless":
        command.extend(
            (
                "--hp-policy",
                "none",
                "--host-ordered-handoff",
                "--bless-paper-objective",
            )
        )
    else:
        raise MatrixError(f"not a native mechanism: {cell.mechanism}")
    command.extend(("--device", "0"))
    return tuple(command)


def _environment(mps: IsolatedMPS | None = None) -> dict[str, str]:
    environment = dict(os.environ)
    for name in MPS_ENVIRONMENT:
        environment.pop(name, None)
    for name in tuple(environment):
        if name == "LD_PRELOAD" or name == "ORION_HOME" or name.startswith("ORION_"):
            environment.pop(name, None)
    environment["PYTHONPATH"] = os.pathsep.join(
        value
        for value in (str(COSTM_ROOT), environment.get("PYTHONPATH", ""))
        if value
    )
    if mps is not None:
        environment.update(mps.environment)
    return environment


def _probe_mps_quotas(
    *,
    python: Path,
    result_root: Path,
    physical_sm: int,
    requested_quotas: Sequence[int] | None = None,
) -> None:
    output = result_root / "mps_quota_probe.json"
    requested = sorted(
        set(requested_quotas)
        if requested_quotas is not None
        else {
            quota
            for matrix in (MPS_QUOTAS, IGNITER_QUOTAS)
            for quotas in matrix.values()
            for quota in quotas
        }
    )
    if not requested or requested[0] <= 0 or requested[-1] > physical_sm:
        raise MatrixError("MPS quota probe contains an invalid SM count")
    if output.is_file():
        existing = _json(output)
        rows = existing.get("rows")
        if (
            existing.get("physical_sm") == physical_sm
            and isinstance(rows, list)
            and [row.get("requested_sm") for row in rows if isinstance(row, Mapping)]
            == requested
            and all(
                isinstance(row, Mapping)
                and row.get("actual_sm") == row.get("requested_sm")
                for row in rows
            )
        ):
            return

    mps = IsolatedMPS(
        Path(f"/tmp/costm_mps_{os.getpid()}_quota_probe"),
        result_root / "mps_sessions" / "quota_probe",
    )
    rows: list[dict[str, int]] = []
    try:
        mps.start()
        for requested_sm in requested:
            percentage = math.ceil(requested_sm * 100 / physical_sm)
            environment = _environment(mps)
            environment.update(
                {
                    "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(percentage),
                    "CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING": "1",
                }
            )
            command = (
                str(python),
                "-c",
                "import torch; torch.cuda.set_device(0); "
                "print(torch.cuda.get_device_properties(0).multi_processor_count)",
            )
            completed = subprocess.run(
                command,
                cwd=COSTM_ROOT,
                env=environment,
                text=True,
                capture_output=True,
                timeout=120,
                check=False,
            )
            if completed.returncode != 0:
                raise MatrixError(
                    f"MPS quota probe failed for {requested_sm} SM: "
                    f"{completed.stderr[-1000:]}"
                )
            try:
                actual_sm = int(completed.stdout.strip().splitlines()[-1])
            except (IndexError, ValueError) as error:
                raise MatrixError(
                    f"MPS quota probe returned invalid output: {completed.stdout!r}"
                ) from error
            rows.append(
                {
                    "requested_sm": requested_sm,
                    "active_thread_percentage": percentage,
                    "actual_sm": actual_sm,
                }
            )
    finally:
        try:
            mps.stop()
        finally:
            mps.cleanup_owned_root()
    _write_json(
        output,
        {
            "schema_version": 1,
            "physical_sm": physical_sm,
            "rows": rows,
        },
    )
    mismatches = [
        row for row in rows if row["requested_sm"] != row["actual_sm"]
    ]
    if mismatches:
        raise MatrixError(f"MPS requested/actual SM mismatch: {mismatches}")


def _completed(cell: Cell, result_dir: Path) -> bool:
    try:
        if cell.mechanism in {"costm", "bless"}:
            return (
                _json(result_dir / "summary.json").get("run_failed") is False
                and (result_dir / "request_latency.csv").is_file()
            )
        if cell.mechanism in {"igniter", "mps"}:
            return (
                _json(result_dir / "summary.json").get("success") is True
                and (result_dir / "request_latency.csv").is_file()
            )
        exit_row = _json(result_dir / "exit.json")
        return (
            exit_row.get("wrapper_exit_code") == 0
            and all(
                (result_dir / f"requests_client_{client}.jsonl").is_file()
                for client in range(int(cell.set_name[1:]))
            )
        )
    except (OSError, MatrixError):
        return False


def _run_subprocess(
    command: Sequence[str],
    *,
    result_dir: Path,
    environment: Mapping[str, str],
    timeout: float,
    log_prefix: str = "runner",
) -> None:
    completed = subprocess.run(
        tuple(command),
        cwd=COSTM_ROOT,
        env=dict(environment),
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / f"{log_prefix}_command.sh").write_text(
        shlex.join(command) + "\n", encoding="utf-8"
    )
    (result_dir / f"{log_prefix}.stdout.txt").write_text(
        completed.stdout, encoding="utf-8"
    )
    (result_dir / f"{log_prefix}.stderr.txt").write_text(
        completed.stderr, encoding="utf-8"
    )
    (result_dir / f"{log_prefix}.exit_code.txt").write_text(
        f"{completed.returncode}\n", encoding="utf-8"
    )
    if completed.returncode != 0:
        raise MatrixError(
            f"command failed with {completed.returncode}: {shlex.join(command)}\n"
            f"{completed.stderr[-2000:]}"
        )


def _run_native(
    cell: Cell,
    case: Mapping[str, object],
    *,
    binary: Path,
    result_dir: Path,
    context_handoff_us: float,
) -> None:
    evidence = result_dir.parent / "mps_sessions" / result_dir.name
    mps = IsolatedMPS(
        Path(f"/tmp/costm_mps_{os.getpid()}_{cell.mechanism}_{cell.set_name}_r{cell.repeat}"),
        evidence,
    )
    try:
        mps.start()
        command = _native_command(
            cell,
            case,
            binary=binary,
            result_dir=result_dir,
            context_handoff_us=context_handoff_us,
        )
        _run_subprocess(
            command,
            result_dir=result_dir,
            environment=_environment(mps),
            timeout=900,
        )
    finally:
        try:
            mps.stop()
        finally:
            mps.cleanup_owned_root()


def _run_mps(
    cell: Cell,
    case: Mapping[str, object],
    *,
    python: Path,
    result_root: Path,
    result_dir: Path,
    physical_sm: int,
) -> None:
    matrix = result_root / "configs" / f"{cell.mechanism}_{cell.set_name}.json"
    command = (
        str(python),
        "-m",
        "costm.experiments.mps_baseline",
        "run",
        "--matrix",
        str(matrix),
        "--arrival-manifest",
        str(case["arrival"]),
        "--load",
        "low",
        "--repeat",
        str(cell.repeat),
        "--result-dir",
        str(result_dir),
        "--python",
        str(python),
        "--device",
        "0",
        "--full-sm",
        str(physical_sm),
        "--finish-timeout",
        "900",
    )
    _run_subprocess(
        command,
        result_dir=result_dir,
        environment=_environment(),
        timeout=1000,
    )


def _run_orion(
    cell: Cell,
    *,
    python: Path,
    orion_script: Path,
    result_root: Path,
    result_dir: Path,
    physical_sm: int,
) -> None:
    command = (
        str(orion_script),
        "--config",
        str(result_root / "configs" / f"orion_{cell.set_name}.json"),
        "--run-id",
        f"ada4090-{cell.set_name}-r{cell.repeat:02d}",
        "--result-dir",
        str(result_dir),
        "--timeout-seconds",
        "900",
        "--python",
        str(python),
        "--expected-sm",
        str(physical_sm),
        "--skip-build",
    )
    _run_subprocess(
        command,
        result_dir=result_dir,
        environment=_environment(),
        timeout=1000,
        log_prefix="wrapper",
    )


def _plan(
    selected: Sequence[str], selected_sets: Sequence[str] = SETS
) -> tuple[Cell, ...]:
    cells: list[Cell] = []
    for set_name in selected_sets:
        for repeat in (1, 2, 3):
            offset = repeat - 1
            rotated = MECHANISMS[offset:] + MECHANISMS[:offset]
            cells.extend(
                Cell(set_name, mechanism, repeat)
                for mechanism in rotated
                if mechanism in selected
            )
    return tuple(cells)


def run(
    cases: Mapping[str, Mapping[str, object]],
    *,
    selected: Sequence[str],
    binary: Path,
    python: Path,
    orion_script: Path,
    result_root: Path,
    physical_sm: int,
    context_handoff_us: float,
) -> None:
    if any(mechanism in {"igniter", "mps"} for mechanism in selected):
        requested_quotas = {
            quota
            for mechanism in selected
            if mechanism in {"igniter", "mps"}
            for set_name in cases
            for quota in (
                IGNITER_QUOTAS[set_name]
                if mechanism == "igniter"
                else MPS_QUOTAS[set_name]
            )
        }
        _probe_mps_quotas(
            python=python,
            result_root=result_root,
            physical_sm=physical_sm,
            requested_quotas=tuple(requested_quotas),
        )
    plan = _plan(selected, tuple(cases))
    for index, cell in enumerate(plan, start=1):
        result_dir = _run_dir(result_root, cell)
        label = f"{cell.set_name}/{cell.mechanism}/r{cell.repeat}"
        if _completed(cell, result_dir):
            print(f"[{index:02d}/{len(plan)}] resume {label}", flush=True)
            continue
        if result_dir.exists() and any(result_dir.iterdir()):
            raise MatrixError(f"partial result requires inspection: {result_dir}")
        result_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{index:02d}/{len(plan)}] run {label}", flush=True)
        if cell.mechanism in {"costm", "bless"}:
            _run_native(
                cell,
                cases[cell.set_name],
                binary=binary,
                result_dir=result_dir,
                context_handoff_us=context_handoff_us,
            )
        elif cell.mechanism in {"igniter", "mps"}:
            _run_mps(
                cell,
                cases[cell.set_name],
                python=python,
                result_root=result_root,
                result_dir=result_dir,
                physical_sm=physical_sm,
            )
        else:
            _run_orion(
                cell,
                python=python,
                orion_script=orion_script,
                result_root=result_root,
                result_dir=result_dir,
                physical_sm=physical_sm,
            )
        if not _completed(cell, result_dir):
            raise MatrixError(f"run did not produce complete evidence: {label}")


def report(
    *,
    python: Path,
    result_root: Path,
    plot_script: Path,
    plot_data: Path | None,
    output_prefix: Path,
) -> None:
    tables = result_root / "tables"
    report_json = tables / "five_way_report.json"
    report_markdown = tables / "five_way_report.md"
    commands = [
        (
            str(python),
            str(COSTM_ROOT / "tools/report_five_baseline_proxy.py"),
            "--manifest",
            str(result_root / "report_manifest.json"),
            "--output-json",
            str(report_json),
            "--output-markdown",
            str(report_markdown),
        )
    ]
    if plot_data is not None:
        commands.append(
            (
                str(python),
                str(plot_script),
                "--data",
                str(plot_data),
                "--output-prefix",
                str(output_prefix),
            )
        )
    for command in commands:
        completed = subprocess.run(
            command,
            cwd=COSTM_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        print(completed.stdout, end="")
        if completed.returncode != 0:
            raise MatrixError(
                f"report command failed: {shlex.join(command)}\n{completed.stderr[-3000:]}"
            )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    root = COSTM_ROOT
    experiment = root / "results/five_baseline"
    parser.add_argument("action", choices=("prepare", "probe", "run", "report", "all"))
    parser.add_argument("--case-root", type=Path, default=experiment / "inputs")
    parser.add_argument("--profile-root", type=Path, default=experiment / "orion_profiles")
    parser.add_argument(
        "--staged-root", type=Path, default=root / "build/orion_runtime/staged"
    )
    parser.add_argument("--result-root", type=Path, default=experiment / "five_baseline")
    parser.add_argument("--binary", type=Path, default=root / "build/costm-native")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--orion-script", type=Path, default=root / "scripts/run_orion_pair_smoke.sh"
    )
    parser.add_argument(
        "--plot-script",
        type=Path,
        default=root / "figures/exp1_five_baseline/plot_five_baseline.py",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=root / "results/figures/five_baseline_latency",
    )
    parser.add_argument(
        "--plot-data",
        type=Path,
        help="optional unified EXP1-EXP8 aggregate JSON used for plotting",
    )
    parser.add_argument("--physical-sm", type=int, default=128)
    parser.add_argument(
        "--orion-max-be-duration",
        type=int,
        default=DEFAULT_ORION_MAX_BE_DURATION,
    )
    parser.add_argument("--context-handoff-us", type=float, default=3.6325)
    parser.add_argument(
        "--mechanisms",
        default=",".join(MECHANISMS),
        help="comma-separated subset of costm,bless,igniter,orion,mps",
    )
    parser.add_argument(
        "--sets",
        default=",".join(SETS),
        help="comma-separated subset of n3,n5,n7",
    )
    parser.add_argument("--skip-plot", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        selected = tuple(value.strip() for value in args.mechanisms.split(",") if value.strip())
        if not selected or len(set(selected)) != len(selected) or any(
            value not in MECHANISMS for value in selected
        ):
            raise MatrixError("--mechanisms contains an invalid or duplicate name")
        selected_sets = tuple(
            value.strip() for value in args.sets.split(",") if value.strip()
        )
        if not selected_sets or len(set(selected_sets)) != len(selected_sets) or any(
            value not in SETS for value in selected_sets
        ):
            raise MatrixError("--sets contains an invalid or duplicate name")
        if (
            args.physical_sm <= 0
            or args.context_handoff_us <= 0
            or args.orion_max_be_duration <= 0
        ):
            raise MatrixError("physical SM and context handoff must be positive")
        cases = _load_cases(args.case_root, args.physical_sm, selected_sets)
        if args.action in {"prepare", "all"}:
            prepare(
                cases,
                profile_root=args.profile_root,
                staged_root=args.staged_root,
                result_root=args.result_root,
                physical_sm=args.physical_sm,
                orion_max_be_duration=args.orion_max_be_duration,
            )
        if args.action in {"run", "all"}:
            for path, label in (
                (args.binary, "native binary"),
                (args.python, "Python"),
                (args.orion_script, "Orion script"),
            ):
                if not path.is_file():
                    raise MatrixError(f"missing {label}: {path}")
            run(
                cases,
                selected=selected,
                binary=args.binary,
                python=args.python,
                orion_script=args.orion_script,
                result_root=args.result_root,
                physical_sm=args.physical_sm,
                context_handoff_us=args.context_handoff_us,
            )
        if args.action == "probe":
            if not args.python.is_file():
                raise MatrixError(f"missing Python: {args.python}")
            _probe_mps_quotas(
                python=args.python,
                result_root=args.result_root,
                physical_sm=args.physical_sm,
                requested_quotas=tuple(
                    {
                        quota
                        for mechanism in selected
                        if mechanism in {"igniter", "mps"}
                        for set_name in selected_sets
                        for quota in (
                            IGNITER_QUOTAS[set_name]
                            if mechanism == "igniter"
                            else MPS_QUOTAS[set_name]
                        )
                    }
                ),
            )
        if args.action in {"report", "all"}:
            report(
                python=args.python,
                result_root=args.result_root,
                plot_script=args.plot_script,
                plot_data=None if args.skip_plot else args.plot_data,
                output_prefix=args.output_prefix,
            )
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
