#!/usr/bin/env python3
"""Collect directional full-request interference evidence on eight GPUs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import secrets
from statistics import fmean
import subprocess
import sys
from typing import Iterable, Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.edge import load_capacity_catalog, load_edge_contract  # noqa: E402
from costm.edge.profiles import CapacityCatalog, EdgeProfileError  # noqa: E402
from costm.experiments.metrics import percentile  # noqa: E402
from costm.runtime.lane_manager import IsolatedMPS  # noqa: E402


RAW_FIELDS = (
    "allocation_index",
    "iteration",
    "model_index",
    "model_id",
    "victim_sm",
    "corunner_model",
    "corunner_sm",
    "service_us",
    "host_launch_skew_us",
)
MEASURED_FIELDS = (
    "victim_model",
    "corunner_model",
    "victim_sm",
    "corunner_sm",
    "samples",
    "mean_slowdown",
    "p95_slowdown",
)


class EdgeInterferenceCollectionError(RuntimeError):
    """Raised when native pair evidence is incomplete or invalid."""


@dataclass(frozen=True)
class PairJob:
    index: int
    first_model: str
    second_model: str
    gpu: int
    root: Path
    sm_pairs: tuple[tuple[int, int], ...]


def representative_sm_pairs(
    first_choices: Sequence[int],
    second_choices: Sequence[int],
    *,
    physical_sm: int,
    maximum_pairs: int = 8,
) -> tuple[tuple[int, int], ...]:
    """Select a small, spread-out measured subset of the legal pair grid."""

    legal = tuple(
        sorted(
            (first, second)
            for first in first_choices
            for second in second_choices
            if first + second <= physical_sm
        )
    )
    if not legal:
        return ()
    if maximum_pairs < 4:
        raise EdgeInterferenceCollectionError("at least four representative pairs are required")
    if len(legal) <= maximum_pairs:
        return legal
    selected = {
        min(legal, key=lambda pair: (sum(pair), pair)),
        max(legal, key=lambda pair: (sum(pair), -abs(pair[0] - pair[1]), pair)),
        max(legal, key=lambda pair: (pair[0], -pair[1])),
        max(legal, key=lambda pair: (pair[1], -pair[0])),
        min(
            legal,
            key=lambda pair: (
                abs(pair[0] - physical_sm / 2.0)
                + abs(pair[1] - physical_sm / 2.0),
                -sum(pair),
            ),
        ),
    }
    first_scale = max(first_choices)
    second_scale = max(second_choices)
    while len(selected) < min(maximum_pairs, len(legal)):
        candidate = max(
            (pair for pair in legal if pair not in selected),
            key=lambda pair: min(
                ((pair[0] - other[0]) / first_scale) ** 2
                + ((pair[1] - other[1]) / second_scale) ** 2
                for other in selected
            ),
        )
        selected.add(candidate)
    return tuple(sorted(selected))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, document: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_raw(path: Path) -> tuple[Mapping[str, str], ...]:
    try:
        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if tuple(reader.fieldnames or ()) != RAW_FIELDS:
                raise EdgeInterferenceCollectionError(
                    f"pair profile columns differ: {path}"
                )
            rows = tuple(reader)
    except OSError as error:
        raise EdgeInterferenceCollectionError(
            f"cannot read pair profile {path}: {error}"
        ) from error
    if not rows:
        raise EdgeInterferenceCollectionError(f"pair profile is empty: {path}")
    return rows


def measured_rows(
    raw_paths: Iterable[Path],
    capacity: CapacityCatalog,
    *,
    cap: float,
    expected_repeats: int,
) -> tuple[Mapping[str, object], ...]:
    """Validate raw pair samples and derive scheduler-facing slowdown rows."""

    if not math.isfinite(cap) or cap < 1.0 or expected_repeats < 2:
        raise EdgeInterferenceCollectionError("invalid aggregation settings")
    groups: dict[tuple[str, str, int, int], list[tuple[int, float]]] = {}
    for path in raw_paths:
        for row in _read_raw(path):
            try:
                victim = row["model_id"]
                corunner = row["corunner_model"]
                victim_sm = int(row["victim_sm"])
                corunner_sm = int(row["corunner_sm"])
                iteration = int(row["iteration"])
                service_us = float(row["service_us"])
                skew_us = float(row["host_launch_skew_us"])
            except (KeyError, TypeError, ValueError) as error:
                raise EdgeInterferenceCollectionError(
                    f"invalid pair profile row in {path}"
                ) from error
            if (
                victim == corunner
                or victim_sm + corunner_sm > capacity.physical_sm
                or iteration < 0
                or not math.isfinite(service_us)
                or service_us <= 0.0
                or not math.isfinite(skew_us)
                or skew_us < 0.0
            ):
                raise EdgeInterferenceCollectionError(
                    f"invalid pair sample values in {path}"
                )
            try:
                baseline_us = capacity.model(victim).context(victim_sm).p50_ms * 1000.0
                capacity.model(corunner).context(corunner_sm)
            except EdgeProfileError as error:
                raise EdgeInterferenceCollectionError(str(error)) from error
            groups.setdefault((victim, corunner, victim_sm, corunner_sm), []).append(
                (iteration, service_us / baseline_us)
            )

    output: list[Mapping[str, object]] = []
    for key, samples in sorted(groups.items()):
        iterations = [iteration for iteration, _ in samples]
        if len(samples) != expected_repeats or sorted(iterations) != list(
            range(expected_repeats)
        ):
            raise EdgeInterferenceCollectionError(
                f"pair profile sample identity is incomplete for {key}"
            )
        ratios = [ratio for _, ratio in sorted(samples)]
        mean = min(cap, max(1.0, fmean(ratios)))
        p95 = min(cap, max(mean, max(1.0, percentile(ratios, 0.95))))
        output.append(
            {
                "victim_model": key[0],
                "corunner_model": key[1],
                "victim_sm": key[2],
                "corunner_sm": key[3],
                "samples": len(samples),
                "mean_slowdown": mean,
                "p95_slowdown": p95,
            }
        )
    if not output:
        raise EdgeInterferenceCollectionError("no measured interference rows")
    return tuple(output)


def launch_skew_summary(raw_paths: Iterable[Path]) -> Mapping[str, float]:
    """Validate that paired host submissions actually overlap in time."""

    values = []
    for path in raw_paths:
        for row in _read_raw(path):
            try:
                value = float(row["host_launch_skew_us"])
            except (KeyError, TypeError, ValueError) as error:
                raise EdgeInterferenceCollectionError(
                    f"invalid launch skew in {path}"
                ) from error
            if not math.isfinite(value) or value < 0.0:
                raise EdgeInterferenceCollectionError(
                    f"invalid launch skew in {path}"
                )
            values.append(value)
    if not values:
        raise EdgeInterferenceCollectionError("launch skew evidence is empty")
    summary = {
        "mean_us": fmean(values),
        "p50_us": percentile(values, 0.50),
        "p95_us": percentile(values, 0.95),
        "max_us": max(values),
    }
    if summary["p95_us"] > 1000.0:
        raise EdgeInterferenceCollectionError(
            "pair launch overlap gate failed: "
            f"P95 skew {summary['p95_us']:.3f} us exceeds 1000 us"
        )
    return summary


def _write_measured(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=MEASURED_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _gpu_inventory(gpus: Sequence[int]) -> tuple[Mapping[str, object], ...]:
    completed = subprocess.run(
        ("nvidia-smi", "--query-gpu=index,name,uuid", "--format=csv,noheader"),
        text=True,
        capture_output=True,
        check=False,
        timeout=20,
    )
    if completed.returncode != 0:
        raise EdgeInterferenceCollectionError("nvidia-smi inventory query failed")
    inventory = []
    for raw in completed.stdout.splitlines():
        fields = [field.strip() for field in raw.split(",", 2)]
        if len(fields) != 3:
            raise EdgeInterferenceCollectionError("invalid nvidia-smi inventory")
        inventory.append(
            {"index": int(fields[0]), "name": fields[1], "uuid": fields[2]}
        )
    by_index = {int(row["index"]): row for row in inventory}
    if any(gpu not in by_index for gpu in gpus):
        raise EdgeInterferenceCollectionError("requested GPU is absent")
    selected = tuple(by_index[gpu] for gpu in gpus)
    if len(selected) != 8 or any("4090" not in str(row["name"]) for row in selected):
        raise EdgeInterferenceCollectionError(
            "native edge collection requires exactly eight RTX 4090 GPUs"
        )
    return selected


def _job_command(
    job: PairJob,
    *,
    binary: Path,
    artifacts: Mapping[str, Path],
    warmups: int,
    repeats: int,
) -> tuple[str, ...]:
    command = [
        os.fspath(binary),
        "--model",
        os.fspath(artifacts[job.first_model]),
        "--model",
        os.fspath(artifacts[job.second_model]),
    ]
    for first_sm, second_sm in job.sm_pairs:
        command.extend(("--sm-pair", f"{first_sm},{second_sm}"))
    command.extend(
        (
            "--device",
            "0",
            "--warmups",
            str(warmups),
            "--repeats",
            str(repeats),
            "--json",
            os.fspath(job.root / "summary.json"),
            "--csv",
            os.fspath(job.root / "samples.csv"),
        )
    )
    return tuple(command)


def _complete_job(job: PairJob, repeats: int, allocation_count: int) -> bool:
    summary_path = job.root / "summary.json"
    sample_path = job.root / "samples.csv"
    if not summary_path.is_file() or not sample_path.is_file():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows = _read_raw(sample_path)
    except (OSError, UnicodeError, json.JSONDecodeError, RuntimeError):
        return False
    return (
        isinstance(summary, Mapping)
        and summary.get("correctness") is True
        and summary.get("repeats") == repeats
        and len(rows) == repeats * allocation_count * 2
    )


def _run_gpu_jobs(
    gpu: int,
    jobs: Sequence[PairJob],
    *,
    binary: Path,
    artifacts: Mapping[str, Path],
    warmups: int,
    repeats: int,
    timeout_seconds: float,
    mps_environment: Mapping[str, str],
    resume: bool,
) -> tuple[Path, ...]:
    outputs: list[Path] = []
    for job in jobs:
        if resume and _complete_job(job, repeats, len(job.sm_pairs)):
            outputs.append(job.root / "samples.csv")
            continue
        if job.root.exists():
            raise EdgeInterferenceCollectionError(
                f"incomplete/existing pair job directory: {job.root}"
            )
        job.root.mkdir(parents=True)
        command = _job_command(
            job,
            binary=binary,
            artifacts=artifacts,
            warmups=warmups,
            repeats=repeats,
        )
        _write_json(
            job.root / "command.json",
            {
                "cuda_visible_device": gpu,
                "first_model": job.first_model,
                "second_model": job.second_model,
                "command": list(command),
            },
        )
        environment = dict(os.environ)
        for variable in (
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
            "CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING",
        ):
            environment.pop(variable, None)
        environment.update(mps_environment)
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        try:
            completed = subprocess.run(
                command,
                text=True,
                capture_output=True,
                check=False,
                timeout=timeout_seconds,
                env=environment,
                cwd=COSTM_ROOT,
            )
        except subprocess.TimeoutExpired as error:
            raise EdgeInterferenceCollectionError(
                f"pair profile timed out: {job.first_model}/{job.second_model}"
            ) from error
        (job.root / "stdout.txt").write_text(completed.stdout, encoding="utf-8")
        (job.root / "stderr.txt").write_text(completed.stderr, encoding="utf-8")
        if completed.returncode != 0 or not _complete_job(
            job, repeats, len(job.sm_pairs)
        ):
            raise EdgeInterferenceCollectionError(
                f"pair profile failed on GPU {gpu}: "
                f"{job.first_model}/{job.second_model}"
            )
        outputs.append(job.root / "samples.csv")
    return tuple(outputs)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--capacity", type=Path)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--result-dir", required=True, type=Path)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--max-sm-pairs", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def _integer_list(value: str, label: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise EdgeInterferenceCollectionError(f"invalid {label}") from error
    if not values or any(item < 0 for item in values) or len(set(values)) != len(values):
        raise EdgeInterferenceCollectionError(f"invalid {label}")
    return values


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        contract = load_edge_contract(args.contract)
        capacity = load_capacity_catalog(
            contract.catalogs.capacity if args.capacity is None else args.capacity,
            contract,
        )
        binary = args.binary.expanduser().resolve(strict=True)
        gpus = _integer_list(args.gpus, "GPU list")
        if len(gpus) != 8:
            raise EdgeInterferenceCollectionError("exactly eight GPU ordinals are required")
        inventory = _gpu_inventory(gpus)
        if (
            args.warmups <= 0
            or args.repeats < 2
            or args.timeout_seconds <= 0
            or not 4 <= args.max_sm_pairs <= 12
        ):
            raise EdgeInterferenceCollectionError("invalid warmup/repeat/timeout settings")
        root = args.result_dir.expanduser().resolve(strict=False)
        if root.exists() and not args.resume:
            raise EdgeInterferenceCollectionError(f"result directory already exists: {root}")
        root.mkdir(parents=True, exist_ok=args.resume)
        core = tuple(model for model in contract.models if model.core)
        if len(core) != 7:
            raise EdgeInterferenceCollectionError("contract must contain seven core models")
        artifacts = {model.model_id: model.artifact for model in core}
        pair_specs = tuple(itertools.combinations((model.model_id for model in core), 2))
        allocations = tuple(
            (
                index,
                first,
                second,
                representative_sm_pairs(
                    contract.model(first).sm_choices,
                    contract.model(second).sm_choices,
                    physical_sm=contract.nodes[0].physical_sm,
                    maximum_pairs=args.max_sm_pairs,
                ),
            )
            for index, (first, second) in enumerate(pair_specs)
        )
        jobs = tuple(
            PairJob(
                index=index,
                first_model=first,
                second_model=second,
                gpu=gpus[job_index % len(gpus)],
                root=root / "pairs" / f"pair_{index:02d}_{first}__{second}",
                sm_pairs=sm_pairs,
            )
            for job_index, (index, first, second, sm_pairs) in enumerate(
                row for row in allocations if row[3]
            )
        )
        by_gpu = {gpu: tuple(job for job in jobs if job.gpu == gpu) for gpu in gpus}
        mps = IsolatedMPS(
            Path("/tmp") / f"costm_mps_{os.getpid()}_edge_{secrets.token_hex(5)}",
            root / "mps_evidence",
        )
        primary: BaseException | None = None
        raw_paths: tuple[Path, ...] = ()
        try:
            mps.start()
            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = [
                    executor.submit(
                        _run_gpu_jobs,
                        gpu,
                        by_gpu[gpu],
                        binary=binary,
                        artifacts=artifacts,
                        warmups=args.warmups,
                        repeats=args.repeats,
                        timeout_seconds=args.timeout_seconds,
                        mps_environment=mps.environment,
                        resume=args.resume,
                    )
                    for gpu in gpus
                ]
                raw_paths = tuple(path for future in futures for path in future.result())
        except BaseException as error:
            primary = error
        cleanup_error: BaseException | None = None
        try:
            mps.stop()
        except BaseException as error:
            cleanup_error = error
        finally:
            mps.cleanup_owned_root()
        if primary is not None:
            raise primary
        if cleanup_error is not None:
            raise cleanup_error
        if len(raw_paths) != len(jobs):
            raise EdgeInterferenceCollectionError("pair profile result count differs")
        rows = measured_rows(
            raw_paths,
            capacity,
            cap=contract.runtime.interference_cap,
            expected_repeats=args.repeats,
        )
        expected_cells = sum(len(job.sm_pairs) * 2 for job in jobs)
        if len(rows) != expected_cells:
            raise EdgeInterferenceCollectionError(
                f"measured grid is incomplete: {len(rows)} != {expected_cells}"
            )
        skew = launch_skew_summary(raw_paths)
        measured = root / "measured_interference.csv"
        _write_measured(measured, rows)
        manifest = root / "manifest.json"
        _write_json(
            manifest,
            {
                "schema_version": 1,
                "kind": "costm_edge_interference_collection",
                "contract": os.fspath(contract.path),
                "contract_sha256": _sha256(contract.path),
                "capacity": os.fspath(capacity.path),
                "capacity_sha256": _sha256(capacity.path),
                "binary": os.fspath(binary),
                "binary_sha256": _sha256(binary),
                "gpu_inventory": inventory,
                "models": [model.model_id for model in core],
                "model_pairs": len(pair_specs),
                "measured_model_pairs": len(jobs),
                "skipped_nonconcurrent_pairs": [
                    [first, second]
                    for _, first, second, sm_pairs in allocations
                    if not sm_pairs
                ],
                "sm_pair_limit": args.max_sm_pairs,
                "pair_allocations": {
                    f"{job.first_model}__{job.second_model}": [
                        list(pair) for pair in job.sm_pairs
                    ]
                    for job in jobs
                },
                "warmups": args.warmups,
                "repeats": args.repeats,
                "measured_cells": len(rows),
                "host_launch_skew_us": skew,
                "measured_csv": os.fspath(measured),
                "measured_sha256": _sha256(measured),
            },
        )
        print(os.fspath(measured))
        return 0
    except (EdgeInterferenceCollectionError, EdgeProfileError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
