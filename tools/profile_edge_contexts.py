#!/usr/bin/env python3
"""Profile a broad SM grid, in parallel, for bounded edge context selection."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
from typing import Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.native.catalog import load_catalog  # noqa: E402
from costm.runtime.lane_manager import IsolatedMPS  # noqa: E402


DEFAULT_SM = (4, 8, 12, 16, 24, 32, 48, 54, 64, 72, 80, 96, 128)


class EdgeContextProfileError(RuntimeError):
    """Raised when a candidate-grid native profile is incomplete."""


@dataclass(frozen=True)
class ProfileJob:
    index: int
    model_id: str
    gpu: int
    artifact: Path
    root: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> Mapping[str, object]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise EdgeContextProfileError(f"invalid JSON {path}: {error}") from error
    if not isinstance(document, Mapping):
        raise EdgeContextProfileError(f"JSON root must be an object: {path}")
    return document


def _write_json(path: Path, document: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def validate_profile(
    path: Path,
    *,
    model_id: str,
    requested_sm: Sequence[int],
    physical_sm: int,
) -> Mapping[str, object]:
    document = _json(path)
    if (
        document.get("model_id") != model_id
        or document.get("correctness") is not True
        or document.get("physical_sm") != physical_sm
    ):
        raise EdgeContextProfileError(f"profile identity differs for {model_id}")
    contexts = document.get("contexts")
    if not isinstance(contexts, list) or len(contexts) != len(requested_sm) + 1:
        raise EdgeContextProfileError(f"profile context count differs for {model_id}")
    mappings = []
    actual = set()
    for index, raw in enumerate(contexts):
        if not isinstance(raw, Mapping) or raw.get("correctness") is not True:
            raise EdgeContextProfileError(f"invalid context {index} for {model_id}")
        try:
            requested = int(raw["requested_sm"])
            observed = int(raw["actual_sm"])
            samples = tuple(float(value) for value in raw["full_request_samples_us"])
        except (KeyError, TypeError, ValueError) as error:
            raise EdgeContextProfileError(
                f"invalid context values for {model_id}"
            ) from error
        expected = physical_sm if index == 0 else requested_sm[index - 1]
        if (
            requested != expected
            or observed <= 0
            or observed > physical_sm
            or observed in actual
            or not samples
            or any(not math.isfinite(value) or value <= 0.0 for value in samples)
        ):
            raise EdgeContextProfileError(
                f"requested/actual context mapping differs for {model_id}@{expected}"
            )
        actual.add(observed)
        mappings.append({"requested_sm": requested, "actual_sm": observed})
    if physical_sm not in actual:
        raise EdgeContextProfileError(f"profile lacks unrestricted context for {model_id}")
    return {**document, "requested_actual_mapping": mappings}


def _groups(values: Sequence[int], size: int) -> tuple[tuple[int, ...], ...]:
    if size <= 0:
        raise EdgeContextProfileError("profile group size must be positive")
    return tuple(tuple(values[index : index + size]) for index in range(0, len(values), size))


def merge_profile_groups(
    group_roots: Sequence[Path],
    *,
    model_id: str,
    requested_sm: Sequence[int],
    physical_sm: int,
    output_profile: Path,
    output_csv: Path,
) -> Mapping[str, object]:
    """Merge bounded native runs into one strict, loadable candidate profile."""

    if not group_roots:
        raise EdgeContextProfileError("profile groups are empty")
    documents = []
    observed_requested = []
    for root in group_roots:
        raw = _json(root / "profile.json")
        raw_contexts = raw.get("contexts")
        if not isinstance(raw_contexts, list) or len(raw_contexts) < 2:
            raise EdgeContextProfileError(f"profile group is empty for {model_id}")
        try:
            group = tuple(int(context["requested_sm"]) for context in raw_contexts[1:])
        except (KeyError, TypeError, ValueError) as error:
            raise EdgeContextProfileError(
                f"invalid profile group mapping for {model_id}"
            ) from error
        observed_requested.extend(group)
        documents.append(
            validate_profile(
                root / "profile.json",
                model_id=model_id,
                requested_sm=group,
                physical_sm=physical_sm,
            )
        )
    if tuple(observed_requested) != tuple(requested_sm):
        raise EdgeContextProfileError("profile group layout differs")
    identity_fields = (
        "schema_version",
        "model_id",
        "manifest_sha256",
        "plan_sha256",
        "device_ordinal",
        "physical_sm",
        "warmups",
        "repeats",
        "correctness",
    )
    reference = documents[0]
    if any(
        any(document.get(field) != reference.get(field) for field in identity_fields)
        for document in documents[1:]
    ):
        raise EdgeContextProfileError(f"profile group identity differs for {model_id}")

    contexts = [dict(reference["contexts"][0])]
    by_requested: dict[int, Mapping[str, object]] = {}
    for document in documents:
        for context in document["contexts"][1:]:
            requested = int(context["requested_sm"])
            if requested in by_requested:
                raise EdgeContextProfileError(
                    f"duplicate restricted profile point for {model_id}@{requested}"
                )
            by_requested[requested] = context
    if set(by_requested) != set(requested_sm):
        raise EdgeContextProfileError(f"profile group coverage differs for {model_id}")
    for slot_id, requested in enumerate(requested_sm, start=1):
        context = dict(by_requested[requested])
        context["slot_id"] = slot_id
        contexts.append(context)
    contexts[0]["slot_id"] = 0

    counter_fields = (
        "contexts",
        "streams",
        "events",
        "modules",
        "function_registrations",
        "vmm_arenas",
    )
    counters = {}
    for phase in ("deployment", "measurement"):
        counters[phase] = {
            field: sum(
                int(document["creation_counters"][phase][field])
                for document in documents
            )
            for field in counter_fields
        }
    merged = {
        "contexts": contexts,
        "correctness": True,
        "creation_counters": counters,
        "device_ordinal": reference["device_ordinal"],
        "manifest_sha256": reference["manifest_sha256"],
        "model_id": model_id,
        "physical_sm": physical_sm,
        "plan_sha256": reference["plan_sha256"],
        "repeats": reference["repeats"],
        "schema_version": reference["schema_version"],
        "warmups": reference["warmups"],
    }
    _write_json(output_profile, merged)

    fieldnames: tuple[str, ...] | None = None
    rows = []
    slot_by_requested = {physical_sm: 0, **{sm: index for index, sm in enumerate(requested_sm, 1)}}
    for group_index, root in enumerate(group_roots):
        with (root / "kernels.csv").open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            current_fields = tuple(reader.fieldnames or ())
            if not current_fields or (fieldnames is not None and current_fields != fieldnames):
                raise EdgeContextProfileError(f"profile CSV columns differ for {model_id}")
            fieldnames = current_fields
            for row in reader:
                requested = int(row["requested_sm"])
                if requested == physical_sm and group_index != 0:
                    continue
                if requested not in slot_by_requested:
                    raise EdgeContextProfileError(f"unexpected profile CSV row for {model_id}")
                row["slot_id"] = str(slot_by_requested[requested])
                rows.append(row)
    if fieldnames is None or not rows:
        raise EdgeContextProfileError(f"profile CSV evidence is empty for {model_id}")
    rows.sort(key=lambda row: (int(row["slot_id"]), int(row["kernel_ordinal"])))
    temporary = output_csv.with_suffix(output_csv.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output_csv)
    return validate_profile(
        output_profile,
        model_id=model_id,
        requested_sm=requested_sm,
        physical_sm=physical_sm,
    )


def _inventory(gpus: Sequence[int]) -> tuple[Mapping[str, object], ...]:
    completed = subprocess.run(
        ("nvidia-smi", "--query-gpu=index,name,uuid", "--format=csv,noheader"),
        text=True,
        capture_output=True,
        check=False,
        timeout=20,
    )
    if completed.returncode != 0:
        raise EdgeContextProfileError("nvidia-smi inventory failed")
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",", 2)]
        if len(fields) != 3:
            raise EdgeContextProfileError("invalid GPU inventory")
        rows.append({"index": int(fields[0]), "name": fields[1], "uuid": fields[2]})
    index = {int(row["index"]): row for row in rows}
    if any(gpu not in index for gpu in gpus):
        raise EdgeContextProfileError("requested GPU is absent")
    selected = tuple(index[gpu] for gpu in gpus)
    if len(selected) != 8 or any("4090" not in str(row["name"]) for row in selected):
        raise EdgeContextProfileError("candidate profiling requires eight RTX 4090 GPUs")
    return selected


def _complete(
    job: ProfileJob,
    *,
    restricted_sm: Sequence[int],
    physical_sm: int,
) -> bool:
    profile = job.root / "profile.json"
    kernels = job.root / "kernels.csv"
    if not profile.is_file() or not kernels.is_file():
        return False
    try:
        validate_profile(
            profile,
            model_id=job.model_id,
            requested_sm=restricted_sm,
            physical_sm=physical_sm,
        )
    except EdgeContextProfileError:
        return False
    return True


def _run_gpu(
    gpu: int,
    jobs: Sequence[ProfileJob],
    *,
    profiler: Path,
    restricted_sm: Sequence[int],
    physical_sm: int,
    warmups: int,
    repeats: int,
    timeout_seconds: float,
    restricted_per_run: int,
    mps_environment: Mapping[str, str],
    resume: bool,
) -> tuple[Mapping[str, object], ...]:
    records = []
    for job in jobs:
        if resume and _complete(
            job, restricted_sm=restricted_sm, physical_sm=physical_sm
        ):
            document = validate_profile(
                job.root / "profile.json",
                model_id=job.model_id,
                requested_sm=restricted_sm,
                physical_sm=physical_sm,
            )
            records.append(
                {
                    "model_id": job.model_id,
                    "gpu": gpu,
                    "profile": os.fspath(job.root / "profile.json"),
                    "profile_sha256": _sha256(job.root / "profile.json"),
                    "requested_actual_mapping": document["requested_actual_mapping"],
                }
            )
            continue
        if job.root.exists() and not resume:
            raise EdgeContextProfileError(
                f"incomplete/existing profile directory: {job.root}"
            )
        job.root.mkdir(parents=True, exist_ok=resume)
        profile_groups = _groups(restricted_sm, restricted_per_run)
        group_roots = tuple(
            job.root / "groups" / f"group_{index:02d}"
            for index in range(len(profile_groups))
        )
        commands = []
        environment = dict(os.environ)
        for variable in (
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
            "CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING",
        ):
            environment.pop(variable, None)
        environment.update(mps_environment)
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        for group_index, (group, group_root) in enumerate(zip(profile_groups, group_roots)):
            if resume and group_root.is_dir():
                try:
                    validate_profile(
                        group_root / "profile.json",
                        model_id=job.model_id,
                        requested_sm=group,
                        physical_sm=physical_sm,
                    )
                    if not (group_root / "kernels.csv").is_file():
                        raise EdgeContextProfileError("group CSV is absent")
                    commands.append(_json(group_root / "command.json"))
                    continue
                except (OSError, EdgeContextProfileError):
                    raise EdgeContextProfileError(
                        f"incomplete existing profile group: {group_root}"
                    )
            group_root.mkdir(parents=True)
            command = (
                os.fspath(profiler),
                "--artifact",
                os.fspath(job.artifact),
                "--restricted-sm",
                ",".join(str(value) for value in group),
                "--device",
                "0",
                "--warmups",
                str(warmups),
                "--repeats",
                str(repeats),
                "--json",
                os.fspath(group_root / "profile.json"),
                "--csv",
                os.fspath(group_root / "kernels.csv"),
            )
            command_document = {
                "cuda_visible_device": gpu,
                "group_index": group_index,
                "restricted_sm": list(group),
                "command": list(command),
            }
            _write_json(group_root / "command.json", command_document)
            commands.append(command_document)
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
                raise EdgeContextProfileError(
                    f"profile timed out: {job.model_id} group {group_index}"
                ) from error
            (group_root / "stdout.txt").write_text(completed.stdout, encoding="utf-8")
            (group_root / "stderr.txt").write_text(completed.stderr, encoding="utf-8")
            if completed.returncode != 0:
                raise EdgeContextProfileError(
                    f"native context profile failed on GPU {gpu}: "
                    f"{job.model_id} group {group_index}"
                )
            validate_profile(
                group_root / "profile.json",
                model_id=job.model_id,
                requested_sm=group,
                physical_sm=physical_sm,
            )
        document = merge_profile_groups(
            group_roots,
            model_id=job.model_id,
            requested_sm=restricted_sm,
            physical_sm=physical_sm,
            output_profile=job.root / "profile.json",
            output_csv=job.root / "kernels.csv",
        )
        _write_json(
            job.root / "command.json",
            {
                "cuda_visible_device": gpu,
                "maximum_contexts_per_native_run": restricted_per_run + 1,
                "commands": commands,
            },
        )
        records.append(
            {
                "model_id": job.model_id,
                "gpu": gpu,
                "profile": os.fspath(job.root / "profile.json"),
                "profile_sha256": _sha256(job.root / "profile.json"),
                "requested_actual_mapping": document["requested_actual_mapping"],
            }
        )
    return tuple(records)


def _integers(value: str, label: str, *, minimum: int = 1) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise EdgeContextProfileError(f"invalid {label}") from error
    if (
        minimum < 0
        or not result
        or tuple(sorted(set(result))) != result
        or result[0] < minimum
    ):
        raise EdgeContextProfileError(f"invalid {label}")
    return result


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=COSTM_ROOT / "models/catalog.json",
    )
    parser.add_argument(
        "--asset-root", type=Path, default=COSTM_ROOT / "data/local/ada4090"
    )
    parser.add_argument(
        "--profiler",
        type=Path,
        default=COSTM_ROOT / "build/ada4090/costm-kernel-profiler",
    )
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--sm", default=",".join(str(value) for value in DEFAULT_SM))
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument(
        "--maximum-contexts-per-run",
        type=int,
        default=5,
        help="including the mandatory unrestricted context",
    )
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        catalog_path = args.catalog.expanduser().resolve(strict=True)
        catalog = load_catalog(catalog_path)
        if len(catalog.models) != 16:
            raise EdgeContextProfileError("catalog must contain sixteen models")
        asset_root = args.asset_root.expanduser().resolve(strict=True)
        profiler = args.profiler.expanduser().resolve(strict=True)
        requested_sm = _integers(args.sm, "SM candidates")
        physical_sm = requested_sm[-1]
        if physical_sm != 128 or not 5 <= len(requested_sm) <= 16:
            raise EdgeContextProfileError("SM candidates must contain 5-16 values ending at 128")
        restricted_sm = requested_sm[:-1]
        gpus = _integers(args.gpus, "GPU list", minimum=0)
        if len(gpus) != 8:
            raise EdgeContextProfileError("exactly eight GPUs are required")
        inventory = _inventory(gpus)
        if (
            args.warmups <= 0
            or args.repeats < 2
            or args.timeout_seconds <= 0
            or not 3 <= args.maximum_contexts_per_run <= 6
        ):
            raise EdgeContextProfileError("invalid warmup/repeat/timeout settings")
        root = args.output_root.expanduser().resolve(strict=False)
        if root.exists() and not args.resume:
            raise EdgeContextProfileError(f"output root already exists: {root}")
        root.mkdir(parents=True, exist_ok=args.resume)
        jobs = tuple(
            ProfileJob(
                index=index,
                model_id=model.id,
                gpu=gpus[index % len(gpus)],
                artifact=(asset_root / "artifacts" / model.id).resolve(strict=True),
                root=root / model.id,
            )
            for index, model in enumerate(catalog.models)
        )
        by_gpu = {gpu: tuple(job for job in jobs if job.gpu == gpu) for gpu in gpus}
        mps = IsolatedMPS(
            Path("/tmp") / f"costm_mps_{os.getpid()}_edge_grid_{secrets.token_hex(5)}",
            root / "mps_evidence",
        )
        primary: BaseException | None = None
        records: tuple[Mapping[str, object], ...] = ()
        try:
            mps.start()
            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = [
                    executor.submit(
                        _run_gpu,
                        gpu,
                        by_gpu[gpu],
                        profiler=profiler,
                        restricted_sm=restricted_sm,
                        physical_sm=physical_sm,
                        warmups=args.warmups,
                        repeats=args.repeats,
                        timeout_seconds=args.timeout_seconds,
                        restricted_per_run=args.maximum_contexts_per_run - 1,
                        mps_environment=mps.environment,
                        resume=args.resume,
                    )
                    for gpu in gpus
                ]
                records = tuple(row for future in futures for row in future.result())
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
        if len(records) != 16:
            raise EdgeContextProfileError("profile result count differs")
        actual_grids = {
            tuple(int(row["actual_sm"]) for row in record["requested_actual_mapping"])
            for record in records
        }
        if len(actual_grids) != 1:
            raise EdgeContextProfileError("actual SM mapping differs across model profiles")
        manifest = root / "manifest.json"
        _write_json(
            manifest,
            {
                "schema_version": 1,
                "kind": "costm_edge_context_candidate_profiles",
                "catalog": os.fspath(catalog_path),
                "catalog_sha256": _sha256(catalog_path),
                "profiler": os.fspath(profiler),
                "profiler_sha256": _sha256(profiler),
                "gpu_inventory": inventory,
                "requested_sm": list(requested_sm),
                "actual_sm": list(next(iter(actual_grids))),
                "warmups": args.warmups,
                "repeats": args.repeats,
                "maximum_contexts_per_native_run": args.maximum_contexts_per_run,
                "models": sorted(records, key=lambda row: str(row["model_id"])),
            },
        )
        print(os.fspath(manifest))
        return 0
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
