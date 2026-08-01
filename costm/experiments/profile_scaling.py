"""Deterministic duration calibration for Orion kernel profiles."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
from numbers import Real
import statistics
import tempfile
from typing import Mapping, Sequence


PROFILE_COLUMNS = ("Name", "Profile", "Memory_footprint", "SM_usage", "Duration")
GENERATOR_VERSION = "costm-profile-scaling-v1"
CATALOG_SCHEMA_VERSION = 1
MIN_CALIBRATION_REPEATS = 3


class ProfileScalingError(ValueError):
    """Raised when calibration input or a generated profile is invalid."""


@dataclass(frozen=True)
class ScaledProfile:
    source_path: Path
    output_path: Path
    source_sha256: str
    output_sha256: str
    duration_scale: float
    row_count: int


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest for a regular file."""

    path = Path(path)
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise ProfileScalingError(f"cannot hash {path}: {error}") from error
    return digest.hexdigest()


def _positive_finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ProfileScalingError(f"{field} must be a positive finite number")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0:
        raise ProfileScalingError(f"{field} must be a positive finite number")
    return normalized


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except OSError as error:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise ProfileScalingError(f"cannot atomically write {path}: {error}") from error


def scale_profile(
    source_path: Path,
    output_path: Path,
    duration_scale: float,
    *,
    expected_source_sha256: str | None = None,
) -> ScaledProfile:
    """Copy an Orion profile while scaling only its Duration column."""

    source_path = Path(source_path).resolve()
    output_path = Path(output_path).resolve()
    if source_path == output_path:
        raise ProfileScalingError("source and output profile paths must differ")
    scale = _positive_finite(duration_scale, "duration scale")
    source_sha256 = sha256_file(source_path)
    if expected_source_sha256 is not None and source_sha256 != expected_source_sha256:
        raise ProfileScalingError("source SHA-256 does not match calibration input")

    try:
        source_text = source_path.read_text(encoding="utf-8")
        reader = csv.reader(io.StringIO(source_text, newline=""))
        header = next(reader, None)
        if header != list(PROFILE_COLUMNS):
            raise ProfileScalingError(f"invalid Orion profile header: {source_path}")
        rows: list[list[str]] = []
        for line_number, row in enumerate(reader, start=2):
            if len(row) != len(PROFILE_COLUMNS):
                raise ProfileScalingError(
                    f"invalid Orion profile row {line_number}: expected five columns"
                )
            try:
                duration = float(row[-1])
            except ValueError as error:
                raise ProfileScalingError(
                    f"invalid Duration in row {line_number}: {row[-1]!r}"
                ) from error
            if not math.isfinite(duration) or duration <= 0:
                raise ProfileScalingError(
                    f"invalid Duration in row {line_number}: {row[-1]!r}"
                )
            rows.append([*row[:-1], str(max(1, round(duration * scale)))])
    except OSError as error:
        raise ProfileScalingError(f"cannot read Orion profile {source_path}: {error}") from error
    if not rows:
        raise ProfileScalingError(f"Orion profile has no kernel rows: {source_path}")
    if sha256_file(source_path) != source_sha256:
        raise ProfileScalingError("source profile changed while it was being scaled")

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(PROFILE_COLUMNS)
    writer.writerows(rows)
    _atomic_write(output_path, buffer.getvalue())
    return ScaledProfile(
        source_path=source_path,
        output_path=output_path,
        source_sha256=source_sha256,
        output_sha256=sha256_file(output_path),
        duration_scale=scale,
        row_count=len(rows),
    )


def _selected_runs(
    model: str,
    target_sm: int,
    calibration_runs: Sequence[Mapping[str, object]],
    reference_sm: int,
) -> tuple[list[dict[str, object]], list[float], list[float]]:
    if not isinstance(model, str) or not model:
        raise ProfileScalingError("model must be a nonempty string")
    if isinstance(target_sm, bool) or not isinstance(target_sm, int) or target_sm <= 0:
        raise ProfileScalingError("target_sm must be a positive integer")
    if isinstance(reference_sm, bool) or not isinstance(reference_sm, int) or reference_sm <= 0:
        raise ProfileScalingError("reference_sm must be a positive integer")
    if isinstance(calibration_runs, (str, bytes)):
        raise ProfileScalingError("calibration_runs must be a sequence")

    selected: list[dict[str, object]] = []
    target_times: list[float] = []
    reference_times: list[float] = []
    run_ids: set[str] = set()
    for raw in calibration_runs:
        if not isinstance(raw, Mapping) or raw.get("model") != model:
            continue
        requested_sm = raw.get("requested_sm")
        if requested_sm not in (target_sm, reference_sm):
            continue
        if isinstance(requested_sm, bool) or not isinstance(requested_sm, int):
            raise ProfileScalingError("requested_sm must be an integer")
        if raw.get("actual_sm") != requested_sm:
            raise ProfileScalingError(
                f"actual_sm does not match requested_sm for {model} at {requested_sm} SM"
            )
        run_id = raw.get("run_id")
        if not isinstance(run_id, str) or not run_id or run_id in run_ids:
            raise ProfileScalingError("calibration run_id must be nonempty and unique")
        run_ids.add(run_id)
        service_time = _positive_finite(raw.get("service_time_ms"), "service_time_ms")
        normalized = dict(raw)
        normalized["service_time_ms"] = service_time
        selected.append(normalized)
        if requested_sm == target_sm:
            target_times.append(service_time)
        if requested_sm == reference_sm:
            reference_times.append(service_time)

    if len(target_times) < MIN_CALIBRATION_REPEATS:
        raise ProfileScalingError(
            f"missing calibration repeats for {model} at {target_sm} SM"
        )
    if len(reference_times) < MIN_CALIBRATION_REPEATS:
        raise ProfileScalingError(
            f"missing calibration repeats for {model} at {reference_sm} SM"
        )
    selected.sort(key=lambda row: (int(row["requested_sm"]), str(row["run_id"])))
    return selected, target_times, reference_times


def duration_scale_from_runs(
    model: str,
    target_sm: int,
    calibration_runs: Sequence[Mapping[str, object]],
    *,
    reference_sm: int = 80,
) -> float:
    """Return median target service time divided by median reference time."""

    _, target_times, reference_times = _selected_runs(
        model, target_sm, calibration_runs, reference_sm
    )
    return statistics.median(target_times) / statistics.median(reference_times)


def build_profile_provenance(
    artifact: ScaledProfile,
    *,
    model: str,
    target_sm: int,
    calibration_runs: Sequence[Mapping[str, object]],
    reference_sm: int = 80,
) -> dict[str, object]:
    """Validate a scaled artifact and describe how it was generated."""

    selected, target_times, reference_times = _selected_runs(
        model, target_sm, calibration_runs, reference_sm
    )
    measured_scale = statistics.median(target_times) / statistics.median(reference_times)
    if not math.isclose(artifact.duration_scale, measured_scale, rel_tol=1e-12):
        raise ProfileScalingError("artifact duration scale does not match calibration runs")
    if sha256_file(artifact.source_path) != artifact.source_sha256:
        raise ProfileScalingError("source SHA-256 changed after profile generation")
    if sha256_file(artifact.output_path) != artifact.output_sha256:
        raise ProfileScalingError("output SHA-256 changed after profile generation")
    return {
        "model": model,
        "target_sm": target_sm,
        "reference_sm": reference_sm,
        "duration_scale": measured_scale,
        "generator_version": GENERATOR_VERSION,
        "source_path": os.fspath(artifact.source_path),
        "source_sha256": artifact.source_sha256,
        "output_path": os.fspath(artifact.output_path),
        "output_sha256": artifact.output_sha256,
        "profile_rows": artifact.row_count,
        "calibration_runs": selected,
    }


def write_profile_catalog(
    path: Path, profiles: Sequence[Mapping[str, object]]
) -> dict[str, object]:
    """Validate profile provenance records and atomically write their catalog."""

    if isinstance(profiles, (str, bytes)) or not profiles:
        raise ProfileScalingError("profile catalog requires at least one profile")
    normalized: list[dict[str, object]] = []
    keys: set[tuple[str, int]] = set()
    for raw in profiles:
        if not isinstance(raw, Mapping):
            raise ProfileScalingError("profile provenance must be an object")
        record = dict(raw)
        model = record.get("model")
        target_sm = record.get("target_sm")
        if not isinstance(model, str) or not model:
            raise ProfileScalingError("profile model must be a nonempty string")
        if isinstance(target_sm, bool) or not isinstance(target_sm, int) or target_sm <= 0:
            raise ProfileScalingError("profile target_sm must be a positive integer")
        key = (model, target_sm)
        if key in keys:
            raise ProfileScalingError(f"duplicate profile catalog entry: {key}")
        keys.add(key)
        if record.get("generator_version") != GENERATOR_VERSION:
            raise ProfileScalingError("profile generator version is stale")
        source_path = Path(str(record.get("source_path", "")))
        output_path = Path(str(record.get("output_path", "")))
        if sha256_file(source_path) != record.get("source_sha256"):
            raise ProfileScalingError("source SHA-256 does not match profile provenance")
        if sha256_file(output_path) != record.get("output_sha256"):
            raise ProfileScalingError("output SHA-256 does not match profile provenance")
        normalized.append(record)
    normalized.sort(key=lambda row: (str(row["model"]), int(row["target_sm"])))
    catalog: dict[str, object] = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "profiles": normalized,
    }
    _atomic_write(
        Path(path), json.dumps(catalog, indent=2, sort_keys=True) + "\n"
    )
    return catalog
