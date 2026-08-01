"""Build and validate deterministic open-loop arrival manifests."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from numbers import Real
from typing import Mapping, Sequence


SCHEMA_VERSION = 1
DEFAULT_DRAIN_SECONDS = 30.0
CSV_COLUMNS = ("request_id", "client_id", "sequence", "offset_seconds")
REPLAYABLE_DISTRIBUTIONS = frozenset(("uniform", "exponential", "poisson"))
EXPLICIT_DISTRIBUTIONS = frozenset(("piecewise_poisson", "rotating_hotspot"))
SUPPORTED_DISTRIBUTIONS = REPLAYABLE_DISTRIBUTIONS | EXPLICIT_DISTRIBUTIONS


class ArrivalManifestError(ValueError):
    """Raised when an arrival specification or manifest is invalid."""


@dataclass(frozen=True)
class ArrivalSpec:
    client_id: int
    rps: float
    duration_seconds: float
    seed: int
    distribution: str = "uniform"


@dataclass(frozen=True)
class Arrival:
    request_id: str
    client_id: int
    sequence: int
    offset_seconds: float


def _validate_positive_finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ArrivalManifestError(f"{field} must be a real number")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0:
        raise ArrivalManifestError(f"{field} must be finite and positive")
    return normalized


def _validate_spec(spec: ArrivalSpec) -> tuple[float, float]:
    if isinstance(spec.client_id, bool) or not isinstance(spec.client_id, int):
        raise ArrivalManifestError("client_id must be an integer")
    if spec.client_id < 0:
        raise ArrivalManifestError("client_id must be non-negative")
    if isinstance(spec.seed, bool) or not isinstance(spec.seed, int):
        raise ArrivalManifestError("seed must be an integer")
    if spec.seed < 0:
        raise ArrivalManifestError("seed must be non-negative")
    if spec.distribution not in SUPPORTED_DISTRIBUTIONS:
        raise ArrivalManifestError(
            f"distribution must be one of {sorted(SUPPORTED_DISTRIBUTIONS)}"
        )
    rps = _validate_positive_finite(spec.rps, "rps")
    duration = _validate_positive_finite(spec.duration_seconds, "duration_seconds")
    return rps, duration


def _request_id(client_id: int, sequence: int) -> str:
    return f"client{client_id}-request{sequence:06d}"


def _exponential_offsets(count: int, duration: float, seed: int) -> tuple[float, ...]:
    if count == 0:
        return ()
    generator = random.Random(seed)
    gaps = [generator.expovariate(1.0) for _ in range(count + 1)]
    scale = duration / sum(gaps)
    elapsed = 0.0
    offsets: list[float] = []
    for gap in gaps[:-1]:
        elapsed += gap
        offsets.append(elapsed * scale)
    return tuple(offsets)


def _poisson_offsets(
    rps: float, duration: float, seed: int, client_id: int
) -> tuple[float, ...]:
    generator = random.Random((seed << 16) ^ client_id)
    elapsed = 0.0
    offsets: list[float] = []
    while True:
        elapsed += generator.expovariate(rps)
        if elapsed >= duration:
            return tuple(offsets)
        offsets.append(elapsed)


def build_arrivals(spec: ArrivalSpec) -> tuple[Arrival, ...]:
    """Build a deterministic open-loop arrival sequence for one client."""

    rps, duration = _validate_spec(spec)
    count = math.floor(rps * duration)
    if spec.distribution in EXPLICIT_DISTRIBUTIONS:
        raise ArrivalManifestError(
            f"{spec.distribution} arrivals require write_explicit_manifest"
        )
    if spec.distribution == "uniform":
        offsets = tuple(sequence / rps for sequence in range(count))
    elif spec.distribution == "poisson":
        offsets = _poisson_offsets(rps, duration, spec.seed, spec.client_id)
    else:
        offsets = _exponential_offsets(count, duration, spec.seed)
    return tuple(
        Arrival(
            request_id=_request_id(spec.client_id, sequence),
            client_id=spec.client_id,
            sequence=sequence,
            offset_seconds=offset,
        )
        for sequence, offset in enumerate(offsets)
    )


def manifest_metadata_path(path: Path) -> Path:
    """Return the JSON sidecar path for a CSV arrival manifest."""

    path = Path(path)
    return path.with_suffix(path.suffix + ".metadata.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_specs(specs: Sequence[ArrivalSpec]) -> tuple[ArrivalSpec, ...]:
    if isinstance(specs, (str, bytes)):
        raise ArrivalManifestError("specs must be a sequence of ArrivalSpec objects")
    normalized = tuple(specs)
    if not normalized:
        raise ArrivalManifestError("arrival manifest requires at least one client spec")
    if any(not isinstance(spec, ArrivalSpec) for spec in normalized):
        raise ArrivalManifestError("every manifest spec must be an ArrivalSpec")
    for spec in normalized:
        _validate_spec(spec)
    client_ids = [spec.client_id for spec in normalized]
    if len(client_ids) != len(set(client_ids)):
        raise ArrivalManifestError("arrival manifest has duplicate client IDs")
    if sorted(client_ids) != list(range(len(normalized))):
        raise ArrivalManifestError("arrival manifest client IDs must be contiguous from zero")
    durations = {float(spec.duration_seconds) for spec in normalized}
    if len(durations) != 1:
        raise ArrivalManifestError("all arrival specs must use one measurement duration")
    return tuple(sorted(normalized, key=lambda spec: spec.client_id))


def _all_arrivals(specs: Sequence[ArrivalSpec]) -> tuple[Arrival, ...]:
    rows = [arrival for spec in specs for arrival in build_arrivals(spec)]
    rows.sort(key=lambda row: (row.offset_seconds, row.client_id, row.sequence))
    return tuple(rows)


def _expected_count(spec: ArrivalSpec) -> int:
    rps, duration = _validate_spec(spec)
    return math.floor(rps * duration)


def _replayed_count(spec: ArrivalSpec) -> int:
    if spec.distribution in REPLAYABLE_DISTRIBUTIONS:
        return len(build_arrivals(spec))
    return _expected_count(spec)


def _validate_explicit_rows(
    rows: Sequence[Arrival], specs: Sequence[ArrivalSpec]
) -> tuple[Arrival, ...]:
    normalized_rows = tuple(rows)
    duration = float(specs[0].duration_seconds)
    expected_counts = [_expected_count(spec) for spec in specs]
    actual_counts = [0] * len(specs)
    next_sequences = [0] * len(specs)
    prior_key: tuple[float, int, int] | None = None
    for index, row in enumerate(normalized_rows):
        if not isinstance(row, Arrival):
            raise ArrivalManifestError("explicit rows must contain Arrival objects")
        if row.client_id < 0 or row.client_id >= len(specs):
            raise ArrivalManifestError(f"explicit row {index} has an invalid client")
        if not math.isfinite(row.offset_seconds) or not 0 <= row.offset_seconds < duration:
            raise ArrivalManifestError(f"explicit row {index} has an invalid offset")
        expected_sequence = next_sequences[row.client_id]
        if row.sequence != expected_sequence:
            raise ArrivalManifestError(f"explicit row {index} has an invalid sequence")
        if row.request_id != _request_id(row.client_id, row.sequence):
            raise ArrivalManifestError(f"explicit row {index} has an invalid request ID")
        key = (row.offset_seconds, row.client_id, row.sequence)
        if prior_key is not None and key < prior_key:
            raise ArrivalManifestError("explicit arrival rows are not globally ordered")
        prior_key = key
        next_sequences[row.client_id] += 1
        actual_counts[row.client_id] += 1
    if actual_counts != expected_counts:
        raise ArrivalManifestError("explicit arrival rows do not match offered counts")
    return normalized_rows


def _write_rows(path: Path, rows: Sequence[Arrival]) -> None:
    try:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        "request_id": row.request_id,
                        "client_id": row.client_id,
                        "sequence": row.sequence,
                        "offset_seconds": format(row.offset_seconds, ".17g"),
                    }
                )
    except OSError as error:
        raise ArrivalManifestError(f"cannot write arrival manifest {path}: {error}") from error


def _write_metadata(
    path: Path, specs: Sequence[ArrivalSpec], rows: Sequence[Arrival]
) -> dict[str, object]:
    duration = float(specs[0].duration_seconds)
    spec_documents = []
    for spec in specs:
        document = asdict(spec)
        document["rps"] = float(spec.rps)
        document["duration_seconds"] = float(spec.duration_seconds)
        document["offered_count"] = sum(
            row.client_id == spec.client_id for row in rows
        )
        spec_documents.append(document)
    metadata: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "csv_file": path.name,
        "csv_sha256": _sha256(path),
        "columns": list(CSV_COLUMNS),
        "client_count": len(specs),
        "request_count": len(rows),
        "measurement_seconds": duration,
        "drain_seconds": DEFAULT_DRAIN_SECONDS,
        "drain_deadline_offset_seconds": duration + DEFAULT_DRAIN_SECONDS,
        "specs": spec_documents,
    }
    metadata_path = manifest_metadata_path(path)
    try:
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except OSError as error:
        raise ArrivalManifestError(
            f"cannot write arrival metadata {metadata_path}: {error}"
        ) from error
    return metadata


def write_manifest(path: Path, specs: Sequence[ArrivalSpec]) -> dict[str, object]:
    """Write a canonical CSV manifest and deterministic JSON metadata sidecar."""

    path = Path(path)
    normalized_specs = _normalized_specs(specs)
    if any(spec.distribution not in REPLAYABLE_DISTRIBUTIONS for spec in normalized_specs):
        raise ArrivalManifestError("explicit distributions require write_explicit_manifest")
    rows = _all_arrivals(normalized_specs)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_rows(path, rows)
    return _write_metadata(path, normalized_specs, rows)


def write_explicit_manifest(
    path: Path, specs: Sequence[ArrivalSpec], rows: Sequence[Arrival]
) -> dict[str, object]:
    """Write strictly validated rows for an explicit dynamic distribution."""

    path = Path(path)
    normalized_specs = _normalized_specs(specs)
    if any(spec.distribution not in EXPLICIT_DISTRIBUTIONS for spec in normalized_specs):
        raise ArrivalManifestError("explicit manifests require explicit distributions")
    normalized_rows = _validate_explicit_rows(rows, normalized_specs)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_rows(path, normalized_rows)
    return _write_metadata(path, normalized_specs, normalized_rows)


def _read_json_object(path: Path) -> dict[str, object]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ArrivalManifestError(f"cannot read arrival metadata {path}: {error}") from error
    if not isinstance(document, dict):
        raise ArrivalManifestError(f"arrival metadata is not an object: {path}")
    return document


def _specs_from_metadata(metadata: Mapping[str, object]) -> tuple[ArrivalSpec, ...]:
    raw_specs = metadata.get("specs")
    if not isinstance(raw_specs, list):
        raise ArrivalManifestError("arrival metadata specs must be a list")
    specs: list[ArrivalSpec] = []
    expected_keys = {
        "client_id",
        "rps",
        "duration_seconds",
        "seed",
        "distribution",
        "offered_count",
    }
    for index, raw_spec in enumerate(raw_specs):
        if not isinstance(raw_spec, dict) or set(raw_spec) != expected_keys:
            raise ArrivalManifestError(f"arrival metadata spec {index} has invalid fields")
        try:
            spec = ArrivalSpec(
                client_id=raw_spec["client_id"],
                rps=raw_spec["rps"],
                duration_seconds=raw_spec["duration_seconds"],
                seed=raw_spec["seed"],
                distribution=raw_spec["distribution"],
            )
        except TypeError as error:
            raise ArrivalManifestError(f"arrival metadata spec {index} is invalid") from error
        _validate_spec(spec)
        if raw_spec["offered_count"] != _replayed_count(spec):
            raise ArrivalManifestError(
                f"arrival metadata offered count mismatch for client {spec.client_id}"
            )
        specs.append(spec)
    return _normalized_specs(specs)


def _validated_metadata(path: Path) -> tuple[dict[str, object], tuple[ArrivalSpec, ...]]:
    metadata_path = manifest_metadata_path(path)
    metadata = _read_json_object(metadata_path)
    expected_metadata_keys = {
        "schema_version",
        "csv_file",
        "csv_sha256",
        "columns",
        "client_count",
        "request_count",
        "measurement_seconds",
        "drain_seconds",
        "drain_deadline_offset_seconds",
        "specs",
    }
    if set(metadata) != expected_metadata_keys:
        raise ArrivalManifestError("arrival metadata has invalid fields")
    if metadata["schema_version"] != SCHEMA_VERSION:
        raise ArrivalManifestError("unsupported arrival metadata schema version")
    if metadata["csv_file"] != path.name:
        raise ArrivalManifestError("arrival metadata names a different CSV file")
    if metadata["columns"] != list(CSV_COLUMNS):
        raise ArrivalManifestError("arrival metadata has invalid CSV columns")
    if metadata["drain_seconds"] != DEFAULT_DRAIN_SECONDS:
        raise ArrivalManifestError("arrival metadata drain boundary must be 30 seconds")
    specs = _specs_from_metadata(metadata)
    duration = float(specs[0].duration_seconds)
    expected_count = sum(_replayed_count(spec) for spec in specs)
    if metadata["client_count"] != len(specs):
        raise ArrivalManifestError("arrival metadata client count mismatch")
    if metadata["request_count"] != expected_count:
        raise ArrivalManifestError("arrival metadata request count mismatch")
    if metadata["measurement_seconds"] != duration:
        raise ArrivalManifestError("arrival metadata measurement duration mismatch")
    if metadata["drain_deadline_offset_seconds"] != duration + DEFAULT_DRAIN_SECONDS:
        raise ArrivalManifestError("arrival metadata drain deadline mismatch")
    checksum = metadata["csv_sha256"]
    if not isinstance(checksum, str) or len(checksum) != 64:
        raise ArrivalManifestError("arrival metadata has invalid CSV checksum")
    return metadata, specs


def read_manifest_metadata(path: Path) -> dict[str, object]:
    """Read and strictly validate a manifest's JSON metadata sidecar."""

    metadata, _ = _validated_metadata(Path(path))
    return metadata


def _parse_csv(path: Path) -> tuple[Arrival, ...]:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(CSV_COLUMNS):
                raise ArrivalManifestError("arrival CSV has invalid columns")
            rows: list[Arrival] = []
            for line_number, raw in enumerate(reader, start=2):
                if None in raw or any(value is None for value in raw.values()):
                    raise ArrivalManifestError(f"arrival CSV row {line_number} is malformed")
                try:
                    row = Arrival(
                        request_id=raw["request_id"],
                        client_id=int(raw["client_id"]),
                        sequence=int(raw["sequence"]),
                        offset_seconds=float(raw["offset_seconds"]),
                    )
                except (KeyError, TypeError, ValueError) as error:
                    raise ArrivalManifestError(
                        f"arrival CSV row {line_number} has invalid values"
                    ) from error
                if not math.isfinite(row.offset_seconds):
                    raise ArrivalManifestError(
                        f"arrival CSV row {line_number} has non-finite offset"
                    )
                rows.append(row)
    except ArrivalManifestError:
        raise
    except (OSError, UnicodeError, csv.Error) as error:
        raise ArrivalManifestError(f"cannot read arrival manifest {path}: {error}") from error
    return tuple(rows)


def read_manifest(path: Path) -> tuple[Arrival, ...]:
    """Read a manifest after checksum, metadata, ordering, and replay validation."""

    path = Path(path)
    metadata, specs = _validated_metadata(path)
    try:
        actual_checksum = _sha256(path)
    except OSError as error:
        raise ArrivalManifestError(f"cannot read arrival manifest {path}: {error}") from error
    if actual_checksum != metadata["csv_sha256"]:
        raise ArrivalManifestError("arrival CSV checksum mismatch")
    actual = _parse_csv(path)
    explicit = [spec.distribution in EXPLICIT_DISTRIBUTIONS for spec in specs]
    if any(explicit):
        if not all(explicit):
            raise ArrivalManifestError("arrival metadata mixes explicit and replayable distributions")
        return _validate_explicit_rows(actual, specs)
    expected = _all_arrivals(specs)
    if len(actual) != len(expected):
        raise ArrivalManifestError("arrival CSV request count mismatch")
    for index, (actual_row, expected_row) in enumerate(zip(actual, expected)):
        if actual_row.request_id != expected_row.request_id:
            raise ArrivalManifestError(f"arrival CSV request ID mismatch at row {index + 2}")
        if actual_row.client_id != expected_row.client_id:
            raise ArrivalManifestError(f"arrival CSV client mismatch at row {index + 2}")
        if actual_row.sequence != expected_row.sequence:
            raise ArrivalManifestError(f"arrival CSV sequence mismatch at row {index + 2}")
        if actual_row.offset_seconds != expected_row.offset_seconds:
            raise ArrivalManifestError(f"arrival CSV offset mismatch at row {index + 2}")
    return actual
