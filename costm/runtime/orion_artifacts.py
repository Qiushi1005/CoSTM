"""Hash-bound CoSTM artifact contracts used by the clean Orion baseline."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from costm.native.builder import validate_artifact
from costm.native.catalog import ModelSpec, TensorSpec, load_catalog
from costm.native.models import (
    LEGACY_CLASSIFIER_ARCHITECTURES,
    model_implementation_contract,
)


CONTRACT_SCHEMA_VERSION = 3
NAMED_CONTRACT_SCHEMA_VERSION = 2
LEGACY_CONTRACT_SCHEMA_VERSION = 1
_COMMON_CONTRACT_KEYS = frozenset(
    {
        "schema_version",
        "client_id",
        "artifact",
        "artifact_manifest_sha256",
        "model_id",
        "architecture",
        "batch",
        "dtype",
        "input_shape",
        "output_shape",
        "checkpoint_sha256",
        "weights_sha256",
        "input_sha256",
        "reference_output_sha256",
        "rtol",
        "atol",
    }
)
_CONTRACT_KEYS_BY_SCHEMA = {
    LEGACY_CONTRACT_SCHEMA_VERSION: _COMMON_CONTRACT_KEYS,
    NAMED_CONTRACT_SCHEMA_VERSION: _COMMON_CONTRACT_KEYS | {"inputs", "outputs"},
    CONTRACT_SCHEMA_VERSION: _COMMON_CONTRACT_KEYS
    | {"implementation", "inputs", "outputs"},
}
_DTYPE_BYTES = {"float32": 4, "int64": 8}
# The VGG16 native exporter pre-transposes its large classifier weights while
# clean Orion executes the eager Linear modules.  On Ada the two deterministic
# FP32 reduction orders differ by up to 1.37e-4, so retain the artifact's rtol
# and apply the smallest audited absolute tolerance that covers that backend
# boundary.  Other architectures continue to use their artifact tolerances.
_ORION_EAGER_TOLERANCE_FLOORS = {
    "vgg16": {"rtol": 1.0e-4, "atol": 2.0e-4},
}


class OrionArtifactError(RuntimeError):
    """Raised when Orion cannot bind an exact native artifact workload."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise OrionArtifactError(f"cannot hash {path}: {error}") from error
    return digest.hexdigest()


def _catalog_model(
    architecture: str,
    batch: int,
    model_id: str | None,
) -> ModelSpec:
    try:
        catalog = load_catalog()
        if model_id is not None:
            spec = catalog.model(model_id)
            if spec.architecture != architecture or spec.batch != batch:
                raise OrionArtifactError(
                    f"catalog model {model_id} differs from {architecture} batch-{batch}"
                )
            return spec
    except (OSError, RuntimeError, ValueError) as error:
        if isinstance(error, OrionArtifactError):
            raise
        raise OrionArtifactError(f"cannot load the model catalog: {error}") from error
    matches = tuple(
        model
        for model in catalog.models
        if model.architecture == architecture and model.batch == batch
    )
    if len(matches) != 1:
        raise OrionArtifactError(
            f"catalog has no unique {architecture} batch-{batch} workload"
        )
    return matches[0]


def _sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise OrionArtifactError(f"{label} is not a lowercase SHA-256 digest")
    return value


def _named_tensor_contracts(
    manifest: Mapping[str, Any],
    *,
    specs: Sequence[TensorSpec],
    table_name: str,
    offset_name: str,
) -> list[dict[str, object]]:
    rows = manifest.get(table_name)
    tensors = manifest.get("tensors")
    model = manifest.get("model")
    if not isinstance(rows, list) or len(rows) != len(specs):
        raise OrionArtifactError(
            f"artifact {table_name} count differs from the catalog workload"
        )
    if not isinstance(tensors, list) or not isinstance(model, Mapping):
        raise OrionArtifactError("artifact tensor or model table is missing")
    named_rows = model.get(table_name)
    if named_rows is None and len(specs) == 1:
        named_rows = [None]
    if not isinstance(named_rows, list) or len(named_rows) != len(specs):
        raise OrionArtifactError(
            f"artifact model {table_name} contract differs from the catalog workload"
        )

    contracts: list[dict[str, object]] = []
    previous_end = 0
    for index, (row, named, spec) in enumerate(
        zip(rows, named_rows, specs, strict=True)
    ):
        if not isinstance(row, Mapping) or (
            named is not None and not isinstance(named, Mapping)
        ):
            raise OrionArtifactError(f"artifact {table_name} row {index} is invalid")
        tensor_id = row.get("tensor_id")
        if (
            isinstance(tensor_id, bool)
            or not isinstance(tensor_id, int)
            or not 0 <= tensor_id < len(tensors)
            or not isinstance(tensors[tensor_id], Mapping)
        ):
            raise OrionArtifactError(
                f"artifact {table_name} row {index} tensor ID is invalid"
            )
        tensor = tensors[tensor_id]
        expected_named = {
            "dtype": spec.dtype,
            "name": spec.name,
            "shape": list(spec.shape),
            "tensor_id": tensor_id,
        }
        if named is not None and dict(named) != expected_named:
            raise OrionArtifactError(
                f"artifact model {table_name} row {index} differs from the catalog"
            )
        expected_kind = "input" if table_name == "inputs" else "output"
        if (
            tensor.get("kind") != expected_kind
            or tensor.get("dtype") != spec.dtype
            or tensor.get("shape") != list(spec.shape)
        ):
            raise OrionArtifactError(
                f"artifact {table_name} tensor {spec.name} differs from the catalog"
            )
        offset = row.get(offset_name)
        byte_count = row.get("bytes")
        expected_bytes = math.prod(spec.shape) * _DTYPE_BYTES[spec.dtype]
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or offset < previous_end
            or isinstance(byte_count, bool)
            or not isinstance(byte_count, int)
            or byte_count != expected_bytes
        ):
            raise OrionArtifactError(
                f"artifact {table_name} slice {spec.name} has invalid placement"
            )
        digest = _sha256(row.get("sha256"), f"artifact {table_name} {spec.name} hash")
        contracts.append(
            {
                "name": spec.name,
                "shape": list(spec.shape),
                "dtype": spec.dtype,
                "tensor_id": tensor_id,
                "offset": offset,
                "bytes": byte_count,
                "sha256": digest,
            }
        )
        previous_end = offset + byte_count
    return contracts


def _implementation_matches(
    spec: ModelSpec,
    recorded: object,
    current: Mapping[str, object],
) -> bool:
    return recorded == current


def build_shared_artifact_contract(
    artifact: Path,
    *,
    client_id: int,
    architecture: str,
    batch: int,
    model_id: str | None = None,
) -> dict[str, object]:
    """Validate one native artifact and return its canonical Orion binding."""

    try:
        root = artifact.expanduser().resolve(strict=True)
        manifest = validate_artifact(root)
    except (OSError, RuntimeError, ValueError) as error:
        raise OrionArtifactError(f"invalid artifact {artifact}: {error}") from error
    if isinstance(client_id, bool) or not isinstance(client_id, int) or client_id < 0:
        raise OrionArtifactError("artifact client_id must be a nonnegative integer")
    if not isinstance(architecture, str) or not architecture:
        raise OrionArtifactError("artifact architecture must be non-empty")
    if isinstance(batch, bool) or not isinstance(batch, int) or batch <= 0:
        raise OrionArtifactError("artifact batch must be positive")

    spec = _catalog_model(architecture, batch, model_id)
    model = manifest.get("model")
    if not isinstance(model, Mapping):
        raise OrionArtifactError("artifact model metadata is missing")
    expected_model = {
        "id": spec.id,
        "architecture": architecture,
        "batch": batch,
        "dtype": spec.dtype,
        "input_shape": list(spec.input_shape),
        "layout": (
            "BATCH_SEQUENCE"
            if architecture in {"bert_base_qa", "distilbert_qa", "roberta_base_qa"}
            else "NCHW"
        ),
        "evaluation_mode": "eval",
    }
    for field, expected in expected_model.items():
        if model.get(field) != expected:
            raise OrionArtifactError(
                f"artifact model {field}={model.get(field)!r} differs from {expected!r}"
            )
    checkpoint = _sha256(model.get("checkpoint_sha256"), "artifact checkpoint hash")
    weights = _sha256(model.get("weights_sha256"), "artifact weights hash")
    if checkpoint != weights:
        raise OrionArtifactError("artifact checkpoint and weights hashes differ")
    try:
        implementation = model_implementation_contract(spec)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise OrionArtifactError(
            f"cannot identify model implementation {spec.id}: {error}"
        ) from error
    recorded_implementation = model.get("implementation")
    if recorded_implementation is None:
        if spec.architecture not in LEGACY_CLASSIFIER_ARCHITECTURES:
            raise OrionArtifactError("artifact model implementation provenance is missing")
    elif not _implementation_matches(spec, recorded_implementation, implementation):
        raise OrionArtifactError(
            "artifact model implementation differs from the installed adapter"
        )

    inputs = _named_tensor_contracts(
        manifest,
        specs=spec.inputs,
        table_name="inputs",
        offset_name="offset",
    )
    outputs = _named_tensor_contracts(
        manifest,
        specs=spec.outputs,
        table_name="outputs",
        offset_name="file_offset",
    )
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise OrionArtifactError("artifact file table is missing")
    input_file = files.get("reference/input.bin")
    output_file = files.get("reference/output.bin")
    if not isinstance(input_file, Mapping) or not isinstance(output_file, Mapping):
        raise OrionArtifactError("artifact reference file records are missing")
    for label, record, contracts in (
        ("reference/input.bin", input_file, inputs),
        ("reference/output.bin", output_file, outputs),
    ):
        file_bytes = record.get("bytes")
        if (
            isinstance(file_bytes, bool)
            or not isinstance(file_bytes, int)
            or not contracts
            or contracts[-1]["offset"] + contracts[-1]["bytes"] != file_bytes
        ):
            raise OrionArtifactError(
                f"artifact {label} is not exactly covered by its tensor slices"
            )
        _sha256(record.get("sha256"), f"artifact {label} hash")

    correctness = manifest.get("correctness")
    if not isinstance(correctness, Mapping):
        raise OrionArtifactError("artifact correctness tolerances are missing")
    tolerances: dict[str, float] = {}
    for name in ("rtol", "atol"):
        value = correctness.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0
        ):
            raise OrionArtifactError(f"artifact {name} must be finite and nonnegative")
        tolerances[name] = float(value)
    for name, floor in _ORION_EAGER_TOLERANCE_FLOORS.get(architecture, {}).items():
        tolerances[name] = max(tolerances[name], floor)

    return {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "client_id": client_id,
        "artifact": str(root),
        "artifact_manifest_sha256": sha256_file(root / "manifest.json"),
        "model_id": spec.id,
        "architecture": architecture,
        "batch": batch,
        "dtype": spec.dtype,
        "input_shape": list(spec.inputs[0].shape),
        "output_shape": list(spec.outputs[0].shape),
        "implementation": implementation,
        "inputs": inputs,
        "outputs": outputs,
        "checkpoint_sha256": checkpoint,
        "weights_sha256": weights,
        "input_sha256": input_file["sha256"],
        "reference_output_sha256": output_file["sha256"],
        "rtol": tolerances["rtol"],
        "atol": tolerances["atol"],
    }


def encode_shared_artifact_contracts(bindings: Sequence[Mapping[str, object]]) -> str:
    return json.dumps(list(bindings), allow_nan=False, sort_keys=True, separators=(",", ":"))


def decode_shared_artifact_contracts(payload: str) -> tuple[dict[str, object], ...]:
    try:
        document = json.loads(payload)
    except (TypeError, json.JSONDecodeError) as error:
        raise OrionArtifactError(f"invalid shared artifact JSON: {error}") from error
    if not isinstance(document, list) or not document:
        raise OrionArtifactError("shared artifact contract must be a non-empty list")
    bindings: list[dict[str, object]] = []
    for index, row in enumerate(document):
        if not isinstance(row, dict):
            raise OrionArtifactError(f"shared artifact contract {index} has invalid fields")
        schema = row.get("schema_version")
        expected_keys = _CONTRACT_KEYS_BY_SCHEMA.get(schema)
        if expected_keys is None or set(row) != expected_keys:
            raise OrionArtifactError(f"shared artifact contract {index} has invalid fields")
        if row.get("client_id") != index:
            raise OrionArtifactError("shared artifact client IDs must be contiguous and ordered")
        bindings.append(dict(row))
    return tuple(bindings)


__all__ = [
    "CONTRACT_SCHEMA_VERSION",
    "LEGACY_CONTRACT_SCHEMA_VERSION",
    "NAMED_CONTRACT_SCHEMA_VERSION",
    "OrionArtifactError",
    "build_shared_artifact_contract",
    "decode_shared_artifact_contracts",
    "encode_shared_artifact_contracts",
    "sha256_file",
]
