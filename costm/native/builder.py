"""Transactional builder and integrity validator for static native artifacts."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Callable, Mapping, Sequence

from .schema import (
    PLAN_SCHEMA_VERSION,
    ArenaKind,
    ArenaRecord,
    ArgumentRecord,
    KernelRecord,
    PlanError,
    StaticPlan,
    TensorRecord,
    decode_plan,
    encode_plan,
)


ARTIFACT_SCHEMA_VERSION = 1
ARENA_ALIGNMENT = 256
SUPPORTED_CUDA_ARCHITECTURES = frozenset({"sm_70", "sm_89"})
EXPECTED_ARTIFACT_FILES = frozenset(
    {
        "manifest.json",
        "modules/module-000.cubin",
        "plan.bin",
        "constants.bin",
        "reference/input.bin",
        "reference/output.bin",
    }
)
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_DTYPE_RE = re.compile(r"^(bool|(?:u?int|float|bfloat|complex)([0-9]+))(?:x([0-9]+))?$")
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_RENAME_EXCHANGE = 2
_AT_FDCWD = -100
_NAMED_CONTRACT_REQUIRED_ARCHITECTURES = frozenset(
    {"bert_base_qa", "distilbert_qa", "roberta_base_qa", "vgg16", "yolov5s"}
)


class ArtifactBuildError(RuntimeError):
    """The deployment input cannot be represented as a static artifact."""


class ArtifactValidationError(ArtifactBuildError):
    """An artifact path failed a fail-closed integrity check."""

    def __init__(self, path: str, detail: str):
        self.path = path
        self.detail = detail
        super().__init__(f"{path}: {detail}")


@dataclass(frozen=True)
class TensorPayload:
    """Canonical little-endian, C-order bytes for one fixed-shape tensor."""

    shape: tuple[int, ...]
    dtype: str
    data: bytes
    name: str = ""

    def __post_init__(self) -> None:
        shape = _validate_shape(self.shape, "tensor payload shape")
        if not isinstance(self.dtype, str) or not self.dtype:
            raise ArtifactBuildError("tensor payload dtype must be a non-empty string")
        if not isinstance(self.data, (bytes, bytearray, memoryview)):
            raise ArtifactBuildError("tensor payload data must be bytes-like")
        if not isinstance(self.name, str) or "\0" in self.name:
            raise ArtifactBuildError("tensor payload name must be a string without NUL")
        payload = bytes(self.data)
        expected = _tensor_bytes(shape, self.dtype)
        if len(payload) != expected:
            raise ArtifactBuildError(
                f"tensor payload has {len(payload)} bytes, expected {expected} "
                f"for shape={shape}, dtype={self.dtype}"
            )
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "data", payload)


@dataclass(frozen=True)
class BuildMetadata:
    model_id: str
    architecture: str
    batch: int
    input_shape: tuple[int, ...]
    dtype: str
    checkpoint_sha256: str
    weights_sha256: str
    builder_commit: str
    implementation: Mapping[str, object] = field(default_factory=dict)
    target: str = "cuda -arch=sm_70"
    layout: str = "NCHW"
    evaluation_mode: str = "eval"
    rtol: float = 1e-4
    atol: float = 1e-5

    def __post_init__(self) -> None:
        for label, value in (
            ("model_id", self.model_id),
            ("architecture", self.architecture),
            ("dtype", self.dtype),
            ("builder_commit", self.builder_commit),
            ("target", self.target),
            ("layout", self.layout),
            ("evaluation_mode", self.evaluation_mode),
        ):
            if not isinstance(value, str) or not value:
                raise ArtifactBuildError(f"{label} must be a non-empty string")
        if isinstance(self.batch, bool) or not isinstance(self.batch, int) or self.batch <= 0:
            raise ArtifactBuildError("batch must be a positive integer")
        shape = _validate_shape(self.input_shape, "input_shape")
        if shape and shape[0] != self.batch and len(shape) > 1:
            raise ArtifactBuildError(
                f"batch {self.batch} differs from input_shape[0] {shape[0]}"
            )
        _require_sha256(self.checkpoint_sha256, "checkpoint_sha256")
        _require_sha256(self.weights_sha256, "weights_sha256")
        if not isinstance(self.implementation, Mapping):
            raise ArtifactBuildError("implementation must be a JSON object")
        try:
            implementation = json.loads(
                json.dumps(
                    self.implementation,
                    allow_nan=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
        except (TypeError, ValueError) as error:
            raise ArtifactBuildError(
                f"implementation is not canonical JSON: {error}"
            ) from error
        if not isinstance(implementation, dict):
            raise ArtifactBuildError("implementation must be a JSON object")
        object.__setattr__(self, "implementation", implementation)
        for label, value in (("rtol", self.rtol), ("atol", self.atol)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ArtifactBuildError(f"{label} must be numeric")
            if not math.isfinite(float(value)) or value < 0:
                raise ArtifactBuildError(f"{label} must be finite and nonnegative")
        architectures = set(re.findall(r"\bsm_\d+\b", self.target))
        if len(architectures) != 1 or not architectures <= SUPPORTED_CUDA_ARCHITECTURES:
            raise ArtifactBuildError(
                "target must select exactly one supported CUDA architecture "
                f"{sorted(SUPPORTED_CUDA_ARCHITECTURES)}, found {self.target!r}"
            )
        object.__setattr__(self, "input_shape", shape)


@dataclass(frozen=True)
class CompiledModel:
    """Framework-independent outputs of Relax/TIR/CUDA compilation."""

    logical_plan: Any
    kernels: tuple[KernelRecord, ...]
    arguments: tuple[ArgumentRecord, ...]
    cubin: bytes
    detached_parameters: tuple[Any, ...]
    expected_symbols: tuple[str, ...]
    compiler: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kernels", tuple(self.kernels))
        object.__setattr__(self, "arguments", tuple(self.arguments))
        object.__setattr__(self, "detached_parameters", tuple(self.detached_parameters))
        object.__setattr__(self, "expected_symbols", tuple(self.expected_symbols))
        if not isinstance(self.cubin, (bytes, bytearray, memoryview)) or not self.cubin:
            raise ArtifactBuildError("compiled cubin must be non-empty bytes")
        object.__setattr__(self, "cubin", bytes(self.cubin))
        if not isinstance(self.compiler, Mapping):
            raise ArtifactBuildError("compiler identity must be a mapping")


@dataclass(frozen=True)
class ConstantPlacement:
    tensor_id: int
    parameter_index: int | None
    offset: int
    bytes: int
    sha256: str
    source: str


@dataclass(frozen=True)
class PackedConstants:
    data: bytes
    placements: tuple[ConstantPlacement, ...]
    alignment: int = ARENA_ALIGNMENT


@dataclass(frozen=True)
class BuildResult:
    path: Path
    manifest_path: Path
    manifest: Mapping[str, object]
    archived_manifest: Path | None = None


@dataclass(frozen=True)
class _FilePlacement:
    tensor_id: int
    offset: int
    bytes: int
    sha256: str
    parameter_index: int | None
    name: str


@dataclass(frozen=True)
class _PackedTensorFile:
    data: bytes
    placements: tuple[_FilePlacement, ...]


Compiler = Callable[[Path, BuildMetadata, tuple[TensorPayload, ...]], CompiledModel]


def _static_binary_scalar_result(operator: str, values: Sequence[object]) -> object:
    """Evaluate ONNX shape arithmetic as one typed scalar, never an ndarray."""

    import numpy as np

    if operator not in {"Add", "Sub", "Mul", "Div"}:
        raise ArtifactBuildError(
            f"unsupported static ONNX binary shape operator {operator}"
        )
    if len(values) != 2:
        raise ArtifactBuildError(
            f"static ONNX binary operator {operator} expects two values"
        )
    if operator == "Div" and all(isinstance(value, (int, np.integer)) for value in values):
        if values[1] == 0:
            raise ArtifactBuildError("static ONNX integer division by zero")
        return int(values[0] / values[1])
    result = np.asarray(
        {
            "Add": np.add,
            "Sub": np.subtract,
            "Mul": np.multiply,
            "Div": np.divide,
        }[operator](*values)
    )
    if result.size != 1:
        raise ArtifactBuildError(
            "static ONNX shape arithmetic produced a non-scalar value: "
            f"shape={tuple(result.shape)}"
        )
    return result.reshape(()).item()


def _validate_shape(value: object, label: str) -> tuple[int, ...]:
    if not isinstance(value, (tuple, list)):
        raise ArtifactBuildError(f"{label} must be a tuple or list")
    shape = tuple(value)
    for dimension in shape:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise ArtifactBuildError(f"{label} has invalid dimension {dimension!r}")
    return shape


def _dtype_storage_bytes(dtype: str) -> int:
    match = _DTYPE_RE.fullmatch(dtype)
    if match is None:
        raise ArtifactBuildError(f"unsupported tensor dtype {dtype!r}")
    if match.group(1) == "bool":
        bits = 1
    else:
        bits = int(match.group(2))
    lanes = int(match.group(3) or "1")
    if bits <= 0 or lanes <= 0:
        raise ArtifactBuildError(f"invalid tensor dtype {dtype!r}")
    return ((bits + 7) // 8) * lanes


def _tensor_bytes(shape: tuple[int, ...], dtype: str) -> int:
    return math.prod(shape) * _dtype_storage_bytes(dtype)


def _require_sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or _HASH_RE.fullmatch(value) is None:
        raise ArtifactBuildError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise ArtifactBuildError(f"could not hash {path}: {error}") from error
    return digest.hexdigest()


def _align_up(value: int, alignment: int) -> int:
    if (
        isinstance(alignment, bool)
        or not isinstance(alignment, int)
        or alignment <= 0
        or alignment & (alignment - 1)
    ):
        raise ArtifactBuildError("alignment must be a positive power of two")
    return (value + alignment - 1) & -alignment


def _logical_tensors(logical_plan: Any) -> tuple[Any, ...]:
    try:
        tensors = tuple(logical_plan.tensors)
    except (AttributeError, TypeError) as error:
        raise ArtifactBuildError("logical plan has no tensor table") from error
    ids = tuple(getattr(tensor, "id", None) for tensor in tensors)
    if ids != tuple(range(len(tensors))):
        raise ArtifactBuildError(f"logical tensor IDs are not contiguous: {ids}")
    for tensor in tensors:
        _validate_shape(getattr(tensor, "shape", None), f"tensor {tensor.id} shape")
        _tensor_bytes(tuple(tensor.shape), str(tensor.dtype))
    return tensors


def _coerce_parameter(value: Any, expected: Any, index: int) -> TensorPayload:
    if isinstance(value, TensorPayload):
        payload = value
    else:
        try:
            array = value.numpy() if hasattr(value, "numpy") else value
            import numpy as np

            array = np.asarray(array)
        except (ImportError, RuntimeError, TypeError, ValueError) as error:
            raise ArtifactBuildError(
                f"detached parameter {index} cannot be materialized on CPU: {error}"
            ) from error
        dtype = str(getattr(value, "dtype", array.dtype))
        if array.dtype.hasobject:
            raise ArtifactBuildError(f"detached parameter {index} has object dtype")
        if array.dtype.itemsize > 1 and (
            array.dtype.byteorder == ">"
            or (array.dtype.byteorder == "=" and struct.pack("=H", 1) == b"\0\1")
        ):
            array = array.byteswap().view(array.dtype.newbyteorder("<"))
        payload = TensorPayload(
            tuple(int(item) for item in array.shape),
            dtype,
            np.ascontiguousarray(array).tobytes(order="C"),
        )
    expected_shape = tuple(expected.shape)
    if payload.shape != expected_shape:
        raise ArtifactBuildError(
            f"detached parameter {index} shape {payload.shape} does not match "
            f"tensor {expected.id} shape {expected_shape}"
        )
    if payload.dtype != str(expected.dtype):
        raise ArtifactBuildError(
            f"detached parameter {index} dtype {payload.dtype} does not match "
            f"tensor {expected.id} dtype {expected.dtype}"
        )
    return payload


def pack_constants(
    logical_plan: Any,
    detached_parameters: Sequence[Any],
    *,
    alignment: int = ARENA_ALIGNMENT,
) -> PackedConstants:
    """Validate and pack parameter constants by ``parameter_index`` only."""

    tensors = _logical_tensors(logical_plan)
    parameter_rows = [
        tensor
        for tensor in tensors
        if tensor.kind == "constant" and tensor.constant_source == "parameter"
    ]
    indices = [getattr(tensor, "parameter_index", None) for tensor in parameter_rows]
    if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in indices):
        raise ArtifactBuildError(f"constant parameter_index values are invalid: {indices}")
    ordered_parameters = sorted(parameter_rows, key=lambda tensor: tensor.parameter_index)
    ordered_indices = [tensor.parameter_index for tensor in ordered_parameters]
    if ordered_indices != list(range(len(ordered_parameters))):
        raise ArtifactBuildError(
            "constant parameter_index values must be unique and contiguous from zero; "
            f"found {ordered_indices}"
        )
    detached = tuple(detached_parameters)
    if len(detached) != len(ordered_parameters):
        raise ArtifactBuildError(
            f"detached parameter count {len(detached)} does not match "
            f"logical parameter count {len(ordered_parameters)}"
        )

    materialized: list[tuple[Any, TensorPayload, str]] = []
    for tensor in ordered_parameters:
        index = tensor.parameter_index
        payload = _coerce_parameter(detached[index], tensor, index)
        materialized.append((tensor, payload, "parameter"))
    inline_rows = sorted(
        (
            tensor
            for tensor in tensors
            if tensor.kind == "constant" and tensor.constant_source == "inline"
        ),
        key=lambda tensor: tensor.id,
    )
    for tensor in inline_rows:
        if tensor.parameter_index is not None:
            raise ArtifactBuildError(
                f"inline constant tensor {tensor.id} unexpectedly has parameter_index"
            )
        data = getattr(tensor, "constant_data", None)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ArtifactBuildError(f"inline constant tensor {tensor.id} has no bytes")
        payload = TensorPayload(tuple(tensor.shape), str(tensor.dtype), bytes(data))
        expected_hash = getattr(tensor, "constant_sha256", None)
        if expected_hash != _sha256(payload.data):
            raise ArtifactBuildError(
                f"inline constant tensor {tensor.id} SHA-256 does not match its bytes"
            )
        if getattr(tensor, "constant_encoding", None) != "little-endian-c-order":
            raise ArtifactBuildError(
                f"inline constant tensor {tensor.id} has no canonical encoding"
            )
        materialized.append((tensor, payload, "inline"))

    other_constants = [
        tensor
        for tensor in tensors
        if tensor.kind == "constant"
        and tensor.constant_source not in ("parameter", "inline")
    ]
    if other_constants:
        raise ArtifactBuildError(
            f"constant tensors have unsupported sources: {[row.id for row in other_constants]}"
        )

    packed = bytearray()
    placements: list[ConstantPlacement] = []
    for tensor, payload, source in materialized:
        offset = _align_up(len(packed), alignment)
        packed.extend(bytes(offset - len(packed)))
        packed.extend(payload.data)
        placements.append(
            ConstantPlacement(
                tensor_id=tensor.id,
                parameter_index=tensor.parameter_index,
                offset=offset,
                bytes=len(payload.data),
                sha256=_sha256(payload.data),
                source=source,
            )
        )
    return PackedConstants(bytes(packed), tuple(placements), alignment)


def _pack_tensor_file(
    tensors: Sequence[Any],
    payloads: Sequence[TensorPayload],
    label: str,
) -> _PackedTensorFile:
    rows = tuple(tensors)
    values = tuple(payloads)
    if len(rows) != len(values):
        raise ArtifactBuildError(
            f"{label} tensor count {len(values)} does not match plan count {len(rows)}"
        )
    packed = bytearray()
    placements: list[_FilePlacement] = []
    for index, (tensor, payload) in enumerate(zip(rows, values, strict=True)):
        if payload.shape != tuple(tensor.shape):
            raise ArtifactBuildError(
                f"{label} {index} shape {payload.shape} does not match tensor "
                f"{tensor.id} shape {tuple(tensor.shape)}"
            )
        if payload.dtype != str(tensor.dtype):
            raise ArtifactBuildError(
                f"{label} {index} dtype {payload.dtype} does not match tensor "
                f"{tensor.id} dtype {tensor.dtype}"
            )
        tensor_name = str(tensor.name)
        if label == "input" and payload.name and payload.name != tensor_name:
            raise ArtifactBuildError(
                f"{label} {index} name {payload.name!r} does not match "
                f"tensor {tensor.id} name {tensor_name!r}"
            )
        offset = _align_up(len(packed), ARENA_ALIGNMENT)
        packed.extend(bytes(offset - len(packed)))
        packed.extend(payload.data)
        placements.append(
            _FilePlacement(
                tensor_id=tensor.id,
                offset=offset,
                bytes=len(payload.data),
                sha256=_sha256(payload.data),
                parameter_index=getattr(tensor, "parameter_index", None),
                name=payload.name or tensor_name,
            )
        )
    return _PackedTensorFile(bytes(packed), tuple(placements))


def _storage_layout(logical_plan: Any) -> tuple[dict[int, tuple[ArenaKind, int]], dict[ArenaKind, int]]:
    try:
        slots = tuple(logical_plan.storage_slots)
    except (AttributeError, TypeError) as error:
        raise ArtifactBuildError("logical plan has no storage-slot table") from error
    ids = tuple(getattr(slot, "id", None) for slot in slots)
    if ids != tuple(range(len(slots))):
        raise ArtifactBuildError(f"storage slot IDs are not contiguous: {ids}")
    locations: dict[int, tuple[ArenaKind, int]] = {}
    sizes = {ArenaKind.ACTIVATION: 0, ArenaKind.OUTPUT: 0}
    for slot in slots:
        if (
            isinstance(slot.bytes, bool)
            or not isinstance(slot.bytes, int)
            or slot.bytes <= 0
        ):
            raise ArtifactBuildError(f"storage slot {slot.id} has invalid byte size")
        if getattr(slot, "device_index", None) != 0 or getattr(slot, "scope", None) != "global":
            raise ArtifactBuildError(
                f"storage slot {slot.id} must use device 0 global scope"
            )
        kind = ArenaKind.OUTPUT if bool(slot.escapes) else ArenaKind.ACTIVATION
        offset = _align_up(sizes[kind], ARENA_ALIGNMENT)
        locations[slot.id] = (kind, offset)
        sizes[kind] = offset + slot.bytes
    return locations, sizes


def _assemble_plan(
    compiled: CompiledModel,
    constants: PackedConstants,
    inputs: _PackedTensorFile,
) -> tuple[StaticPlan, tuple[dict[str, object], ...], tuple[dict[str, object], ...]]:
    logical = compiled.logical_plan
    tensors = _logical_tensors(logical)
    constant_by_id = {row.tensor_id: row for row in constants.placements}
    input_by_id = {row.tensor_id: row for row in inputs.placements}
    storage_locations, storage_sizes = _storage_layout(logical)

    arena_sizes: dict[ArenaKind, int] = {}
    if constants.data:
        arena_sizes[ArenaKind.CONSTANT] = len(constants.data)
    if inputs.data:
        arena_sizes[ArenaKind.INPUT] = len(inputs.data)
    for kind in (ArenaKind.ACTIVATION, ArenaKind.OUTPUT):
        if storage_sizes[kind]:
            arena_sizes[kind] = storage_sizes[kind]
    ordered_kinds = tuple(kind for kind in ArenaKind if kind in arena_sizes)
    arena_id = {kind: index for index, kind in enumerate(ordered_kinds)}
    arenas = tuple(
        ArenaRecord(index, kind, arena_sizes[kind], ARENA_ALIGNMENT)
        for index, kind in enumerate(ordered_kinds)
    )

    resolving: set[int] = set()
    locations: dict[int, tuple[ArenaKind, int]] = {}

    def locate(tensor_id: int) -> tuple[ArenaKind, int]:
        if tensor_id in locations:
            return locations[tensor_id]
        if tensor_id in resolving:
            raise ArtifactBuildError(f"tensor alias cycle at {tensor_id}")
        resolving.add(tensor_id)
        tensor = tensors[tensor_id]
        if tensor.kind == "alias":
            base_id = getattr(tensor, "alias_of", None)
            if (
                isinstance(base_id, bool)
                or not isinstance(base_id, int)
                or base_id < 0
                or base_id >= len(tensors)
            ):
                raise ArtifactBuildError(f"alias tensor {tensor_id} has invalid base {base_id}")
            kind, base_origin = locate(base_id)
            base_tensor = tensors[base_id]
            if base_tensor.kind in ("input", "constant"):
                base_offset = base_origin - int(getattr(base_tensor, "offset", 0))
            else:
                slot_id = getattr(base_tensor, "storage_slot_id", None)
                if slot_id not in storage_locations:
                    raise ArtifactBuildError(
                        f"alias tensor {tensor_id} base has no storage slot"
                    )
                base_offset = storage_locations[slot_id][1]
            location = (kind, base_offset + int(tensor.offset))
        elif tensor.kind == "constant":
            placement = constant_by_id.get(tensor_id)
            if placement is None:
                raise ArtifactBuildError(f"constant tensor {tensor_id} was not packed")
            location = (ArenaKind.CONSTANT, placement.offset + int(tensor.offset))
        elif tensor.kind == "input":
            placement = input_by_id.get(tensor_id)
            if placement is None:
                raise ArtifactBuildError(f"input tensor {tensor_id} was not packed")
            location = (ArenaKind.INPUT, placement.offset + int(tensor.offset))
        elif tensor.kind in ("workspace", "output"):
            slot_id = getattr(tensor, "storage_slot_id", None)
            if slot_id not in storage_locations:
                raise ArtifactBuildError(f"tensor {tensor_id} has no valid storage slot")
            kind, slot_offset = storage_locations[slot_id]
            location = (kind, slot_offset + int(tensor.offset))
        else:
            raise ArtifactBuildError(
                f"tensor {tensor_id} has unsupported kind {tensor.kind!r}"
            )
        resolving.remove(tensor_id)
        locations[tensor_id] = location
        return location

    records: list[TensorRecord] = []
    tensor_manifest: list[dict[str, object]] = []
    for tensor in tensors:
        kind, offset = locate(tensor.id)
        size = _tensor_bytes(tuple(tensor.shape), str(tensor.dtype))
        record = TensorRecord(tensor.id, arena_id[kind], offset, size)
        records.append(record)
        row: dict[str, object] = {
            "arena_id": record.arena_id,
            "bytes": record.bytes,
            "dtype": str(tensor.dtype),
            "id": tensor.id,
            "kind": str(tensor.kind),
            "name": str(tensor.name),
            "offset": record.offset,
            "shape": list(tensor.shape),
        }
        if getattr(tensor, "parameter_index", None) is not None:
            row["parameter_index"] = tensor.parameter_index
        if getattr(tensor, "alias_of", None) is not None:
            row["alias_of"] = tensor.alias_of
        tensor_manifest.append(row)

    plan = StaticPlan(
        arenas=arenas,
        tensors=tuple(records),
        kernels=tuple(compiled.kernels),
        arguments=tuple(compiled.arguments),
    )
    encode_plan(plan)
    arena_manifest = tuple(
        {
            "alignment": arena.alignment,
            "bytes": arena.bytes,
            "id": arena.id,
            "kind": arena.kind.name.lower(),
        }
        for arena in arenas
    )
    return plan, tuple(tensor_manifest), arena_manifest


def _validate_compiled_model(compiled: CompiledModel) -> None:
    if not isinstance(compiled, CompiledModel):
        raise ArtifactBuildError(
            f"compiler returned {type(compiled).__name__}, expected CompiledModel"
        )
    if not compiled.kernels:
        raise ArtifactBuildError("compiled model has no kernel instances")
    kernel_ids = tuple(kernel.id for kernel in compiled.kernels)
    if kernel_ids != tuple(range(len(kernel_ids))):
        raise ArtifactBuildError(f"compiled kernel IDs are not contiguous: {kernel_ids}")
    if any(kernel.module_id != 0 for kernel in compiled.kernels):
        raise ArtifactBuildError("all kernel instances must refer to module 0")
    expected = tuple(compiled.expected_symbols)
    if (
        not expected
        or len(expected) != len(set(expected))
        or any(not isinstance(symbol, str) or not symbol for symbol in expected)
    ):
        raise ArtifactBuildError("expected cubin symbols must be unique non-empty strings")
    actual = tuple(sorted({kernel.symbol for kernel in compiled.kernels}))
    if actual != tuple(sorted(expected)):
        raise ArtifactBuildError(
            f"kernel symbols {actual} do not match cubin symbols {tuple(sorted(expected))}"
        )
    try:
        json.dumps(compiled.compiler, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ArtifactBuildError(f"compiler identity is not canonical JSON: {error}") from error


def _canonical_json(document: Mapping[str, object]) -> bytes:
    try:
        return (
            json.dumps(
                document,
                allow_nan=False,
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
                separators=(",", ": "),
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ArtifactBuildError(f"manifest is not canonical JSON: {error}") from error


def _file_record(payload: bytes) -> dict[str, object]:
    return {"bytes": len(payload), "sha256": _sha256(payload)}


def _manifest(
    *,
    metadata: BuildMetadata,
    onnx_sha256: str,
    compiled: CompiledModel,
    plan: StaticPlan,
    plan_bytes: bytes,
    constants: PackedConstants,
    inputs: _PackedTensorFile,
    outputs: _PackedTensorFile,
    tensor_manifest: tuple[dict[str, object], ...],
    arena_manifest: tuple[dict[str, object], ...],
) -> dict[str, object]:
    payloads = {
        "constants.bin": constants.data,
        "modules/module-000.cubin": compiled.cubin,
        "plan.bin": plan_bytes,
        "reference/input.bin": inputs.data,
        "reference/output.bin": outputs.data,
    }
    constants_manifest = [
        {
            "bytes": row.bytes,
            "offset": row.offset,
            "parameter_index": row.parameter_index,
            "sha256": row.sha256,
            "source": row.source,
            "tensor_id": row.tensor_id,
        }
        for row in constants.placements
    ]
    input_manifest = [
        {
            "bytes": row.bytes,
            "offset": row.offset,
            "parameter_index": row.parameter_index,
            "sha256": row.sha256,
            "tensor_id": row.tensor_id,
        }
        for row in inputs.placements
    ]
    output_manifest = [
        {
            "bytes": row.bytes,
            "file_offset": row.offset,
            "sha256": row.sha256,
            "tensor_id": row.tensor_id,
        }
        for row in outputs.placements
    ]
    tensor_by_id = {int(row["id"]): row for row in tensor_manifest}

    def named_contract(rows: tuple[_FilePlacement, ...]) -> list[dict[str, object]]:
        result: list[dict[str, object]] = []
        for row in rows:
            tensor = tensor_by_id[row.tensor_id]
            result.append(
                {
                    "dtype": tensor["dtype"],
                    "name": row.name,
                    "shape": tensor["shape"],
                    "tensor_id": row.tensor_id,
                }
            )
        return result

    return {
        "arenas": list(arena_manifest),
        "builder": {"commit": metadata.builder_commit},
        "compiler": dict(compiled.compiler),
        "constants": constants_manifest,
        "correctness": {"atol": float(metadata.atol), "rtol": float(metadata.rtol)},
        "files": {path: _file_record(payload) for path, payload in sorted(payloads.items())},
        "inputs": input_manifest,
        "kernel_count": len(plan.kernels),
        "model": {
            "architecture": metadata.architecture,
            "batch": metadata.batch,
            "checkpoint_sha256": metadata.checkpoint_sha256,
            "dtype": metadata.dtype,
            "evaluation_mode": metadata.evaluation_mode,
            "id": metadata.model_id,
            "implementation": dict(metadata.implementation),
            "inputs": named_contract(inputs.placements),
            "input_shape": list(metadata.input_shape),
            "layout": metadata.layout,
            "onnx_sha256": onnx_sha256,
            "outputs": named_contract(outputs.placements),
            "weights_sha256": metadata.weights_sha256,
        },
        "modules": [
            {
                "id": 0,
                "path": "modules/module-000.cubin",
                "symbols": sorted(compiled.expected_symbols),
            }
        ],
        "outputs": output_manifest,
        "plan_schema_version": PLAN_SCHEMA_VERSION,
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "target": metadata.target,
        "tensors": list(tensor_manifest),
    }


def _write_file_sync(path: Path, payload: bytes) -> None:
    try:
        with path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as error:
        raise ArtifactBuildError(f"could not write {path}: {error}") from error


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as error:
        raise ArtifactBuildError(f"could not fsync directory {path}: {error}") from error


def _rename_exchange(left: Path, right: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise ArtifactBuildError("atomic artifact replacement requires renameat2")
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    result = renameat2(
        _AT_FDCWD,
        os.fsencode(left),
        _AT_FDCWD,
        os.fsencode(right),
        _RENAME_EXCHANGE,
    )
    if result != 0:
        error_number = ctypes.get_errno()
        raise ArtifactBuildError(
            f"atomic artifact replacement failed: {os.strerror(error_number)}"
        )


def _archive_old_manifest(
    destination: Path,
    manifest_bytes: bytes,
    evidence_dir: Path,
) -> Path:
    archive_dir = evidence_dir / "artifact-manifests"
    try:
        archive_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ArtifactBuildError(f"could not create evidence directory {archive_dir}: {error}") from error
    archive = archive_dir / f"{destination.name}-{_sha256(manifest_bytes)}.json"
    if archive.exists():
        try:
            if archive.read_bytes() != manifest_bytes:
                raise ArtifactBuildError(f"manifest archive collision at {archive}")
        except OSError as error:
            raise ArtifactBuildError(f"could not verify manifest archive {archive}: {error}") from error
    else:
        _write_file_sync(archive, manifest_bytes)
        _fsync_directory(archive_dir)
        _fsync_directory(archive_dir.parent)
    return archive


def _remove_owned_transaction(path: Path, destination: Path) -> None:
    expected = destination.with_name(f"{destination.name}.tmp.{os.getpid()}")
    if path != expected:
        raise ArtifactBuildError(f"refusing to remove unexpected transaction path {path}")
    if path.exists():
        shutil.rmtree(path)


def build_artifact(
    onnx_path: Path | str,
    destination: Path | str,
    *,
    metadata: BuildMetadata,
    inputs: Sequence[TensorPayload],
    reference_outputs: Sequence[TensorPayload],
    compiler: Compiler | None = None,
    replace: bool = False,
    evidence_dir: Path | str | None = None,
) -> BuildResult:
    """Compile, validate, fsync, and atomically publish one immutable artifact."""

    source = Path(onnx_path)
    target = Path(destination)
    if not isinstance(metadata, BuildMetadata):
        raise ArtifactBuildError("metadata must be BuildMetadata")
    if not source.is_file() or source.is_symlink():
        raise ArtifactBuildError(f"ONNX source is not a regular file: {source}")
    input_payloads = tuple(inputs)
    output_payloads = tuple(reference_outputs)
    if not input_payloads or any(not isinstance(item, TensorPayload) for item in input_payloads):
        raise ArtifactBuildError("inputs must contain TensorPayload records")
    if not output_payloads or any(
        not isinstance(item, TensorPayload) for item in output_payloads
    ):
        raise ArtifactBuildError("reference_outputs must contain TensorPayload records")
    if input_payloads[0].shape != metadata.input_shape:
        raise ArtifactBuildError(
            f"metadata input_shape {metadata.input_shape} differs from first input "
            f"shape {input_payloads[0].shape}"
        )
    if isinstance(replace, int) and not isinstance(replace, bool):
        raise ArtifactBuildError("replace must be boolean")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ArtifactBuildError(f"could not create artifact parent {target.parent}: {error}") from error

    old_manifest_bytes: bytes | None = None
    if target.exists():
        if not replace:
            raise ArtifactBuildError(f"artifact already exists: {target}")
        if evidence_dir is None:
            raise ArtifactBuildError("replace requires evidence_dir for the old manifest")
        validate_artifact(target)
        try:
            old_manifest_bytes = (target / "manifest.json").read_bytes()
        except OSError as error:
            raise ArtifactBuildError(f"could not read old manifest: {error}") from error
    elif replace:
        raise ArtifactBuildError(f"cannot replace missing artifact: {target}")

    compile_model = compiler or _compile_onnx
    compiled = compile_model(source, metadata, input_payloads)
    _validate_compiled_model(compiled)
    logical_tensors = _logical_tensors(compiled.logical_plan)
    input_rows = sorted(
        (tensor for tensor in logical_tensors if tensor.kind == "input"),
        key=lambda tensor: tensor.parameter_index,
    )
    input_indices = [tensor.parameter_index for tensor in input_rows]
    if input_indices != list(range(len(input_rows))):
        raise ArtifactBuildError(
            f"input parameter_index values must be contiguous from zero: {input_indices}"
        )
    constants = pack_constants(compiled.logical_plan, compiled.detached_parameters)
    packed_inputs = _pack_tensor_file(input_rows, input_payloads, "input")
    try:
        output_ids = tuple(compiled.logical_plan.output_ids)
        output_rows = tuple(logical_tensors[tensor_id] for tensor_id in output_ids)
    except (AttributeError, IndexError, TypeError) as error:
        raise ArtifactBuildError("logical plan has invalid output IDs") from error
    packed_outputs = _pack_tensor_file(output_rows, output_payloads, "reference output")
    plan, tensor_manifest, arena_manifest = _assemble_plan(
        compiled, constants, packed_inputs
    )
    plan_bytes = encode_plan(plan)
    manifest = _manifest(
        metadata=metadata,
        onnx_sha256=_sha256_file(source),
        compiled=compiled,
        plan=plan,
        plan_bytes=plan_bytes,
        constants=constants,
        inputs=packed_inputs,
        outputs=packed_outputs,
        tensor_manifest=tensor_manifest,
        arena_manifest=arena_manifest,
    )
    payloads = {
        "constants.bin": constants.data,
        "manifest.json": _canonical_json(manifest),
        "modules/module-000.cubin": compiled.cubin,
        "plan.bin": plan_bytes,
        "reference/input.bin": packed_inputs.data,
        "reference/output.bin": packed_outputs.data,
    }

    transaction = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    if transaction.exists():
        raise ArtifactBuildError(f"artifact transaction already exists: {transaction}")
    archived: Path | None = None
    published = False
    try:
        transaction.mkdir(mode=0o755)
        (transaction / "modules").mkdir(mode=0o755)
        (transaction / "reference").mkdir(mode=0o755)
        for relative, payload in sorted(payloads.items()):
            _write_file_sync(transaction / relative, payload)
        _fsync_directory(transaction / "modules")
        _fsync_directory(transaction / "reference")
        _fsync_directory(transaction)
        validate_artifact(transaction)
        if old_manifest_bytes is not None:
            assert evidence_dir is not None
            archived = _archive_old_manifest(
                target, old_manifest_bytes, Path(evidence_dir)
            )
            _rename_exchange(transaction, target)
            published = True
            _fsync_directory(target.parent)
            _remove_owned_transaction(transaction, target)
            _fsync_directory(target.parent)
        else:
            try:
                os.rename(transaction, target)
            except OSError as error:
                raise ArtifactBuildError(f"atomic artifact publish failed: {error}") from error
            published = True
            _fsync_directory(target.parent)
    except BaseException:
        if transaction.exists():
            _remove_owned_transaction(transaction, target)
        raise
    if not published:
        raise ArtifactBuildError("artifact transaction did not publish")
    validated = validate_artifact(target)
    return BuildResult(target, target / "manifest.json", validated, archived)


def _json_no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _validation_failure(path: str, detail: str, error: BaseException | None = None):
    failure = ArtifactValidationError(path, detail)
    if error is None:
        raise failure
    raise failure from error


def _artifact_entries(root: Path) -> set[str]:
    files: set[str] = set()
    expected_directories = {"modules", "reference"}
    try:
        for directory, directory_names, file_names in os.walk(root, followlinks=False):
            base = Path(directory)
            for name in directory_names:
                path = base / name
                relative = path.relative_to(root).as_posix()
                if path.is_symlink():
                    _validation_failure(relative, "symlinks are forbidden")
                if relative not in expected_directories:
                    _validation_failure(relative, "unlisted directory")
            for name in file_names:
                path = base / name
                relative = path.relative_to(root).as_posix()
                if path.is_symlink() or not path.is_file():
                    _validation_failure(relative, "not a regular file")
                files.add(relative)
    except OSError as error:
        _validation_failure("manifest.json", f"could not enumerate artifact: {error}", error)
    return files


def _manifest_list(document: Mapping[str, object], key: str) -> list[object]:
    value = document.get(key)
    if not isinstance(value, list):
        _validation_failure("manifest.json", f"{key} must be a list")
    return value


def _validate_tensor_slices(
    root: Path,
    relative: str,
    rows: list[object],
    *,
    offset_key: str,
) -> None:
    payload = (root / relative).read_bytes()
    previous_end = 0
    for index, value in enumerate(rows):
        if not isinstance(value, dict):
            _validation_failure("manifest.json", f"{relative} tensor {index} is not an object")
        offset = value.get(offset_key)
        size = value.get("bytes")
        digest = value.get("sha256")
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or offset < 0
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size <= 0
        ):
            _validation_failure("manifest.json", f"{relative} tensor {index} has invalid bounds")
        if offset % ARENA_ALIGNMENT or offset < previous_end or offset + size > len(payload):
            _validation_failure(relative, f"tensor {index} has invalid aligned range")
        try:
            expected = _require_sha256(digest, f"{relative} tensor {index} sha256")
        except ArtifactBuildError as error:
            _validation_failure("manifest.json", str(error), error)
        if _sha256(payload[offset : offset + size]) != expected:
            _validation_failure(relative, f"tensor {index} SHA-256 mismatch")
        previous_end = offset + size


def validate_artifact(path: Path | str) -> dict[str, object]:
    """Validate exact contents, all hashes, plan semantics, and tensor slices."""

    root = Path(path)
    if not root.is_dir() or root.is_symlink():
        _validation_failure("manifest.json", f"artifact is not a regular directory: {root}")
    entries = _artifact_entries(root)
    extras = sorted(entries - EXPECTED_ARTIFACT_FILES)
    if extras:
        _validation_failure(extras[0], "file is not listed by the artifact contract")
    missing = sorted(EXPECTED_ARTIFACT_FILES - entries)
    if missing:
        _validation_failure(missing[0], "required artifact file is missing")

    manifest_path = root / "manifest.json"
    try:
        manifest_bytes = manifest_path.read_bytes()
        if len(manifest_bytes) > _MAX_MANIFEST_BYTES:
            _validation_failure("manifest.json", "manifest exceeds the safety limit")
        document = json.loads(
            manifest_bytes.decode("utf-8"), object_pairs_hook=_json_no_duplicates
        )
    except ArtifactValidationError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        _validation_failure("manifest.json", f"invalid JSON: {error}", error)
    if not isinstance(document, dict):
        _validation_failure("manifest.json", "manifest must be a JSON object")
    try:
        canonical = _canonical_json(document)
    except ArtifactBuildError as error:
        _validation_failure("manifest.json", str(error), error)
    if canonical != manifest_bytes:
        _validation_failure("manifest.json", "manifest JSON is not canonical")
    if document.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        _validation_failure("manifest.json", "unsupported artifact schema version")
    if document.get("plan_schema_version") != PLAN_SCHEMA_VERSION:
        _validation_failure("manifest.json", "unsupported plan schema version")

    file_rows = document.get("files")
    expected_payloads = EXPECTED_ARTIFACT_FILES - {"manifest.json"}
    if not isinstance(file_rows, dict) or set(file_rows) != expected_payloads:
        _validation_failure("manifest.json", "files table does not match artifact contract")
    for relative in sorted(expected_payloads):
        record = file_rows[relative]
        if not isinstance(record, dict) or set(record) != {"bytes", "sha256"}:
            _validation_failure("manifest.json", f"invalid file record for {relative}")
        expected_bytes = record["bytes"]
        try:
            expected_hash = _require_sha256(record["sha256"], f"{relative} sha256")
        except ArtifactBuildError as error:
            _validation_failure("manifest.json", str(error), error)
        try:
            actual_bytes = (root / relative).stat().st_size
            actual_hash = _sha256_file(root / relative)
        except (OSError, ArtifactBuildError) as error:
            _validation_failure(relative, f"could not read file: {error}", error)
        if (
            isinstance(expected_bytes, bool)
            or not isinstance(expected_bytes, int)
            or expected_bytes < 0
            or expected_bytes != actual_bytes
        ):
            _validation_failure(relative, "file size mismatch")
        if expected_hash != actual_hash:
            _validation_failure(relative, "file SHA-256 mismatch")

    try:
        plan = decode_plan((root / "plan.bin").read_bytes())
    except (OSError, PlanError) as error:
        _validation_failure("plan.bin", f"invalid static plan: {error}", error)
    if document.get("kernel_count") != len(plan.kernels):
        _validation_failure("manifest.json", "kernel count does not match plan")

    arenas = _manifest_list(document, "arenas")
    if len(arenas) != len(plan.arenas):
        _validation_failure("manifest.json", "arena count does not match plan")
    for index, (raw, arena) in enumerate(zip(arenas, plan.arenas, strict=True)):
        expected = {
            "alignment": arena.alignment,
            "bytes": arena.bytes,
            "id": arena.id,
            "kind": arena.kind.name.lower(),
        }
        if raw != expected:
            _validation_failure("manifest.json", f"arena {index} does not match plan")

    tensors = _manifest_list(document, "tensors")
    if len(tensors) != len(plan.tensors):
        _validation_failure("manifest.json", "tensor count does not match plan")
    for index, (raw, tensor) in enumerate(zip(tensors, plan.tensors, strict=True)):
        if not isinstance(raw, dict):
            _validation_failure("manifest.json", f"tensor {index} is not an object")
        for key, expected in (
            ("id", tensor.id),
            ("arena_id", tensor.arena_id),
            ("offset", tensor.offset),
            ("bytes", tensor.bytes),
        ):
            if raw.get(key) != expected:
                _validation_failure(
                    "manifest.json", f"tensor {index} {key} does not match plan"
                )

    constants = _manifest_list(document, "constants")
    inputs = _manifest_list(document, "inputs")
    outputs = _manifest_list(document, "outputs")
    if not constants:
        _validation_failure("manifest.json", "constants table must not be empty")
    if not inputs:
        _validation_failure("manifest.json", "inputs table must not be empty")
    if not outputs:
        _validation_failure("manifest.json", "outputs table must not be empty")
    _validate_tensor_slices(root, "constants.bin", constants, offset_key="offset")
    _validate_tensor_slices(root, "reference/input.bin", inputs, offset_key="offset")
    _validate_tensor_slices(
        root, "reference/output.bin", outputs, offset_key="file_offset"
    )
    constant_ids = [row.get("tensor_id") for row in constants if isinstance(row, dict)]
    input_ids = [row.get("tensor_id") for row in inputs if isinstance(row, dict)]
    output_ids = [row.get("tensor_id") for row in outputs if isinstance(row, dict)]
    tensor_kinds = {
        row.get("id"): row.get("kind")
        for row in tensors
        if isinstance(row, dict)
    }
    expected_constant_ids = {
        tensor_id for tensor_id, kind in tensor_kinds.items() if kind == "constant"
    }
    expected_input_ids = {
        tensor_id for tensor_id, kind in tensor_kinds.items() if kind == "input"
    }
    if set(constant_ids) != expected_constant_ids:
        _validation_failure("manifest.json", "constant tensor rows do not match tensor table")
    if set(input_ids) != expected_input_ids:
        _validation_failure("manifest.json", "input tensor rows do not match tensor table")
    if (
        len(set(constant_ids)) != len(constant_ids)
        or len(set(input_ids)) != len(input_ids)
        or len(set(output_ids)) != len(output_ids)
    ):
        _validation_failure("manifest.json", "constant or input tensor IDs are duplicated")
    for tensor_id in constant_ids + input_ids + output_ids:
        if isinstance(tensor_id, bool) or not isinstance(tensor_id, int) or not 0 <= tensor_id < len(plan.tensors):
            _validation_failure("manifest.json", f"invalid file tensor ID {tensor_id!r}")

    modules = _manifest_list(document, "modules")
    if len(modules) != 1 or not isinstance(modules[0], dict):
        _validation_failure("manifest.json", "manifest must describe exactly one module")
    module = modules[0]
    if module.get("id") != 0 or module.get("path") != "modules/module-000.cubin":
        _validation_failure("manifest.json", "module identity is invalid")
    symbols = module.get("symbols")
    kernel_symbols = sorted({kernel.symbol for kernel in plan.kernels})
    if symbols != kernel_symbols or any(kernel.module_id != 0 for kernel in plan.kernels):
        _validation_failure("manifest.json", "module symbols do not match plan kernels")

    model = document.get("model")
    if not isinstance(model, dict):
        _validation_failure("manifest.json", "model metadata is missing")
    architecture = model.get("architecture")
    named_inputs = model.get("inputs")
    named_outputs = model.get("outputs")
    if named_inputs is None or named_outputs is None:
        if (
            named_inputs is not None
            or named_outputs is not None
            or architecture in _NAMED_CONTRACT_REQUIRED_ARCHITECTURES
        ):
            _validation_failure(
                "manifest.json", "model named tensor metadata is incomplete"
            )
    else:
        for label, named_rows, file_table, expected_kind in (
            ("inputs", named_inputs, inputs, "input"),
            ("outputs", named_outputs, outputs, None),
        ):
            if not isinstance(named_rows, list) or len(named_rows) != len(file_table):
                _validation_failure(
                    "manifest.json", f"model {label} count differs from its slice table"
                )
            names: set[str] = set()
            for index, (named, file_row) in enumerate(
                zip(named_rows, file_table, strict=True)
            ):
                if (
                    not isinstance(named, dict)
                    or set(named) != {"dtype", "name", "shape", "tensor_id"}
                    or not isinstance(file_row, dict)
                ):
                    _validation_failure(
                        "manifest.json", f"model {label} row {index} is invalid"
                    )
                tensor_id = named.get("tensor_id")
                name = named.get("name")
                if (
                    isinstance(tensor_id, bool)
                    or not isinstance(tensor_id, int)
                    or not 0 <= tensor_id < len(tensors)
                    or file_row.get("tensor_id") != tensor_id
                    or not isinstance(name, str)
                    or not name
                    or "\0" in name
                    or name in names
                ):
                    _validation_failure(
                        "manifest.json", f"model {label} row {index} identity differs"
                    )
                names.add(name)
                tensor = tensors[tensor_id]
                if (
                    not isinstance(tensor, dict)
                    or tensor.get("dtype") != named.get("dtype")
                    or tensor.get("shape") != named.get("shape")
                    or (
                        expected_kind is not None
                        and (
                            tensor.get("kind") != expected_kind
                            or tensor.get("name") != name
                        )
                    )
                ):
                    _validation_failure(
                        "manifest.json",
                        f"model {label} row {index} differs from tensor {tensor_id}",
                    )
    implementation = model.get("implementation")
    if implementation is not None:
        if not isinstance(implementation, dict):
            _validation_failure("manifest.json", "model implementation is not an object")
        try:
            json.dumps(implementation, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            _validation_failure(
                "manifest.json", f"model implementation is invalid: {error}", error
            )
    if architecture in _NAMED_CONTRACT_REQUIRED_ARCHITECTURES and not implementation:
        _validation_failure(
            "manifest.json", "model implementation provenance is missing"
        )
    for key in ("checkpoint_sha256", "onnx_sha256", "weights_sha256"):
        try:
            _require_sha256(model.get(key), f"model {key}")
        except ArtifactBuildError as error:
            _validation_failure("manifest.json", str(error), error)
    return document


def _compile_onnx(
    onnx_path: Path,
    metadata: BuildMetadata,
    inputs: tuple[TensorPayload, ...],
    *,
    schedule_bundle: Any | None = None,
) -> CompiledModel:
    """Run the approved ONNX -> Relax/TIR -> CUDA pipeline lazily."""

    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise ArtifactBuildError(
            "real TVM compilation requires PYTHONDONTWRITEBYTECODE=1"
        )
    try:
        import onnx
        import tvm
        from tvm import relax
        from tvm.relax.frontend import onnx as relax_onnx

        from .cubin import export_device_cubin, nvcc_identity
        from .relax_plan import extract_relax_plan, lower_for_static_plan
        from .schedule_bundle import (
            apply_schedule_bundle,
            validate_schedule_bundle_identity,
        )
        from .tir_launch import extract_launches
    except ImportError as error:
        raise ArtifactBuildError(f"ONNX/TVM compiler imports failed: {error}") from error
    try:
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)
    except (OSError, ValueError, onnx.checker.ValidationError) as error:
        raise ArtifactBuildError(f"invalid ONNX source {onnx_path}: {error}") from error
    initializer_names = {value.name for value in model.graph.initializer}
    input_names = [value.name for value in model.graph.input if value.name not in initializer_names]
    if len(input_names) != len(inputs):
        raise ArtifactBuildError(
            f"ONNX inputs {len(input_names)} do not match payloads {len(inputs)}"
        )
    shape_dict = {
        name: list(payload.shape)
        for name, payload in zip(input_names, inputs, strict=True)
    }
    dtype_dict = {
        name: payload.dtype
        for name, payload in zip(input_names, inputs, strict=True)
    }
    try:
        if schedule_bundle is not None:
            validate_schedule_bundle_identity(
                schedule_bundle,
                metadata,
                onnx_sha256=_sha256_file(onnx_path),
            )
        imported = _import_static_onnx(
            relax_onnx,
            model,
            shape_dict=shape_dict,
            dtype_dict=dtype_dict,
        )
        detached, parameter_map = relax.frontend.detach_params(imported)
        if set(parameter_map) != {"main"}:
            raise ArtifactBuildError(
                f"detached parameter functions must be exactly main, found {sorted(parameter_map)}"
            )
        if (
            schedule_bundle is not None
            and len(parameter_map["main"])
            != schedule_bundle.model["detached_parameter_count"]
        ):
            raise ArtifactBuildError(
                "formal detached parameter count differs from schedule bundle: "
                f"expected {schedule_bundle.model['detached_parameter_count']}, "
                f"found {len(parameter_map['main'])}"
            )
        target = tvm.target.Target(metadata.target, host="llvm")
        fusetir_transform = None
        if schedule_bundle is not None:
            fusetir_transform = lambda module: apply_schedule_bundle(
                module, schedule_bundle
            )
        lowered = lower_for_static_plan(
            detached,
            target,
            fusetir_transform=fusetir_transform,
        )
        logical_plan = extract_relax_plan(lowered, input_count=len(inputs))
        launches = extract_launches(lowered, logical_plan, target, module_id=0)
    except ArtifactBuildError:
        raise
    except (tvm.TVMError, RuntimeError, TypeError, ValueError) as error:
        raise ArtifactBuildError(f"static ONNX lowering failed: {error}") from error
    if not launches.templates:
        raise ArtifactBuildError("static ONNX lowering produced no launch templates")
    functions: dict[Any, Any] = {}
    names: set[str] = set()
    module_attrs = None
    for template in launches.templates:
        device_module = template.device_module
        if module_attrs is None:
            module_attrs = device_module.attrs
        elif str(module_attrs) != str(device_module.attrs):
            raise ArtifactBuildError("device template module attributes differ")
        for global_var, function in device_module.functions_items():
            if global_var.name_hint in names:
                raise ArtifactBuildError(
                    f"duplicate device symbol {global_var.name_hint!r}"
                )
            names.add(global_var.name_hint)
            functions[global_var] = function
    merged_device_module = tvm.IRModule(functions, attrs=module_attrs)
    expected_symbols = tuple(sorted(template.device_symbol for template in launches.templates))
    device_target = target.kind.name + " -arch=" + str(target.attrs["arch"])
    cubin = export_device_cubin(
        merged_device_module,
        device_target,
        expected_symbols,
    )
    compiler_identity: dict[str, object] = {
        "cuda": nvcc_identity(device_target),
        "lowering": {
            "planned_ir_sha256": _sha256(lowered.planned_json.encode("utf-8")),
            "pre_call_rewrite_ir_sha256": _sha256(
                lowered.pre_call_rewrite_json.encode("utf-8")
            ),
        },
        "onnx_opset": 17,
        "target": str(target),
        "tvm_version": str(tvm.__version__),
    }
    if schedule_bundle is not None:
        compiler_identity["schedule_bundle"] = {
            "entry_count": len(schedule_bundle.entries),
            "manifest_sha256": schedule_bundle.manifest_sha256,
            "model_id": schedule_bundle.model["id"],
            "schedule_set_sha256": schedule_bundle.schedule_set_sha256,
            "symbols": [entry.symbol for entry in schedule_bundle.entries],
        }
    return CompiledModel(
        logical_plan=logical_plan,
        kernels=launches.instances,
        arguments=launches.arguments,
        cubin=cubin,
        detached_parameters=tuple(parameter_map["main"]),
        expected_symbols=expected_symbols,
        compiler=compiler_identity,
    )


def _import_static_onnx(
    relax_onnx: Any,
    model: Any,
    *,
    shape_dict: Mapping[str, list[int]],
    dtype_dict: Mapping[str, str],
) -> Any:
    """Import fixed-shape ONNX while repairing one upstream scalar-value bug."""

    frontend = getattr(relax_onnx, "onnx_frontend", None)
    binary_base = getattr(frontend, "BinaryBase", None)
    if binary_base is None:
        return relax_onnx.from_onnx(
            model,
            shape_dict=shape_dict,
            dtype_dict=dtype_dict,
            opset=17,
            keep_params_in_input=True,
        )

    original = binary_base.base_impl

    @classmethod
    def scalar_safe_binary(cls: Any, bb: Any, inputs: Any, attr: Any, params: Any) -> Any:
        import numpy as np
        from tvm import relax

        if cls.__name__ in {"Add", "Sub", "Mul", "Div"} and any(
            isinstance(value, relax.PrimValue) for value in inputs
        ):
            values = []
            for value in inputs:
                if isinstance(value, relax.PrimValue):
                    values.append(value.value.value)
                elif isinstance(value, relax.Constant):
                    array = np.asarray(value.data.numpy())
                    if array.size != 1:
                        raise ArtifactBuildError(
                            "static ONNX shape arithmetic requires scalar constants; "
                            f"found shape={tuple(array.shape)}"
                        )
                    values.append(array.reshape(()).item())
                else:
                    return original.__func__(cls, bb, inputs, attr, params)
            return relax.PrimValue(_static_binary_scalar_result(cls.__name__, values))
        return original.__func__(cls, bb, inputs, attr, params)

    binary_base.base_impl = scalar_safe_binary
    try:
        return relax_onnx.from_onnx(
            model,
            shape_dict=shape_dict,
            dtype_dict=dtype_dict,
            opset=17,
            keep_params_in_input=True,
        )
    finally:
        binary_base.base_impl = original


def _tensor_payload_from_torch(tensor: Any, *, name: str = "") -> TensorPayload:
    array = tensor.detach().cpu().contiguous().numpy()
    return TensorPayload(
        tuple(int(value) for value in array.shape),
        str(array.dtype),
        array.tobytes(order="C"),
        name,
    )


def build_catalog_artifact(
    model_id: str,
    destination: Path | str,
    *,
    catalog_path: Path | str,
    builder_commit: str,
    target: str = "cuda -arch=sm_70",
    schedule_bundle: Path | str | None = None,
    replace: bool = False,
    evidence_dir: Path | str | None = None,
) -> BuildResult:
    """Materialize the approved deterministic PyTorch catalog model and build it."""

    from .catalog import load_catalog, state_dict_sha256
    from .models import (
        export_model,
        invoke_and_normalize,
        materialize_workload,
        model_implementation_contract,
    )
    from .schedule_bundle import ScheduleBundleError, load_schedule_bundle

    spec = load_catalog(catalog_path).model(model_id)
    loaded_schedule_bundle = None
    if schedule_bundle is not None:
        try:
            loaded_schedule_bundle = load_schedule_bundle(
                schedule_bundle,
                model_id=spec.id,
            )
        except ScheduleBundleError as error:
            raise ArtifactBuildError(f"invalid schedule bundle: {error}") from error
    try:
        import torch
    except ImportError as error:
        raise ArtifactBuildError(f"PyTorch is required to build catalog models: {error}") from error
    workload = materialize_workload(spec)
    model = workload.model
    weights_hash = state_dict_sha256(model)
    with torch.inference_mode():
        normalized_outputs = invoke_and_normalize(workload)
    input_payloads = tuple(
        _tensor_payload_from_torch(tensor, name=name)
        for name, tensor in workload.inputs
    )
    output_payloads = tuple(
        _tensor_payload_from_torch(tensor, name=name)
        for name, tensor in normalized_outputs
    )
    metadata = BuildMetadata(
        model_id=spec.id,
        architecture=spec.architecture,
        batch=spec.batch,
        input_shape=spec.input_shape,
        dtype=spec.dtype,
        checkpoint_sha256=weights_hash,
        weights_sha256=weights_hash,
        builder_commit=builder_commit,
        implementation=model_implementation_contract(spec, model=model),
        target=target,
        layout=(
            "BATCH_SEQUENCE"
            if spec.architecture in {"bert_base_qa", "distilbert_qa", "roberta_base_qa"}
            else "NCHW"
        ),
    )
    with tempfile.TemporaryDirectory(prefix=f"costm-{spec.id}-onnx-") as temporary:
        onnx_path = Path(temporary) / f"{spec.id}.onnx"
        try:
            torch.onnx.export(
                export_model(model, spec),
                workload.input_values(),
                onnx_path,
                export_params=True,
                input_names=[tensor.name for tensor in spec.inputs],
                output_names=[tensor.name for tensor in spec.outputs],
                opset_version=17,
                do_constant_folding=True,
            )
        except (RuntimeError, TypeError, ValueError) as error:
            raise ArtifactBuildError(f"ONNX export failed for {spec.id}: {error}") from error
        return build_artifact(
            onnx_path,
            destination,
            metadata=metadata,
            inputs=input_payloads,
            reference_outputs=output_payloads,
            compiler=(
                None
                if loaded_schedule_bundle is None
                else lambda source, build_metadata, build_inputs: _compile_onnx(
                    source,
                    build_metadata,
                    build_inputs,
                    schedule_bundle=loaded_schedule_bundle,
                )
            ),
            replace=replace,
            evidence_dir=evidence_dir,
        )


def repository_commit(root: Path | str | None = None) -> str:
    """Return the exact builder commit only for a clean repository worktree."""

    working = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=working,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ArtifactBuildError(f"could not resolve builder commit: {error}") from error
    commit = completed.stdout.strip()
    if completed.returncode != 0 or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ArtifactBuildError(
            f"could not resolve builder commit: {completed.stderr.strip()}"
        )
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=normal"],
            cwd=working,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ArtifactBuildError(f"could not verify clean builder worktree: {error}") from error
    if status.returncode != 0:
        raise ArtifactBuildError(
            f"could not verify clean builder worktree: {status.stderr.strip()}"
        )
    if status.stdout:
        raise ArtifactBuildError("artifact build requires a clean repository worktree")
    return commit


__all__ = [
    "ARENA_ALIGNMENT",
    "ARTIFACT_SCHEMA_VERSION",
    "EXPECTED_ARTIFACT_FILES",
    "ArtifactBuildError",
    "ArtifactValidationError",
    "BuildMetadata",
    "BuildResult",
    "CompiledModel",
    "ConstantPlacement",
    "PackedConstants",
    "TensorPayload",
    "build_artifact",
    "build_catalog_artifact",
    "pack_constants",
    "repository_commit",
    "validate_artifact",
]
