"""Validated model catalog and deterministic PyTorch model materialization."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from typing import Any


CATALOG_SCHEMA_VERSION = 2
LEGACY_CATALOG_SCHEMA_VERSION = 1
DEFAULT_CATALOG = (
    Path(__file__).resolve().parents[2] / "models/catalog.json"
)
_SUPPORTED_TENSOR_DTYPES = frozenset({"float32", "int64"})


class CatalogError(ValueError):
    """The static-model catalog is malformed or unsupported."""


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or "\0" in self.name:
            raise CatalogError("tensor name must be a non-empty string without NUL")
        if (
            not isinstance(self.shape, tuple)
            or not self.shape
            or any(
                isinstance(dimension, bool)
                or not isinstance(dimension, int)
                or dimension <= 0
                for dimension in self.shape
            )
        ):
            raise CatalogError(f"tensor {self.name} has an invalid shape")
        if self.dtype not in _SUPPORTED_TENSOR_DTYPES:
            raise CatalogError(
                f"tensor {self.name} has unsupported dtype {self.dtype!r}"
            )


@dataclass(frozen=True)
class ModelSpec:
    id: str
    architecture: str
    batch: int
    input_shape: tuple[int, ...]
    dtype: str
    seed: int
    inputs: tuple[TensorSpec, ...] = ()
    outputs: tuple[TensorSpec, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise CatalogError("model id must be a non-empty string")
        if not isinstance(self.architecture, str) or not self.architecture:
            raise CatalogError(f"model {self.id} architecture must be non-empty")
        if isinstance(self.batch, bool) or not isinstance(self.batch, int) or self.batch <= 0:
            raise CatalogError(f"model {self.id} batch must be positive")
        if self.dtype != "float32":
            raise CatalogError(f"model {self.id} parameter dtype must be float32")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise CatalogError(f"model {self.id} seed must be nonnegative")
        inputs = tuple(self.inputs) or (
            TensorSpec("input", tuple(self.input_shape), self.dtype),
        )
        outputs = tuple(self.outputs)
        if tuple(self.input_shape) != inputs[0].shape:
            raise CatalogError(
                f"model {self.id} compatibility input_shape differs from its first input"
            )
        for label, tensors in (("input", inputs), ("output", outputs)):
            if label == "input" and not tensors:
                raise CatalogError(f"model {self.id} must have at least one input")
            names = tuple(tensor.name for tensor in tensors)
            if len(set(names)) != len(names):
                raise CatalogError(f"model {self.id} has duplicate {label} tensor names")
            for tensor in tensors:
                if not isinstance(tensor, TensorSpec):
                    raise CatalogError(
                        f"model {self.id} {label} tensors must be TensorSpec records"
                    )
                if tensor.shape[0] != self.batch:
                    raise CatalogError(
                        f"model {self.id} batch {self.batch} differs from "
                        f"{label} {tensor.name} shape[0] {tensor.shape[0]}"
                    )
        object.__setattr__(self, "input_shape", inputs[0].shape)
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "outputs", outputs)


@dataclass(frozen=True)
class ModelCatalog:
    schema_version: int
    models: tuple[ModelSpec, ...]

    def model(self, model_id: str) -> ModelSpec:
        matches = tuple(model for model in self.models if model.id == model_id)
        if len(matches) != 1:
            raise CatalogError(f"catalog has no unique model {model_id!r}")
        return matches[0]


def _require_exact_keys(value: dict[str, object], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise CatalogError(f"{label} keys differ: missing={missing}, extra={extra}")


def _positive_integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CatalogError(f"{label} must be a positive integer")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise CatalogError(f"{label} must be a string")
    return value


def _tensor_spec(value: object, label: str) -> TensorSpec:
    if not isinstance(value, dict):
        raise CatalogError(f"{label} must be an object")
    _require_exact_keys(value, {"name", "shape", "dtype"}, label)
    shape = value["shape"]
    if not isinstance(shape, list):
        raise CatalogError(f"{label} shape must be a list")
    try:
        return TensorSpec(
            _string(value["name"], f"{label} name"),
            tuple(shape),
            _string(value["dtype"], f"{label} dtype"),
        )
    except (TypeError, ValueError) as error:
        if isinstance(error, CatalogError):
            raise
        raise CatalogError(f"{label} is invalid: {error}") from error


def _legacy_model(row: dict[str, object], index: int) -> ModelSpec:
    expected = {"id", "architecture", "batch", "input_shape", "dtype", "seed"}
    _require_exact_keys(row, expected, f"catalog model {index}")
    shape = row["input_shape"]
    if not isinstance(shape, list):
        raise CatalogError(f"catalog model {index} input_shape must be a list")
    batch = _positive_integer(row["batch"], f"catalog model {index} batch")
    return ModelSpec(
        id=_string(row["id"], f"catalog model {index} id"),
        architecture=_string(
            row["architecture"], f"catalog model {index} architecture"
        ),
        batch=batch,
        input_shape=tuple(shape),
        dtype=_string(row["dtype"], f"catalog model {index} dtype"),
        seed=row["seed"],
        inputs=(
            TensorSpec(
                "input",
                tuple(shape),
                _string(row["dtype"], f"catalog model {index} dtype"),
            ),
        ),
        outputs=(
            TensorSpec(
                "logits",
                (batch, 1000),
                _string(row["dtype"], f"catalog model {index} dtype"),
            ),
        ),
    )


def _named_model(row: dict[str, object], index: int) -> ModelSpec:
    expected = {"id", "architecture", "batch", "dtype", "seed", "inputs", "outputs"}
    _require_exact_keys(row, expected, f"catalog model {index}")
    raw_inputs = row["inputs"]
    raw_outputs = row["outputs"]
    if not isinstance(raw_inputs, list) or not raw_inputs:
        raise CatalogError(f"catalog model {index} inputs must be a non-empty list")
    if not isinstance(raw_outputs, list) or not raw_outputs:
        raise CatalogError(f"catalog model {index} outputs must be a non-empty list")
    inputs = tuple(
        _tensor_spec(value, f"catalog model {index} input {tensor_index}")
        for tensor_index, value in enumerate(raw_inputs)
    )
    outputs = tuple(
        _tensor_spec(value, f"catalog model {index} output {tensor_index}")
        for tensor_index, value in enumerate(raw_outputs)
    )
    return ModelSpec(
        id=_string(row["id"], f"catalog model {index} id"),
        architecture=_string(
            row["architecture"], f"catalog model {index} architecture"
        ),
        batch=_positive_integer(row["batch"], f"catalog model {index} batch"),
        input_shape=inputs[0].shape,
        dtype=_string(row["dtype"], f"catalog model {index} dtype"),
        seed=row["seed"],
        inputs=inputs,
        outputs=outputs,
    )


def load_catalog(path: Path | str = DEFAULT_CATALOG) -> ModelCatalog:
    """Load a versioned catalog without importing ML frameworks."""

    catalog_path = Path(path)
    try:
        raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CatalogError(f"could not read model catalog {catalog_path}: {error}") from error
    if not isinstance(raw, dict):
        raise CatalogError("model catalog must be a JSON object")
    _require_exact_keys(raw, {"schema_version", "models"}, "catalog")
    schema_version = raw["schema_version"]
    if schema_version not in (LEGACY_CATALOG_SCHEMA_VERSION, CATALOG_SCHEMA_VERSION):
        raise CatalogError(
            f"unsupported catalog schema {schema_version!r}; expected "
            f"{LEGACY_CATALOG_SCHEMA_VERSION} or {CATALOG_SCHEMA_VERSION}"
        )
    rows = raw["models"]
    if not isinstance(rows, list) or not rows:
        raise CatalogError("catalog models must be a non-empty list")
    models: list[ModelSpec] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise CatalogError(f"catalog model {index} must be an object")
        model = (
            _legacy_model(row, index)
            if schema_version == LEGACY_CATALOG_SCHEMA_VERSION
            else _named_model(row, index)
        )
        if model.id in seen:
            raise CatalogError(f"catalog contains duplicate model id {model.id!r}")
        seen.add(model.id)
        models.append(model)
    return ModelCatalog(int(schema_version), tuple(models))


def initialize_model_state(model: Any, spec: ModelSpec) -> Any:
    """Replace an existing model's state with the catalog's deterministic state."""

    try:
        import torch
    except ImportError as error:
        raise CatalogError(f"PyTorch is required to initialize {spec.id}: {error}") from error
    try:
        state = model.state_dict()
    except (AttributeError, RuntimeError, TypeError) as error:
        raise CatalogError(f"model {spec.id} has no usable state dict: {error}") from error
    generator = torch.Generator(device="cpu")
    generator.manual_seed(spec.seed)
    generated: dict[str, Any] = {}
    for name, tensor in state.items():
        if name.endswith(".anchors"):
            value = tensor.detach().cpu().clone()
        elif name.endswith("running_var"):
            value = torch.ones(tensor.shape, dtype=tensor.dtype, device="cpu")
        elif name.endswith("running_mean") or name.endswith("num_batches_tracked"):
            value = torch.zeros(tensor.shape, dtype=tensor.dtype, device="cpu")
        elif tensor.is_floating_point():
            value = torch.randn(
                tensor.shape,
                dtype=tensor.dtype,
                device="cpu",
                generator=generator,
            ).mul_(0.02)
        elif tensor.dtype == torch.bool:
            value = torch.randint(
                0,
                2,
                tensor.shape,
                dtype=tensor.dtype,
                device="cpu",
                generator=generator,
            )
        else:
            value = torch.zeros(tensor.shape, dtype=tensor.dtype, device="cpu")
        generated[name] = value
    try:
        model.load_state_dict(generated, strict=True)
        model.eval()
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise CatalogError(f"could not initialize model {spec.id}: {error}") from error
    return model


def instantiate_model(spec: ModelSpec) -> Any:
    """Create one catalog model with deterministic, framework-native state."""

    from .models import instantiate_model as instantiate_adapter_model

    return instantiate_adapter_model(spec)


def state_dict_sha256(model: Any) -> str:
    """Hash a state dict with explicit names, dtypes, shapes, and tensor bytes."""

    digest = hashlib.sha256()
    state = model.state_dict()
    for name, tensor in state.items():
        name_bytes = name.encode("utf-8")
        dtype_bytes = str(tensor.dtype).encode("ascii")
        array = tensor.detach().cpu().contiguous().numpy()
        payload = array.tobytes(order="C")
        digest.update(struct.pack("<I", len(name_bytes)))
        digest.update(name_bytes)
        digest.update(struct.pack("<I", len(dtype_bytes)))
        digest.update(dtype_bytes)
        digest.update(struct.pack("<I", len(array.shape)))
        for dimension in array.shape:
            digest.update(struct.pack("<Q", int(dimension)))
        digest.update(struct.pack("<Q", len(payload)))
        digest.update(payload)
    return digest.hexdigest()


__all__ = [
    "CATALOG_SCHEMA_VERSION",
    "DEFAULT_CATALOG",
    "LEGACY_CATALOG_SCHEMA_VERSION",
    "CatalogError",
    "ModelCatalog",
    "ModelSpec",
    "TensorSpec",
    "initialize_model_state",
    "instantiate_model",
    "load_catalog",
    "state_dict_sha256",
]
