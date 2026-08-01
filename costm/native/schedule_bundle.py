"""Fail-closed import of audited TVM PrimFunc schedule bundles."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any, Mapping


SCHEDULE_BUNDLE_SCHEMA_VERSION = 2
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_MANIFEST_BYTES = 1024 * 1024
_MAX_PAYLOAD_BYTES = 16 * 1024 * 1024
_MODEL_KEYS = {
    "architecture",
    "batch",
    "detached_parameter_count",
    "dtype",
    "id",
    "input_shape",
    "onnx_sha256",
    "weights_sha256",
}


class ScheduleBundleError(RuntimeError):
    """A schedule bundle is malformed or incompatible with the formal model."""


@dataclass(frozen=True)
class SchedulePayload:
    path: str
    sha256: str


@dataclass(frozen=True)
class ScheduleEntry:
    stage: int
    symbol: str
    unscheduled: SchedulePayload
    tuned: SchedulePayload


@dataclass(frozen=True)
class ScheduleBundle:
    manifest_path: Path
    manifest_sha256: str
    schedule_set_sha256: str
    model: Mapping[str, object]
    models: tuple[Mapping[str, object], ...]
    compiler: Mapping[str, object]
    entries: tuple[ScheduleEntry, ...]

    @property
    def root(self) -> Path:
        return self.manifest_path.parent


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ScheduleBundleError(f"manifest.json has duplicate key {key!r}")
        result[key] = value
    return result


def _require_exact_keys(value: Mapping[str, object], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise ScheduleBundleError(
            f"{label} keys differ: missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )


def _require_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ScheduleBundleError(f"{label} must be a non-empty string")
    return value


def _require_sha256(value: object, label: str) -> str:
    value = _require_string(value, label)
    if _HASH_RE.fullmatch(value) is None:
        raise ScheduleBundleError(f"{label} must be a lowercase SHA-256")
    return value


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_manifest(document: Mapping[str, object]) -> bytes:
    return (
        json.dumps(document, indent=2, sort_keys=True, separators=(",", ": ")) + "\n"
    ).encode("utf-8")


def _payload_record(value: object, label: str) -> SchedulePayload:
    if not isinstance(value, dict):
        raise ScheduleBundleError(f"{label} must be an object")
    _require_exact_keys(value, {"path", "sha256"}, label)
    path = _require_string(value["path"], f"{label}.path")
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts or pure.as_posix() != path:
        raise ScheduleBundleError(f"{label}.path is not a normalized relative path")
    return SchedulePayload(path, _require_sha256(value["sha256"], f"{label}.sha256"))


def _model_record(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ScheduleBundleError(f"{label} must be an object")
    _require_exact_keys(value, _MODEL_KEYS, label)
    for key in ("id", "architecture", "dtype"):
        _require_string(value[key], f"{label}.{key}")
    for key in ("weights_sha256", "onnx_sha256"):
        _require_sha256(value[key], f"{label}.{key}")
    for key in ("batch", "detached_parameter_count"):
        item = value[key]
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ScheduleBundleError(f"{label}.{key} must be a positive integer")
    input_shape = value["input_shape"]
    if (
        not isinstance(input_shape, list)
        or not input_shape
        or any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in input_shape
        )
    ):
        raise ScheduleBundleError(f"{label}.input_shape must be positive integers")
    if input_shape[0] != value["batch"]:
        raise ScheduleBundleError(f"{label} batch differs from input_shape[0]")
    return value


def _schedule_set_sha256(entries: tuple[ScheduleEntry, ...]) -> str:
    payload = {entry.symbol: entry.tuned.sha256 for entry in entries}
    canonical = json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ) + "\n"
    return _sha256(canonical.encode("utf-8"))


def _validate_payload(root: Path, payload: SchedulePayload) -> None:
    path = root / payload.path
    if path.is_symlink() or not path.is_file():
        raise ScheduleBundleError(f"schedule payload is not a regular file: {payload.path}")
    try:
        if path.stat().st_size > _MAX_PAYLOAD_BYTES:
            raise ScheduleBundleError(f"schedule payload is too large: {payload.path}")
        content = path.read_bytes()
    except OSError as error:
        raise ScheduleBundleError(f"could not read {payload.path}: {error}") from error
    actual = _sha256(content)
    if actual != payload.sha256:
        raise ScheduleBundleError(
            f"schedule payload SHA-256 mismatch for {payload.path}: "
            f"expected {payload.sha256}, found {actual}"
        )


def load_schedule_bundle(
    path: Path | str,
    *,
    model_id: str | None = None,
) -> ScheduleBundle:
    """Load a canonical bundle and select exactly one declared model identity."""

    manifest_path = Path(path)
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ScheduleBundleError(f"schedule bundle manifest is not a regular file: {path}")
    try:
        content = manifest_path.read_bytes()
    except OSError as error:
        raise ScheduleBundleError(f"could not read schedule bundle manifest: {error}") from error
    if len(content) > _MAX_MANIFEST_BYTES:
        raise ScheduleBundleError("schedule bundle manifest is too large")
    try:
        document = json.loads(content, object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ScheduleBundleError(f"schedule bundle manifest is invalid JSON: {error}") from error
    if not isinstance(document, dict):
        raise ScheduleBundleError("schedule bundle manifest must be an object")
    _require_exact_keys(
        document,
        {"compiler", "entries", "models", "schedule_set_sha256", "schema_version"},
        "manifest",
    )
    if content != _canonical_manifest(document):
        raise ScheduleBundleError("schedule bundle manifest is not canonical JSON")
    if document["schema_version"] != SCHEDULE_BUNDLE_SCHEMA_VERSION:
        raise ScheduleBundleError(
            f"unsupported schedule bundle schema {document['schema_version']!r}"
        )

    model_values = document["models"]
    if not isinstance(model_values, list) or not model_values:
        raise ScheduleBundleError("manifest.models must be a non-empty list")
    models = tuple(
        _model_record(value, f"manifest.models[{index}]")
        for index, value in enumerate(model_values)
    )
    model_ids = [str(value["id"]) for value in models]
    if len(set(model_ids)) != len(model_ids):
        raise ScheduleBundleError("manifest.models contains duplicate model ids")
    if model_ids != sorted(model_ids):
        raise ScheduleBundleError("manifest.models must be sorted by id")
    if model_id is None:
        raise ScheduleBundleError("model_id is required to select a schedule bundle identity")
    selected = tuple(value for value in models if value["id"] == model_id)
    if len(selected) != 1:
        raise ScheduleBundleError(
            f"schedule bundle has no unique model identity {model_id!r}"
        )
    model = selected[0]

    compiler = document["compiler"]
    if not isinstance(compiler, dict):
        raise ScheduleBundleError("manifest.compiler must be an object")
    _require_exact_keys(compiler, {"target", "tvm_version"}, "manifest.compiler")
    for key in ("target", "tvm_version"):
        _require_string(compiler[key], f"manifest.compiler.{key}")
    if compiler["target"] != "cuda -arch=sm_70":
        raise ScheduleBundleError("schedule bundle target must be cuda -arch=sm_70")

    entry_values = document["entries"]
    if not isinstance(entry_values, list) or not entry_values:
        raise ScheduleBundleError("manifest.entries must be a non-empty list")
    entries: list[ScheduleEntry] = []
    seen_symbols: set[str] = set()
    seen_paths: set[str] = set()
    for index, value in enumerate(entry_values):
        label = f"manifest.entries[{index}]"
        if not isinstance(value, dict):
            raise ScheduleBundleError(f"{label} must be an object")
        _require_exact_keys(
            value,
            {"importer_adds_tir_is_scheduled", "stage", "symbol", "tuned", "unscheduled"},
            label,
        )
        if value["stage"] != index:
            raise ScheduleBundleError(f"{label}.stage must equal its list index")
        symbol = _require_string(value["symbol"], f"{label}.symbol")
        if symbol in seen_symbols:
            raise ScheduleBundleError(f"duplicate schedule symbol {symbol!r}")
        if value["importer_adds_tir_is_scheduled"] is not True:
            raise ScheduleBundleError(f"{label} must require importer scheduling annotation")
        unscheduled = _payload_record(value["unscheduled"], f"{label}.unscheduled")
        tuned = _payload_record(value["tuned"], f"{label}.tuned")
        for payload in (unscheduled, tuned):
            if payload.path in seen_paths:
                raise ScheduleBundleError(f"duplicate schedule payload path {payload.path!r}")
            seen_paths.add(payload.path)
        seen_symbols.add(symbol)
        entries.append(ScheduleEntry(index, symbol, unscheduled, tuned))

    result_entries = tuple(entries)
    expected_set_hash = _schedule_set_sha256(result_entries)
    declared_set_hash = _require_sha256(
        document["schedule_set_sha256"], "manifest.schedule_set_sha256"
    )
    if declared_set_hash != expected_set_hash:
        raise ScheduleBundleError(
            "schedule_set_sha256 mismatch: "
            f"expected {expected_set_hash}, found {declared_set_hash}"
        )
    root = manifest_path.parent
    for entry in result_entries:
        _validate_payload(root, entry.unscheduled)
        _validate_payload(root, entry.tuned)
    listed = {"manifest.json", *seen_paths}
    actual: set[str] = set()
    for candidate in root.rglob("*"):
        if candidate.is_symlink():
            raise ScheduleBundleError(
                f"schedule bundle contains symlink {candidate.relative_to(root).as_posix()}"
            )
        if candidate.is_file():
            actual.add(candidate.relative_to(root).as_posix())
    if actual != listed:
        raise ScheduleBundleError(
            "schedule bundle files differ: "
            f"missing={sorted(listed - actual)}, unexpected={sorted(actual - listed)}"
        )
    copied_models = tuple(
        json.loads(json.dumps(value, sort_keys=True)) for value in models
    )
    copied_model = next(value for value in copied_models if value["id"] == model_id)
    copied_compiler = json.loads(json.dumps(compiler, sort_keys=True))
    return ScheduleBundle(
        manifest_path.resolve(),
        _sha256(content),
        declared_set_hash,
        copied_model,
        copied_models,
        copied_compiler,
        result_entries,
    )


def validate_schedule_bundle_identity(
    bundle: ScheduleBundle,
    metadata: Any,
    *,
    onnx_sha256: str,
) -> None:
    """Bind a verified bundle to the newly materialized formal catalog model."""

    expected = {
        "architecture": metadata.architecture,
        "batch": metadata.batch,
        "dtype": metadata.dtype,
        "id": metadata.model_id,
        "input_shape": list(metadata.input_shape),
        "onnx_sha256": onnx_sha256,
        "weights_sha256": metadata.weights_sha256,
    }
    for key, value in expected.items():
        if bundle.model[key] != value:
            raise ScheduleBundleError(
                f"schedule bundle model {key} mismatch: "
                f"expected {value!r}, found {bundle.model[key]!r}"
            )
    if bundle.compiler["target"] != metadata.target:
        raise ScheduleBundleError(
            "schedule bundle target mismatch: "
            f"expected {metadata.target!r}, found {bundle.compiler['target']!r}"
        )


def _primfunc_abi(function: Any) -> tuple[object, ...]:
    rows: list[object] = []
    for parameter in function.params:
        if parameter in function.buffer_map:
            buffer = function.buffer_map[parameter]
            rows.append(
                (
                    "buffer",
                    tuple(int(value) for value in buffer.shape),
                    str(buffer.dtype),
                    str(buffer.scope()),
                    int(buffer.data_alignment),
                    int(buffer.offset_factor),
                    str(buffer.buffer_type),
                )
            )
        else:
            rows.append(("scalar", str(parameter.dtype)))
    return (tuple(rows), str(function.ret_type))


def _one_primfunc(module: Any, label: str, tvm: Any, tir: Any) -> Any:
    if not isinstance(module, tvm.IRModule):
        raise ScheduleBundleError(f"{label} must contain a tvm.IRModule")
    functions = list(module.functions_items())
    if len(functions) != 1 or functions[0][0].name_hint != "main":
        raise ScheduleBundleError(f"{label} must contain exactly one function named main")
    function = functions[0][1]
    if not isinstance(function, tir.PrimFunc):
        raise ScheduleBundleError(f"{label}.main must be a PrimFunc")
    return function


def _load_ir(path: Path, expected_sha256: str, label: str, tvm: Any) -> Any:
    try:
        content = path.read_bytes()
        actual_sha256 = _sha256(content)
        if actual_sha256 != expected_sha256:
            raise ScheduleBundleError(
                f"schedule payload SHA-256 mismatch for {label}: "
                f"expected {expected_sha256}, found {actual_sha256}"
            )
        return tvm.ir.load_json(content.decode("utf-8"))
    except (OSError, UnicodeError, tvm.TVMError, ValueError, TypeError) as error:
        raise ScheduleBundleError(f"could not load {label}: {error}") from error


def apply_schedule_bundle(module: Any, bundle: ScheduleBundle) -> Any:
    """Replace only structurally audited FuseTIR PrimFuncs in ``module``."""

    try:
        import tvm
        from tvm import tir
    except ImportError as error:
        raise ScheduleBundleError(f"TVM is required to apply a schedule bundle: {error}") from error
    if not isinstance(module, tvm.IRModule):
        raise ScheduleBundleError(f"expected tvm.IRModule, found {type(module).__name__}")
    if str(tvm.__version__) != bundle.compiler["tvm_version"]:
        raise ScheduleBundleError(
            "schedule bundle TVM mismatch: "
            f"expected {bundle.compiler['tvm_version']!r}, found {tvm.__version__!r}"
        )
    result = tvm.ir.load_json(tvm.ir.save_json(module))
    for entry in bundle.entries:
        try:
            global_var = result.get_global_var(entry.symbol)
        except tvm.TVMError as error:
            raise ScheduleBundleError(
                f"formal FuseTIR module is missing {entry.symbol!r}"
            ) from error
        original = result[global_var]
        if not isinstance(original, tir.PrimFunc):
            raise ScheduleBundleError(f"formal symbol {entry.symbol!r} is not a PrimFunc")
        unscheduled = _one_primfunc(
            _load_ir(
                bundle.root / entry.unscheduled.path,
                entry.unscheduled.sha256,
                entry.unscheduled.path,
                tvm,
            ),
            entry.unscheduled.path,
            tvm,
            tir,
        )
        tuned = _one_primfunc(
            _load_ir(
                bundle.root / entry.tuned.path,
                entry.tuned.sha256,
                entry.tuned.path,
                tvm,
            ),
            entry.tuned.path,
            tvm,
            tir,
        )
        standalone = original.with_attr("global_symbol", "main")
        standalone = standalone.with_attr("tir.noalias", tir.IntImm("bool", 1))
        if not tvm.ir.structural_equal(standalone, unscheduled, map_free_vars=True):
            raise ScheduleBundleError(
                f"formal PrimFunc {entry.symbol!r} differs from audited unscheduled IR"
            )
        if _primfunc_abi(original) != _primfunc_abi(tuned):
            raise ScheduleBundleError(f"tuned PrimFunc {entry.symbol!r} changed its ABI")
        if tuned.attrs is not None and "tir.is_scheduled" in tuned.attrs:
            raise ScheduleBundleError(
                f"tuned PrimFunc {entry.symbol!r} unexpectedly sets tir.is_scheduled"
            )
        replacement = tuned
        if replacement.attrs is not None and "global_symbol" in replacement.attrs:
            replacement = replacement.without_attr("global_symbol")
        if original.attrs is not None:
            for key, value in original.attrs.items():
                key = str(key)
                if key not in {"global_symbol", "tir.is_scheduled"}:
                    replacement = replacement.with_attr(key, value)
        replacement = replacement.with_attr("tir.is_scheduled", 1)
        result.update_func(global_var, replacement)
    return result


__all__ = [
    "SCHEDULE_BUNDLE_SCHEMA_VERSION",
    "ScheduleBundle",
    "ScheduleBundleError",
    "ScheduleEntry",
    "SchedulePayload",
    "apply_schedule_bundle",
    "load_schedule_bundle",
    "validate_schedule_bundle_identity",
]
