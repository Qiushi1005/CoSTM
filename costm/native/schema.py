"""Canonical binary launch-plan schema shared with the native executor."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Final, Iterable


PLAN_MAGIC: Final[bytes] = b"STLPLAN1"
PLAN_SCHEMA_VERSION: Final[int] = 1

# Mirrored by plan_format.h and enforced before a decoder allocates record objects.
MAX_PLAN_BYTES: Final[int] = 64 * 1024 * 1024
MAX_ARENA_RECORDS: Final[int] = 64
MAX_TENSOR_RECORDS: Final[int] = 250_000
MAX_KERNEL_RECORDS: Final[int] = 100_000
MAX_ARGUMENT_RECORDS: Final[int] = 1_000_000
MAX_STRING_BYTES: Final[int] = 16 * 1024 * 1024

HEADER_STRUCT: Final[struct.Struct] = struct.Struct("<8sIIIIIIQ")
ARENA_STRUCT: Final[struct.Struct] = struct.Struct("<IIQQ")
TENSOR_STRUCT: Final[struct.Struct] = struct.Struct("<IIQQ")
KERNEL_STRUCT: Final[struct.Struct] = struct.Struct("<" + "I" * 13)
ARGUMENT_STRUCT: Final[struct.Struct] = struct.Struct("<BBHIQ8s")

_UINT8_MAX = (1 << 8) - 1
_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1
_SCALAR_WIDTHS = frozenset((1, 2, 4, 8))


class PlanError(ValueError):
    """The static plan is malformed, unsafe, or non-canonical."""


class ArenaKind(IntEnum):
    CONSTANT = 0
    INPUT = 1
    ACTIVATION = 2
    OUTPUT = 3
    WORKSPACE = 4
    CONTROL = 5


class ArgumentKind(IntEnum):
    POINTER = 0
    IMMEDIATE = 1


@dataclass(frozen=True)
class ArenaRecord:
    id: int
    kind: ArenaKind
    bytes: int
    alignment: int


@dataclass(frozen=True)
class TensorRecord:
    id: int
    arena_id: int
    offset: int
    bytes: int


@dataclass(frozen=True)
class KernelRecord:
    id: int
    module_id: int
    symbol: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_bytes: int
    argument_first: int
    argument_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "grid", tuple(self.grid))
        object.__setattr__(self, "block", tuple(self.block))


@dataclass(frozen=True)
class ArgumentRecord:
    kind: ArgumentKind
    value_bytes: int
    tensor_id: int
    tensor_offset: int
    immediate_bytes: bytes

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "immediate_bytes",
            _bytes_like(self.immediate_bytes, "argument immediate storage", 8, exact=True),
        )

    @classmethod
    def pointer(cls, tensor_id: int, tensor_offset: int = 0) -> "ArgumentRecord":
        return cls(ArgumentKind.POINTER, 8, tensor_id, tensor_offset, bytes(8))

    @classmethod
    def immediate(cls, value: bytes) -> "ArgumentRecord":
        raw = _bytes_like(value, "immediate value", 8)
        if len(raw) not in _SCALAR_WIDTHS:
            raise PlanError(
                f"immediate scalar width must be one of {sorted(_SCALAR_WIDTHS)}, "
                f"found {len(raw)}"
            )
        return cls(ArgumentKind.IMMEDIATE, len(raw), 0, 0, raw.ljust(8, b"\0"))


@dataclass(frozen=True)
class StaticPlan:
    arenas: tuple[ArenaRecord, ...]
    tensors: tuple[TensorRecord, ...]
    kernels: tuple[KernelRecord, ...]
    arguments: tuple[ArgumentRecord, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "arenas", tuple(self.arenas))
        object.__setattr__(self, "tensors", tuple(self.tensors))
        object.__setattr__(self, "kernels", tuple(self.kernels))
        object.__setattr__(self, "arguments", tuple(self.arguments))


def _require_uint(value: object, bits: int, label: str) -> int:
    maximum = (1 << bits) - 1
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise PlanError(f"{label} must be an unsigned {bits}-bit integer, found {value!r}")
    return value


def _require_contiguous_ids(records: Iterable[object], label: str) -> None:
    ids = tuple(getattr(record, "id", None) for record in records)
    if ids != tuple(range(len(ids))):
        raise PlanError(f"{label} IDs must be contiguous and ordered from zero, found {ids}")


def _bytes_like(value: object, label: str, maximum: int, *, exact: bool = False) -> bytes:
    if isinstance(value, memoryview):
        size = value.nbytes
        if size > maximum or exact and size != maximum:
            qualifier = "exactly" if exact else "at most"
            raise PlanError(f"{label} must contain {qualifier} {maximum} bytes, found {size}")
        return value.tobytes()
    if not isinstance(value, (bytes, bytearray)):
        raise PlanError(f"{label} must be a bytes-like object, found {type(value).__name__}")
    size = len(value)
    if size > maximum or exact and size != maximum:
        qualifier = "exactly" if exact else "at most"
        raise PlanError(f"{label} must contain {qualifier} {maximum} bytes, found {size}")
    return bytes(value)


def _require_record_types(
    records: Iterable[object], record_type: type[object], label: str
) -> None:
    for index, record in enumerate(records):
        if not isinstance(record, record_type):
            raise PlanError(
                f"{label} record {index} must be {record_type.__name__}, "
                f"found {type(record).__name__}"
            )


def _require_enum(value: object, enum_type: type[IntEnum], label: str) -> IntEnum:
    if not isinstance(value, enum_type):
        raise PlanError(f"{label} must be {enum_type.__name__}, found {value!r}")
    return value


def _require_count_limit(count: int, limit: int, label: str) -> None:
    if count > limit:
        raise PlanError(f"{label} {count} exceeds safety limit {limit}")


def _validate_plan(plan: StaticPlan) -> None:
    if not isinstance(plan, StaticPlan):
        raise PlanError(f"expected StaticPlan, found {type(plan).__name__}")

    for count, limit, label in (
        (len(plan.arenas), MAX_ARENA_RECORDS, "arena count"),
        (len(plan.tensors), MAX_TENSOR_RECORDS, "tensor count"),
        (len(plan.kernels), MAX_KERNEL_RECORDS, "kernel count"),
        (len(plan.arguments), MAX_ARGUMENT_RECORDS, "argument count"),
    ):
        _require_uint(count, 32, label)
        _require_count_limit(count, limit, label)

    _require_record_types(plan.arenas, ArenaRecord, "arena")
    _require_record_types(plan.tensors, TensorRecord, "tensor")
    _require_record_types(plan.kernels, KernelRecord, "kernel")
    _require_record_types(plan.arguments, ArgumentRecord, "argument")
    _require_contiguous_ids(plan.arenas, "arena")
    for arena in plan.arenas:
        _require_uint(arena.id, 32, "arena ID")
        _require_enum(arena.kind, ArenaKind, "arena kind")
        _require_uint(arena.bytes, 64, f"arena {arena.id} bytes")
        alignment = _require_uint(arena.alignment, 64, f"arena {arena.id} alignment")
        if arena.bytes == 0:
            raise PlanError(f"arena {arena.id} bytes must be positive")
        if alignment == 0 or alignment & (alignment - 1):
            raise PlanError(f"arena {arena.id} alignment must be a nonzero power of two")

    _require_contiguous_ids(plan.tensors, "tensor")
    for tensor in plan.tensors:
        _require_uint(tensor.id, 32, "tensor ID")
        arena_id = _require_uint(tensor.arena_id, 32, f"tensor {tensor.id} arena ID")
        offset = _require_uint(tensor.offset, 64, f"tensor {tensor.id} offset")
        size = _require_uint(tensor.bytes, 64, f"tensor {tensor.id} bytes")
        if arena_id >= len(plan.arenas):
            raise PlanError(f"tensor {tensor.id} refers to missing arena {arena_id}")
        if size == 0:
            raise PlanError(f"tensor {tensor.id} bytes must be positive")
        if offset > _UINT64_MAX - size or offset + size > plan.arenas[arena_id].bytes:
            raise PlanError(
                f"tensor {tensor.id} range [{offset}, {offset + size}) exceeds arena "
                f"{arena_id} bytes {plan.arenas[arena_id].bytes}"
            )

    _require_contiguous_ids(plan.kernels, "kernel")
    expected_argument = 0
    for kernel in plan.kernels:
        _require_uint(kernel.id, 32, "kernel ID")
        _require_uint(kernel.module_id, 32, f"kernel {kernel.id} module ID")
        if not isinstance(kernel.symbol, str) or not kernel.symbol:
            raise PlanError(f"kernel {kernel.id} symbol must be a nonempty string")
        if "\0" in kernel.symbol:
            raise PlanError(f"kernel {kernel.id} symbol must not contain NUL")
        try:
            symbol_bytes = kernel.symbol.encode("utf-8")
        except UnicodeEncodeError as error:
            raise PlanError(f"kernel {kernel.id} symbol is not valid UTF-8") from error
        _require_uint(len(symbol_bytes), 32, f"kernel {kernel.id} symbol bytes")

        for dimensions, label in ((kernel.grid, "grid"), (kernel.block, "block")):
            if not isinstance(dimensions, tuple) or len(dimensions) != 3:
                raise PlanError(f"kernel {kernel.id} {label} must contain exactly 3 dimensions")
            for axis, dimension in enumerate(dimensions):
                value = _require_uint(
                    dimension, 32, f"kernel {kernel.id} {label}[{axis}]"
                )
                if value == 0:
                    raise PlanError(f"kernel {kernel.id} {label}[{axis}] must be positive")

        _require_uint(kernel.shared_bytes, 32, f"kernel {kernel.id} shared bytes")
        argument_first = _require_uint(
            kernel.argument_first, 32, f"kernel {kernel.id} argument first"
        )
        argument_count = _require_uint(
            kernel.argument_count, 32, f"kernel {kernel.id} argument count"
        )
        if (
            argument_first != expected_argument
            or argument_first > len(plan.arguments)
            or argument_count > len(plan.arguments) - argument_first
        ):
            raise PlanError(
                f"kernel {kernel.id} argument range [{argument_first}, "
                f"{argument_first + argument_count}) is not the next contiguous range"
            )
        expected_argument += argument_count

    if expected_argument != len(plan.arguments):
        raise PlanError(
            f"kernel argument ranges cover {expected_argument} of "
            f"{len(plan.arguments)} arguments"
        )

    for index, argument in enumerate(plan.arguments):
        kind = _require_enum(argument.kind, ArgumentKind, "argument kind")
        width = _require_uint(argument.value_bytes, 8, f"argument {index} value bytes")
        tensor_id = _require_uint(argument.tensor_id, 32, f"argument {index} tensor ID")
        tensor_offset = _require_uint(
            argument.tensor_offset, 64, f"argument {index} tensor offset"
        )
        if not isinstance(argument.immediate_bytes, bytes) or len(argument.immediate_bytes) != 8:
            raise PlanError(f"argument {index} immediate storage must contain exactly 8 bytes")

        if kind is ArgumentKind.POINTER:
            if width != 8:
                raise PlanError(f"pointer argument {index} value width must be 8 bytes")
            if tensor_id >= len(plan.tensors):
                raise PlanError(f"pointer argument {index} refers to missing tensor {tensor_id}")
            if tensor_offset >= plan.tensors[tensor_id].bytes:
                raise PlanError(
                    f"pointer offset {tensor_offset} for argument {index} is outside "
                    f"tensor {tensor_id} bytes {plan.tensors[tensor_id].bytes}"
                )
            if argument.immediate_bytes != bytes(8):
                raise PlanError(f"pointer argument {index} has nonzero immediate storage")
        else:
            if width not in _SCALAR_WIDTHS:
                raise PlanError(
                    f"immediate argument {index} scalar width must be one of "
                    f"{sorted(_SCALAR_WIDTHS)}, found {width}"
                )
            if tensor_id != 0 or tensor_offset != 0:
                raise PlanError(f"immediate argument {index} has a tensor reference")
            if any(argument.immediate_bytes[width:]):
                raise PlanError(f"immediate argument {index} has nonzero padding")


def encode_plan(plan: StaticPlan) -> bytes:
    """Validate and serialize *plan* into its unique little-endian representation."""

    _validate_plan(plan)

    strings = bytearray()
    symbols: dict[bytes, tuple[int, int]] = {}
    for kernel in plan.kernels:
        encoded_symbol = kernel.symbol.encode("utf-8")
        if encoded_symbol not in symbols:
            offset = len(strings)
            if offset > _UINT32_MAX - len(encoded_symbol):
                raise PlanError("plan string table exceeds the uint32 format limit")
            strings.extend(encoded_symbol)
            symbols[encoded_symbol] = (offset, len(encoded_symbol))
    _require_count_limit(len(strings), MAX_STRING_BYTES, "string bytes")

    fixed_payload_bytes = (
        len(plan.arenas) * ARENA_STRUCT.size
        + len(plan.tensors) * TENSOR_STRUCT.size
        + len(plan.kernels) * KERNEL_STRUCT.size
        + len(plan.arguments) * ARGUMENT_STRUCT.size
    )
    payload_bytes = fixed_payload_bytes + len(strings)
    if payload_bytes > _UINT64_MAX:
        raise PlanError("plan payload exceeds the uint64 format limit")
    total_bytes = HEADER_STRUCT.size + payload_bytes
    if total_bytes > MAX_PLAN_BYTES:
        raise PlanError(f"plan bytes {total_bytes} exceeds safety limit {MAX_PLAN_BYTES}")

    chunks = [
        HEADER_STRUCT.pack(
            PLAN_MAGIC,
            PLAN_SCHEMA_VERSION,
            len(plan.arenas),
            len(plan.tensors),
            len(plan.kernels),
            len(plan.arguments),
            len(strings),
            payload_bytes,
        )
    ]
    chunks.extend(
        ARENA_STRUCT.pack(arena.id, int(arena.kind), arena.bytes, arena.alignment)
        for arena in plan.arenas
    )
    chunks.extend(
        TENSOR_STRUCT.pack(tensor.id, tensor.arena_id, tensor.offset, tensor.bytes)
        for tensor in plan.tensors
    )
    for kernel in plan.kernels:
        symbol_offset, symbol_size = symbols[kernel.symbol.encode("utf-8")]
        chunks.append(
            KERNEL_STRUCT.pack(
                kernel.id,
                kernel.module_id,
                symbol_offset,
                symbol_size,
                *kernel.grid,
                *kernel.block,
                kernel.shared_bytes,
                kernel.argument_first,
                kernel.argument_count,
            )
        )
    chunks.extend(
        ARGUMENT_STRUCT.pack(
            int(argument.kind),
            argument.value_bytes,
            0,
            argument.tensor_id,
            argument.tensor_offset,
            argument.immediate_bytes,
        )
        for argument in plan.arguments
    )
    chunks.append(bytes(strings))
    return b"".join(chunks)


def decode_plan(encoded: bytes) -> StaticPlan:
    """Decode a plan after complete bounds, semantic, and canonicality checks."""

    if not isinstance(encoded, bytes):
        raise PlanError(f"encoded plan must be bytes, found {type(encoded).__name__}")
    if len(encoded) > MAX_PLAN_BYTES:
        raise PlanError(f"plan bytes {len(encoded)} exceeds safety limit {MAX_PLAN_BYTES}")
    if len(encoded) < HEADER_STRUCT.size:
        raise PlanError("plan is truncated before the complete header")

    (
        magic,
        schema_version,
        arena_count,
        tensor_count,
        kernel_count,
        argument_count,
        string_bytes,
        payload_bytes,
    ) = HEADER_STRUCT.unpack_from(encoded)
    if magic != PLAN_MAGIC:
        raise PlanError(f"bad plan magic {magic!r}")
    if schema_version != PLAN_SCHEMA_VERSION:
        raise PlanError(
            f"unsupported plan schema version {schema_version}; "
            f"expected {PLAN_SCHEMA_VERSION}"
        )

    for count, limit, label in (
        (arena_count, MAX_ARENA_RECORDS, "arena count"),
        (tensor_count, MAX_TENSOR_RECORDS, "tensor count"),
        (kernel_count, MAX_KERNEL_RECORDS, "kernel count"),
        (argument_count, MAX_ARGUMENT_RECORDS, "argument count"),
        (string_bytes, MAX_STRING_BYTES, "string bytes"),
    ):
        _require_count_limit(count, limit, label)

    fixed_payload_bytes = (
        arena_count * ARENA_STRUCT.size
        + tensor_count * TENSOR_STRUCT.size
        + kernel_count * KERNEL_STRUCT.size
        + argument_count * ARGUMENT_STRUCT.size
    )
    expected_payload_bytes = fixed_payload_bytes + string_bytes
    if payload_bytes != expected_payload_bytes:
        raise PlanError(
            f"payload size {payload_bytes} does not match record sizes "
            f"{expected_payload_bytes}"
        )
    expected_size = HEADER_STRUCT.size + payload_bytes
    if expected_size > MAX_PLAN_BYTES:
        raise PlanError(f"plan bytes {expected_size} exceeds safety limit {MAX_PLAN_BYTES}")
    if len(encoded) != expected_size:
        raise PlanError(f"plan size {len(encoded)} does not match header size {expected_size}")

    cursor = HEADER_STRUCT.size
    arenas = []
    for _ in range(arena_count):
        record = ARENA_STRUCT.unpack_from(encoded, cursor)
        cursor += ARENA_STRUCT.size
        try:
            kind = ArenaKind(record[1])
        except ValueError as error:
            raise PlanError(f"unknown arena kind: {record[1]}") from error
        arenas.append(ArenaRecord(record[0], kind, record[2], record[3]))

    tensors = []
    for _ in range(tensor_count):
        record = TENSOR_STRUCT.unpack_from(encoded, cursor)
        cursor += TENSOR_STRUCT.size
        tensors.append(TensorRecord(*record))

    raw_kernels = []
    for _ in range(kernel_count):
        raw_kernels.append(KERNEL_STRUCT.unpack_from(encoded, cursor))
        cursor += KERNEL_STRUCT.size

    arguments = []
    for _ in range(argument_count):
        kind_value, value_bytes, reserved, tensor_id, tensor_offset, immediate = (
            ARGUMENT_STRUCT.unpack_from(encoded, cursor)
        )
        cursor += ARGUMENT_STRUCT.size
        if reserved != 0:
            raise PlanError(f"argument reserved field must be zero, found {reserved}")
        try:
            kind = ArgumentKind(kind_value)
        except ValueError as error:
            raise PlanError(f"unknown argument kind: {kind_value}") from error
        arguments.append(
            ArgumentRecord(kind, value_bytes, tensor_id, tensor_offset, immediate)
        )

    string_table = encoded[cursor:]
    if len(string_table) != string_bytes:
        raise PlanError("plan string table is truncated")
    kernels = []
    for record in raw_kernels:
        symbol_offset, symbol_size = record[2], record[3]
        if symbol_offset > len(string_table) or symbol_size > len(string_table) - symbol_offset:
            raise PlanError(
                f"kernel {record[0]} symbol range [{symbol_offset}, "
                f"{symbol_offset + symbol_size}) exceeds string table bytes "
                f"{len(string_table)}"
            )
        raw_symbol = string_table[symbol_offset : symbol_offset + symbol_size]
        try:
            symbol = raw_symbol.decode("utf-8")
        except UnicodeDecodeError as error:
            raise PlanError(f"kernel {record[0]} symbol is not valid UTF-8") from error
        kernels.append(
            KernelRecord(
                record[0],
                record[1],
                symbol,
                (record[4], record[5], record[6]),
                (record[7], record[8], record[9]),
                record[10],
                record[11],
                record[12],
            )
        )

    plan = StaticPlan(tuple(arenas), tuple(tensors), tuple(kernels), tuple(arguments))
    _validate_plan(plan)
    if encode_plan(plan) != encoded:
        raise PlanError("plan encoding is valid but not canonical")
    return plan


__all__ = [
    "ARGUMENT_STRUCT",
    "ARENA_STRUCT",
    "HEADER_STRUCT",
    "KERNEL_STRUCT",
    "MAX_ARENA_RECORDS",
    "MAX_ARGUMENT_RECORDS",
    "MAX_KERNEL_RECORDS",
    "MAX_PLAN_BYTES",
    "MAX_STRING_BYTES",
    "MAX_TENSOR_RECORDS",
    "PLAN_MAGIC",
    "PLAN_SCHEMA_VERSION",
    "TENSOR_STRUCT",
    "ArenaKind",
    "ArenaRecord",
    "ArgumentKind",
    "ArgumentRecord",
    "KernelRecord",
    "PlanError",
    "StaticPlan",
    "TensorRecord",
    "decode_plan",
    "encode_plan",
]
