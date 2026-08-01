"""Static Relax storage and direct-call extraction before terminal lowering."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from math import prod
import sys
from typing import Any, Callable

import numpy as np
import tvm
from tvm import relax, tir


TVM_RUNTIME_ALLOC_ALIGNMENT = 64


class StaticLoweringError(RuntimeError):
    """The Relax module cannot be represented by the static native runtime."""


@dataclass(frozen=True)
class RelaxLowering:
    """The two auditable IR boundaries used to build a static plan."""

    target: str
    pre_call_rewrite: tvm.IRModule
    planned: tvm.IRModule
    pre_call_rewrite_json: str
    planned_json: str
    pre_call_rewrite_script: str
    planned_script: str
    pre_call_rewrite_primfuncs: tuple[str, ...]
    planned_primfuncs: tuple[str, ...]


@dataclass(frozen=True)
class StorageSlot:
    id: int
    name: str
    bytes: int
    device_index: int
    scope: str
    dtype: str
    escapes: bool


@dataclass(frozen=True)
class TensorValue:
    id: int
    name: str
    kind: str
    shape: tuple[int, ...]
    dtype: str
    parameter_index: int | None = None
    storage_slot_id: int | None = None
    offset: int = 0
    alias_of: int | None = None
    constant_source: str | None = None
    constant_data: bytes | None = None
    constant_sha256: str | None = None
    constant_encoding: str | None = None


@dataclass(frozen=True)
class CallArgument:
    kind: str
    tensor_id: int | None = None
    scalar_dtype: str | None = None
    scalar_value: int | float | None = None


@dataclass(frozen=True)
class DirectCall:
    global_symbol: str
    arguments: tuple[CallArgument, ...]


@dataclass(frozen=True)
class RelaxPlan:
    storage_slots: tuple[StorageSlot, ...]
    tensors: tuple[TensorValue, ...]
    calls: tuple[DirectCall, ...]
    output_ids: tuple[int, ...]
    forbidden_operations: tuple[str, ...] = ()

    @property
    def inputs(self) -> tuple[TensorValue, ...]:
        return tuple(row for row in self.tensors if row.kind == "input")

    @property
    def constants(self) -> tuple[TensorValue, ...]:
        return tuple(row for row in self.tensors if row.kind == "constant")

    @property
    def outputs(self) -> tuple[TensorValue, ...]:
        return tuple(self.tensors[tensor_id] for tensor_id in self.output_ids)


def _fusetir_passes(*, fuse_ops: bool = True) -> list[tvm.transform.Pass]:
    passes: list[tvm.transform.Pass] = [
        relax.backend.DispatchSampling(),
        relax.backend.DispatchSortScan(),
        relax.transform.DecomposeOpsForInference(),
        relax.transform.LegalizeOps(),
        relax.transform.AnnotateTIROpPattern(),
        relax.transform.FoldConstant(),
    ]
    if fuse_ops:
        passes.append(relax.transform.FuseOps())
    passes.append(relax.transform.FuseTIR())
    return passes


def _clone_module(module: tvm.IRModule) -> tvm.IRModule:
    return tvm.ir.load_json(tvm.ir.save_json(module))


@tvm.ir.transform.module_pass(opt_level=0, name="CoSTMDefaultSchedule")
class _CoSTMDefaultSchedule:
    """Apply DLight and retry with conservative rules after a rule assertion."""

    def __init__(self, *, conservative: bool = False) -> None:
        self.conservative = conservative

    def transform_module(
        self, module: tvm.IRModule, _context: tvm.transform.PassContext
    ) -> tvm.IRModule:
        dl = tvm.dlight
        if self.conservative:
            rules = (
                dl.gpu.Reduction(),
                dl.gpu.GeneralReduction(),
                dl.gpu.Fallback(),
            )
        else:
            rules = (
                dl.gpu.Matmul(),
                dl.gpu.Reduction(),
                dl.gpu.GeneralReduction(),
                dl.gpu.Fallback(),
            )
        return dl.ApplyDefaultSchedule(*rules)(_clone_module(module))


def _resilient_schedule_passes() -> list[tvm.transform.Pass]:
    """Return scheduling passes with a fail-closed DLight assertion retry."""

    @tvm.ir.transform.module_pass(opt_level=0, name="CoSTMResilientSchedule")
    class _ResilientSchedule:
        def transform_module(
            self, module: tvm.IRModule, _context: tvm.transform.PassContext
        ) -> tvm.IRModule:
            try:
                return _CoSTMDefaultSchedule()(module)
            except AssertionError:
                return _CoSTMDefaultSchedule(conservative=True)(module)

    return [
        _ResilientSchedule(),
        relax.transform.RewriteDataflowReshape(),
        relax.transform.DeadCodeElimination(entry_functions=["main"]),
        relax.transform.ToNonDataflow(),
        relax.transform.RemovePurityChecking(),
    ]


def _scheduled_passes() -> list[tvm.transform.Pass]:
    return _resilient_schedule_passes()


def _contains_mutable_global_allocations(module: tvm.IRModule) -> bool:
    """Return whether a scheduled module owns a device-global temporary."""

    found = False

    def visitor(node: Any) -> None:
        nonlocal found
        if isinstance(node, tir.Allocate):
            annotation = node.buffer_var.type_annotation
            scope = (
                str(annotation.storage_scope)
                if isinstance(annotation, tvm.ir.PointerType)
                else ""
            )
            found = found or scope.startswith("global")
        elif isinstance(node, tir.Block):
            found = found or any(str(buffer.scope()).startswith("global") for buffer in node.alloc_buffers)

    for _, function in module.functions_items():
        if isinstance(function, tir.PrimFunc):
            tir.stmt_functor.post_order_visit(function.body, visitor)
            if found:
                return True
    return False


def pre_call_rewrite_pipeline(target: tvm.target.Target) -> tvm.transform.Sequential:
    """Return the target-bound Relax/TIR optimization boundary."""

    target = tvm.target.Target(target)
    if target.kind.name != "cuda":
        raise StaticLoweringError(f"static Relax target must be CUDA, found {target}")
    return tvm.transform.Sequential([*_fusetir_passes(), *_scheduled_passes()])


def planned_pipeline() -> tvm.transform.Sequential:
    """Rewrite call_tir and expose only statically planned storage."""

    return tvm.transform.Sequential(
        [
            relax.transform.CallTIRRewrite(),
            relax.transform.StaticPlanBlockMemory(),
        ]
    )


def _primfunc_symbols(module: tvm.IRModule) -> tuple[str, ...]:
    return tuple(
        global_var.name_hint
        for global_var, function in module.functions_items()
        if isinstance(function, tir.PrimFunc)
    )


def lower_for_static_plan(
    module: tvm.IRModule,
    target: tvm.target.Target,
    *,
    fusetir_transform: Callable[[tvm.IRModule], tvm.IRModule] | None = None,
) -> RelaxLowering:
    """Run only the passes needed to expose a static native launch plan."""

    if not isinstance(module, tvm.IRModule):
        raise StaticLoweringError(
            f"expected tvm.IRModule, found {type(module).__name__}"
        )
    target = tvm.target.Target(target)
    if target.kind.name != "cuda":
        raise StaticLoweringError(f"static Relax target must be CUDA, found {target}")
    try:
        with target, tvm.transform.PassContext(opt_level=3):
            if fusetir_transform is None:
                try:
                    pre_call_rewrite = pre_call_rewrite_pipeline(target)(module)
                except (AssertionError, tvm.TVMError, ValueError, TypeError):
                    pre_call_rewrite = tvm.transform.Sequential(
                        [*_fusetir_passes(fuse_ops=False), *_scheduled_passes()]
                    )(_clone_module(module))
                if _contains_mutable_global_allocations(pre_call_rewrite):
                    pre_call_rewrite = tvm.transform.Sequential(
                        [*_fusetir_passes(fuse_ops=False), *_scheduled_passes()]
                    )(_clone_module(module))
            else:
                fused = tvm.transform.Sequential(_fusetir_passes())(module)
                scheduled = fusetir_transform(fused)
                if not isinstance(scheduled, tvm.IRModule):
                    raise StaticLoweringError(
                        "FuseTIR transform must return a tvm.IRModule, found "
                        f"{type(scheduled).__name__}"
                    )
                pre_call_rewrite = tvm.transform.Sequential(
                    _scheduled_passes()
                )(scheduled)
            planned = planned_pipeline()(pre_call_rewrite)
    except (tvm.TVMError, ValueError, TypeError) as error:
        raise StaticLoweringError(f"static Relax lowering failed: {error}") from error

    pre_symbols = _primfunc_symbols(pre_call_rewrite)
    planned_symbols = _primfunc_symbols(planned)
    if pre_symbols != planned_symbols:
        raise StaticLoweringError(
            "PrimFunc order changed across storage planning: "
            f"before={pre_symbols}, after={planned_symbols}"
        )
    return RelaxLowering(
        target=str(target),
        pre_call_rewrite=pre_call_rewrite,
        planned=planned,
        pre_call_rewrite_json=tvm.ir.save_json(pre_call_rewrite),
        planned_json=tvm.ir.save_json(planned),
        pre_call_rewrite_script=pre_call_rewrite.script(show_meta=True),
        planned_script=planned.script(show_meta=True),
        pre_call_rewrite_primfuncs=pre_symbols,
        planned_primfuncs=planned_symbols,
    )


def _operator_name(call: relax.Call) -> str:
    if isinstance(call.op, tvm.ir.Op):
        return call.op.name
    if isinstance(call.op, tvm.ir.GlobalVar):
        return call.op.name_hint
    return type(call.op).__name__


def _binding_error(name: str, operator: str, detail: str) -> StaticLoweringError:
    return StaticLoweringError(f"binding {name}: {operator}: {detail}")


def _static_shape(expression: Any, where: str, operator: str) -> tuple[int, ...]:
    if not isinstance(expression, relax.ShapeExpr):
        raise _binding_error(
            where,
            operator,
            f"expected ShapeExpr, found {type(expression).__name__}",
        )
    shape: list[int] = []
    for dimension in expression.values:
        if not isinstance(dimension, tir.IntImm):
            raise _binding_error(where, operator, f"dynamic dimension {dimension}")
        value = int(dimension)
        if value <= 0:
            raise _binding_error(where, operator, f"non-positive dimension {value}")
        shape.append(value)
    return tuple(shape)


def _static_tensor_info(
    struct_info: Any,
    where: str,
    operator: str,
) -> tuple[tuple[int, ...], str]:
    if not isinstance(struct_info, relax.TensorStructInfo):
        raise _binding_error(
            where,
            operator,
            f"expected TensorStructInfo, found {type(struct_info).__name__}",
        )
    shape = _static_shape(struct_info.shape, where, operator)
    dtype = str(struct_info.dtype)
    if not dtype:
        raise _binding_error(where, operator, "tensor dtype is unknown")
    return shape, dtype


def _primitive_int(expression: Any, where: str, operator: str) -> int:
    if not (
        isinstance(expression, relax.PrimValue)
        and isinstance(expression.value, tir.IntImm)
    ):
        raise _binding_error(where, operator, "expected a fixed integer")
    return int(expression.value)


def _optional_primitive_int(expression: Any, where: str, operator: str) -> int:
    if isinstance(expression, relax.Tuple) and not expression.fields:
        return 0
    return _primitive_int(expression, where, operator)


def _dtype_imm(expression: Any, where: str, operator: str) -> str:
    if not isinstance(expression, relax.DataTypeImm):
        raise _binding_error(where, operator, "expected a dtype immediate")
    return str(expression.value)


def _string_imm(expression: Any, where: str, operator: str) -> str:
    if not isinstance(expression, relax.StringImm):
        raise _binding_error(where, operator, "expected a string immediate")
    return str(expression.value)


def _tensor_bytes(shape: tuple[int, ...], dtype: str, where: str) -> int:
    runtime_dtype = tvm.DataType(dtype)
    bits = int(runtime_dtype.bits)
    lanes = int(runtime_dtype.lanes)
    if bits <= 0:
        raise StaticLoweringError(f"tensor {where}: dtype {dtype} has no storage")
    return prod(shape) * ((bits + 7) // 8) * lanes


def _constant_bytes(
    constant: relax.Constant,
    where: str,
) -> tuple[tuple[int, ...], str, bytes, str]:
    shape, dtype = _static_tensor_info(constant.struct_info, where, "constant")
    try:
        array = np.asarray(constant.data.numpy())
    except (RuntimeError, ValueError, TypeError, tvm.TVMError) as error:
        raise _binding_error(where, "constant", f"cannot materialize on CPU: {error}") from error
    if tuple(int(value) for value in array.shape) != shape:
        raise _binding_error(where, "constant", "data shape disagrees with StructInfo")
    if str(constant.data.dtype) != dtype:
        raise _binding_error(where, "constant", "data dtype disagrees with StructInfo")
    if array.dtype.hasobject:
        raise _binding_error(where, "constant", "object dtype has no canonical bytes")
    if array.dtype.itemsize > 1 and (
        array.dtype.byteorder == ">"
        or (array.dtype.byteorder == "=" and sys.byteorder == "big")
    ):
        array = array.byteswap().view(array.dtype.newbyteorder("<"))
    payload = np.ascontiguousarray(array).tobytes(order="C")
    expected = _tensor_bytes(shape, dtype, where)
    if len(payload) != expected:
        raise _binding_error(
            where,
            "constant",
            f"canonical data has {len(payload)} bytes, expected {expected}",
        )
    return shape, dtype, payload, hashlib.sha256(payload).hexdigest()


def _extern_detail(call: relax.Call) -> str:
    symbols = (
        [str(call.op.global_symbol)]
        if isinstance(call.op, relax.ExternFunc)
        else []
    )
    symbols.extend(
        str(argument.global_symbol)
        for argument in call.args
        if isinstance(argument, relax.ExternFunc)
    )
    unique = tuple(dict.fromkeys(symbols))
    return f" external={','.join(unique)}" if unique else ""


def extract_relax_plan(
    lowered: RelaxLowering | tvm.IRModule,
    input_count: int,
) -> RelaxPlan:
    """Extract static arenas, tensors, aliases, and ordered PrimFunc calls."""

    module = lowered.planned if isinstance(lowered, RelaxLowering) else lowered
    if not isinstance(module, tvm.IRModule):
        raise StaticLoweringError(
            f"expected RelaxLowering or tvm.IRModule, found {type(module).__name__}"
        )
    try:
        main = module["main"]
    except tvm.TVMError as error:
        raise StaticLoweringError("module has no main function") from error
    if not isinstance(main, relax.Function):
        raise StaticLoweringError("main is not a Relax function")
    if not isinstance(main.body, relax.SeqExpr):
        raise StaticLoweringError(
            f"main body must be SeqExpr, found {type(main.body).__name__}"
        )

    attr_inputs = (
        int(main.attrs["num_input"])
        if main.attrs is not None and "num_input" in main.attrs
        else input_count
    )
    if attr_inputs != input_count:
        raise StaticLoweringError(
            f"main num_input={attr_inputs} does not match input_count={input_count}"
        )
    if input_count < 0 or input_count > len(main.params):
        raise StaticLoweringError(
            f"input_count={input_count} is invalid for {len(main.params)} parameters"
        )

    slots: list[StorageSlot] = []
    tensors: list[TensorValue] = []
    calls: list[DirectCall] = []
    tensor_by_var: dict[relax.Var, int] = {}
    storage_by_var: dict[relax.Var, int] = {}
    tuple_by_var: dict[relax.Var, tuple[tuple[str, Any], ...]] = {}
    constant_by_object: dict[relax.Constant, int] = {}
    dedicated_allocations: list[int] = []

    def add_tensor(**fields: Any) -> int:
        tensor_id = len(tensors)
        tensors.append(TensorValue(id=tensor_id, **fields))
        return tensor_id

    def register_constant(
        constant: relax.Constant,
        name_hint: str | None = None,
    ) -> int:
        if constant in constant_by_object:
            return constant_by_object[constant]
        name = name_hint or f"inline_constant_{len(constant_by_object)}"
        shape, dtype, payload, digest = _constant_bytes(constant, name)
        tensor_id = add_tensor(
            name=name,
            kind="constant",
            shape=shape,
            dtype=dtype,
            constant_source="inline",
            constant_data=payload,
            constant_sha256=digest,
            constant_encoding="little-endian-c-order",
        )
        constant_by_object[constant] = tensor_id
        return tensor_id

    for parameter_index, parameter in enumerate(main.params):
        shape, dtype = _static_tensor_info(
            parameter.struct_info,
            f"parameter {parameter.name_hint}",
            "tensor",
        )
        is_input = parameter_index < input_count
        tensor_id = add_tensor(
            name=parameter.name_hint,
            kind="input" if is_input else "constant",
            parameter_index=(
                parameter_index if is_input else parameter_index - input_count
            ),
            shape=shape,
            dtype=dtype,
            constant_source=None if is_input else "parameter",
        )
        tensor_by_var[parameter] = tensor_id

    for block in main.body.blocks:
        if not isinstance(block, relax.BindingBlock):
            raise StaticLoweringError(
                f"main contains unsupported block {type(block).__name__}"
            )
        for binding in block.bindings:
            if not isinstance(binding, relax.VarBinding):
                raise StaticLoweringError(
                    f"main contains unsupported binding {type(binding).__name__}"
                )
            variable = binding.var
            value = binding.value
            name = variable.name_hint

            if isinstance(value, relax.Constant):
                tensor_by_var[variable] = register_constant(value, name)
                continue

            if isinstance(value, relax.Var):
                if value in tensor_by_var:
                    tensor_by_var[variable] = tensor_by_var[value]
                elif value in storage_by_var:
                    storage_by_var[variable] = storage_by_var[value]
                elif value in tuple_by_var:
                    tuple_by_var[variable] = tuple_by_var[value]
                else:
                    raise StaticLoweringError(
                        f"binding {name}: unresolved variable {value.name_hint}"
                    )
                continue

            if isinstance(value, relax.Tuple):
                tuple_by_var[variable] = tuple(
                    _tuple_reference(field, tensor_by_var, tuple_by_var, name)
                    for field in value.fields
                )
                continue

            if isinstance(value, relax.TupleGetItem):
                reference = _tuple_get_item_reference(
                    value, tensor_by_var, tuple_by_var, name
                )
                if reference[0] == "tensor":
                    tensor_by_var[variable] = reference[1]
                else:
                    tuple_by_var[variable] = reference[1]
                continue

            if not isinstance(value, relax.Call):
                raise StaticLoweringError(
                    f"binding {name}: unsupported expression {type(value).__name__}"
                )

            operator = _operator_name(value)
            reshape_args = value.args
            direct_vm_reshape = (
                isinstance(value.op, relax.ExternFunc)
                and str(value.op.global_symbol) == "vm.builtin.reshape"
            )
            packed_vm_reshape = (
                operator in {"relax.call_packed", "relax.call_pure_packed"}
                and bool(value.args)
                and isinstance(value.args[0], relax.ExternFunc)
                and str(value.args[0].global_symbol) == "vm.builtin.reshape"
            )
            if direct_vm_reshape or packed_vm_reshape:
                operator = "vm.builtin.reshape"
                if packed_vm_reshape:
                    reshape_args = value.args[1:]
            if operator == "relax.memory.alloc_storage":
                if len(value.args) != 4:
                    raise _binding_error(name, operator, "expected four arguments")
                byte_shape = _static_shape(value.args[0], name, operator)
                if len(byte_shape) != 1:
                    raise _binding_error(name, operator, "storage size must be scalar")
                slot_id = len(slots)
                slots.append(
                    StorageSlot(
                        id=slot_id,
                        name=name,
                        bytes=byte_shape[0],
                        device_index=_primitive_int(value.args[1], name, operator),
                        scope=_string_imm(value.args[2], name, operator),
                        dtype=_dtype_imm(value.args[3], name, operator),
                        escapes=False,
                    )
                )
                storage_by_var[variable] = slot_id
                continue

            if operator == "relax.memory.alloc_tensor":
                if len(value.args) != 4:
                    raise _binding_error(name, operator, "expected four arguments")
                storage_var = value.args[0]
                if not isinstance(storage_var, relax.Var) or storage_var not in storage_by_var:
                    raise _binding_error(name, operator, "unresolved storage variable")
                slot_id = storage_by_var[storage_var]
                offset = _primitive_int(value.args[1], name, operator)
                shape = _static_shape(value.args[2], name, operator)
                dtype = _dtype_imm(value.args[3], name, operator)
                _check_tensor_bounds(slots[slot_id], offset, shape, dtype, name)
                tensor_id = add_tensor(
                    name=name,
                    kind="workspace",
                    storage_slot_id=slot_id,
                    offset=offset,
                    shape=shape,
                    dtype=dtype,
                )
                tensor_by_var[variable] = tensor_id
                continue

            if operator == "relax.builtin.alloc_tensor":
                if len(value.args) not in (3, 4):
                    raise _binding_error(name, operator, "expected three or four arguments")
                shape = _static_shape(value.args[0], name, operator)
                dtype = _dtype_imm(value.args[1], name, operator)
                device_index = _primitive_int(value.args[2], name, operator)
                scope = (
                    _string_imm(value.args[3], name, operator)
                    if len(value.args) == 4
                    else "global"
                )
                slot_id = len(slots)
                slots.append(
                    StorageSlot(
                        id=slot_id,
                        name=f"{name}_storage",
                        bytes=_tensor_bytes(shape, dtype, name),
                        device_index=device_index,
                        scope=scope,
                        dtype=dtype,
                        escapes=False,
                    )
                )
                tensor_id = add_tensor(
                    name=name,
                    kind="workspace",
                    storage_slot_id=slot_id,
                    offset=0,
                    shape=shape,
                    dtype=dtype,
                )
                tensor_by_var[variable] = tensor_id
                dedicated_allocations.append(tensor_id)
                continue

            if operator == "relax.memory.view":
                if len(value.args) != 4:
                    raise _binding_error(name, operator, "expected four arguments")
                source_expr = value.args[0]
                if isinstance(source_expr, relax.Var) and source_expr in tensor_by_var:
                    source_id = tensor_by_var[source_expr]
                elif isinstance(source_expr, relax.Constant):
                    source_id = register_constant(source_expr)
                else:
                    raise _binding_error(name, operator, "unresolved tensor source")
                source = tensors[source_id]
                shape, dtype = _static_tensor_info(variable.struct_info, name, operator)
                relative_offset = _optional_primitive_int(value.args[3], name, operator)
                if relative_offset < 0:
                    raise _binding_error(name, operator, "negative relative byte offset")
                view_bytes = _tensor_bytes(shape, dtype, name)
                source_bytes = _tensor_bytes(source.shape, source.dtype, source.name)
                if relative_offset + view_bytes > source_bytes:
                    raise _binding_error(
                        name,
                        operator,
                        f"view ends at {relative_offset + view_bytes}, "
                        f"source has {source_bytes} bytes",
                    )
                base_id = _base_tensor_id(tensors, source_id)
                base = tensors[base_id]
                absolute_offset = source.offset + relative_offset
                base_bytes = _tensor_bytes(base.shape, base.dtype, base.name)
                if not (
                    base.offset <= absolute_offset
                    and absolute_offset + view_bytes <= base.offset + base_bytes
                ):
                    raise _binding_error(name, operator, "view exceeds base tensor bounds")
                tensor_by_var[variable] = add_tensor(
                    name=name,
                    kind="alias",
                    alias_of=base_id,
                    offset=absolute_offset,
                    shape=shape,
                    dtype=dtype,
                )
                continue

            if operator == "relax.memory.ensure_zero_offset":
                if len(value.args) != 1:
                    raise _binding_error(name, operator, "expected one argument")
                source_expr = value.args[0]
                if not isinstance(source_expr, relax.Var) or source_expr not in tensor_by_var:
                    raise _binding_error(name, operator, "unresolved tensor source")
                source_id = tensor_by_var[source_expr]
                source = tensors[source_id]
                ensured_shape, ensured_dtype = _static_tensor_info(
                    variable.struct_info, name, operator
                )
                if (ensured_shape, ensured_dtype) != (source.shape, source.dtype):
                    raise _binding_error(name, operator, "result changes tensor type")
                alignment = TVM_RUNTIME_ALLOC_ALIGNMENT
                if source.offset % alignment:
                    raise _binding_error(
                        name,
                        operator,
                        f"raw pointer offset {source.offset} is not dtype alignment {alignment}",
                    )
                tensor_by_var[variable] = source_id
                continue

            if operator in {"relax.reshape", "vm.builtin.reshape"}:
                if len(reshape_args) != 2:
                    raise _binding_error(name, operator, "expected two arguments")
                source_var = reshape_args[0]
                if not isinstance(source_var, relax.Var) or source_var not in tensor_by_var:
                    raise _binding_error(name, operator, "unresolved tensor source")
                source_id = tensor_by_var[source_var]
                source = tensors[source_id]
                shape = _static_shape(reshape_args[1], name, operator)
                dtype = str(variable.struct_info.dtype)
                if dtype != source.dtype:
                    raise _binding_error(
                        name,
                        operator,
                        f"reshape dtype changes from {source.dtype} to {dtype}",
                    )
                if _tensor_bytes(shape, dtype, name) != _tensor_bytes(
                    source.shape, source.dtype, source.name
                ):
                    raise _binding_error(name, operator, "reshape changes tensor byte size")
                base_id = _base_tensor_id(tensors, source_id)
                tensor_by_var[variable] = add_tensor(
                    name=name,
                    kind="alias",
                    alias_of=base_id,
                    offset=source.offset,
                    shape=shape,
                    dtype=dtype,
                )
                continue

            if isinstance(value.op, tvm.ir.GlobalVar):
                try:
                    callee = module[value.op]
                except tvm.TVMError as error:
                    raise _binding_error(name, operator, "unresolved GlobalVar") from error
                if not isinstance(callee, tir.PrimFunc):
                    raise _binding_error(name, operator, "callee is not a PrimFunc")
                arguments = tuple(
                    _call_argument(
                        argument,
                        tensors,
                        tensor_by_var,
                        register_constant,
                        name,
                        operator,
                    )
                    for argument in value.args
                )
                calls.append(DirectCall(operator, arguments))
                continue

            raise _binding_error(
                name,
                operator,
                f"forbidden residual operation{_extern_detail(value)}",
            )

    output_ids = _output_tensor_ids(
        main.body.body,
        tensor_by_var,
        tuple_by_var,
        "main return",
    )
    if not output_ids:
        raise StaticLoweringError("main return does not contain a tensor")

    output_bases = {_base_tensor_id(tensors, tensor_id) for tensor_id in output_ids}
    for tensor_id in dedicated_allocations:
        if tensor_id not in output_bases:
            tensor = tensors[tensor_id]
            raise _binding_error(
                tensor.name,
                "relax.builtin.alloc_tensor",
                "dedicated allocation is not a function output",
            )

    for tensor_id in output_ids:
        base_id = _base_tensor_id(tensors, tensor_id)
        base = tensors[base_id]
        if base.kind == "workspace":
            tensors[base_id] = replace(base, kind="output")
        slot_id = base.storage_slot_id
        if slot_id is not None:
            slots[slot_id] = replace(slots[slot_id], escapes=True)

    return RelaxPlan(
        storage_slots=tuple(slots),
        tensors=tuple(tensors),
        calls=tuple(calls),
        output_ids=output_ids,
    )


def _tuple_reference(
    expression: Any,
    tensor_by_var: dict[relax.Var, int],
    tuple_by_var: dict[relax.Var, tuple[tuple[str, Any], ...]],
    where: str,
) -> tuple[str, Any]:
    if isinstance(expression, relax.Var):
        if expression in tensor_by_var:
            return "tensor", tensor_by_var[expression]
        if expression in tuple_by_var:
            return "tuple", tuple_by_var[expression]
    raise StaticLoweringError(f"binding {where}: unresolved tuple field {expression}")


def _tuple_get_item_reference(
    expression: relax.TupleGetItem,
    tensor_by_var: dict[relax.Var, int],
    tuple_by_var: dict[relax.Var, tuple[tuple[str, Any], ...]],
    where: str,
) -> tuple[str, Any]:
    source = expression.tuple_value
    if not isinstance(source, relax.Var) or source not in tuple_by_var:
        raise StaticLoweringError(f"binding {where}: unresolved tuple source")
    fields = tuple_by_var[source]
    index = int(expression.index)
    if index < 0 or index >= len(fields):
        raise StaticLoweringError(f"binding {where}: tuple index {index} is out of bounds")
    return fields[index]


def _call_argument(
    expression: Any,
    tensors: list[TensorValue],
    tensor_by_var: dict[relax.Var, int],
    register_constant: Any,
    where: str,
    operator: str,
) -> CallArgument:
    if isinstance(expression, relax.Var) and expression in tensor_by_var:
        tensor_id = tensor_by_var[expression]
        if tensor_id >= len(tensors):
            raise _binding_error(where, operator, "tensor argument is out of bounds")
        return CallArgument(kind="tensor", tensor_id=tensor_id)
    if isinstance(expression, relax.PrimValue) and isinstance(
        expression.value, (tir.IntImm, tir.FloatImm)
    ):
        return CallArgument(
            kind="scalar",
            scalar_dtype=str(expression.value.dtype),
            scalar_value=expression.value.value,
        )
    if isinstance(expression, relax.Constant):
        return CallArgument(kind="tensor", tensor_id=register_constant(expression))
    raise _binding_error(
        where,
        operator,
        f"unsupported flattened argument {type(expression).__name__}",
    )


def _check_tensor_bounds(
    slot: StorageSlot,
    offset: int,
    shape: tuple[int, ...],
    dtype: str,
    where: str,
) -> None:
    if offset < 0:
        raise StaticLoweringError(f"tensor {where}: negative storage offset {offset}")
    size = _tensor_bytes(shape, dtype, where)
    if offset + size > slot.bytes:
        raise StaticLoweringError(
            f"tensor {where}: range [{offset}, {offset + size}) exceeds "
            f"storage {slot.name} size {slot.bytes}"
        )


def _output_tensor_ids(
    expression: Any,
    tensor_by_var: dict[relax.Var, int],
    tuple_by_var: dict[relax.Var, tuple[tuple[str, Any], ...]],
    where: str,
) -> tuple[int, ...]:
    if isinstance(expression, relax.Var):
        if expression in tensor_by_var:
            return (tensor_by_var[expression],)
        if expression in tuple_by_var:
            return _flatten_tuple_reference(tuple_by_var[expression])
    if isinstance(expression, relax.Tuple):
        result: list[int] = []
        for field in expression.fields:
            result.extend(_output_tensor_ids(field, tensor_by_var, tuple_by_var, where))
        return tuple(result)
    if isinstance(expression, relax.TupleGetItem):
        reference = _tuple_get_item_reference(
            expression, tensor_by_var, tuple_by_var, where
        )
        return (
            (reference[1],)
            if reference[0] == "tensor"
            else _flatten_tuple_reference(reference[1])
        )
    raise StaticLoweringError(
        f"{where}: unsupported output expression {type(expression).__name__}"
    )


def _flatten_tuple_reference(fields: tuple[tuple[str, Any], ...]) -> tuple[int, ...]:
    result: list[int] = []
    for kind, value in fields:
        if kind == "tensor":
            result.append(value)
        else:
            result.extend(_flatten_tuple_reference(value))
    return tuple(result)


def _base_tensor_id(tensors: list[TensorValue], tensor_id: int) -> int:
    visited: set[int] = set()
    while tensors[tensor_id].alias_of is not None:
        if tensor_id in visited:
            raise StaticLoweringError(f"tensor alias cycle at id {tensor_id}")
        visited.add(tensor_id)
        tensor_id = tensors[tensor_id].alias_of  # type: ignore[assignment]
    return tensor_id
