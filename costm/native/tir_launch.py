"""Structural extraction of direct CUDA launch templates from scheduled TIR."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
import struct
from typing import Any

import tvm
from tvm import tir
from tvm.tir.build import split_host_device_mods

from .relax_plan import (
    TVM_RUNTIME_ALLOC_ALIGNMENT,
    CallArgument,
    DirectCall,
    RelaxLowering,
    RelaxPlan,
    TensorValue,
)
from .schema import ArgumentKind, ArgumentRecord, KernelRecord


_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1
_DYNAMIC_SHARED_TAG = "tir.use_dyn_shared_memory"
_STATEFUL_MODULE_ATTRS = frozenset(
    {"constants", "const_name_to_constant", "device_contexts", "external_mods"}
)
_LAUNCH_TAGS = frozenset(
    {
        "blockIdx.x",
        "blockIdx.y",
        "blockIdx.z",
        "threadIdx.x",
        "threadIdx.y",
        "threadIdx.z",
        _DYNAMIC_SHARED_TAG,
    }
)
_DEVICE_MATH_EXTERN_SYMBOLS = frozenset(
    {
        "__expf",
        "__log10f",
        "__log2f",
        "__logf",
        "__powf",
        "__sincosf",
        "__sinf",
        "__cosf",
        "acos",
        "acosf",
        "acosh",
        "acoshf",
        "asin",
        "asinf",
        "asinh",
        "asinhf",
        "atan",
        "atan2",
        "atan2f",
        "atanf",
        "atanh",
        "atanhf",
        "ceil",
        "ceilf",
        "cos",
        "cosf",
        "cosh",
        "coshf",
        "erf",
        "erff",
        "exp",
        "exp2",
        "exp2f",
        "expf",
        "floor",
        "floorf",
        "log",
        "log10",
        "log10f",
        "log2",
        "log2f",
        "logf",
        "pow",
        "powf",
        "round",
        "roundf",
        "sin",
        "sinf",
        "sinh",
        "sinhf",
        "sqrt",
        "sqrtf",
        "tan",
        "tanf",
        "tanh",
        "tanhf",
        "trunc",
        "truncf",
    }
)


class TirLaunchError(RuntimeError):
    """A reachable PrimFunc cannot be represented as one native CUDA launch."""


@dataclass(frozen=True)
class LaunchTemplate:
    """One context-independent CUDA ABI shared by logical call instances."""

    id: int
    logical_symbol: str
    device_symbol: str
    raw_parameter_order: tuple[int, ...]
    raw_parameter_dtypes: tuple[str, ...]
    raw_parameter_alignments: tuple[int, ...]
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_bytes: int
    device_module: tvm.IRModule
    target: tvm.target.Target


@dataclass(frozen=True)
class LaunchExtraction:
    """Unique launch templates plus schema records in Relax call order."""

    templates: tuple[LaunchTemplate, ...]
    instances: tuple[KernelRecord, ...]
    arguments: tuple[ArgumentRecord, ...]
    instance_template_ids: tuple[int, ...]


@dataclass(frozen=True)
class _BufferContract:
    shape: tuple[int, ...]
    dtype: str
    required_bytes: int
    alignment: int


@dataclass(frozen=True)
class _TemplateBuild:
    template: LaunchTemplate
    source_vars: tuple[tir.Var, ...]
    logical_buffers: tuple[_BufferContract | None, ...]
    raw_device_buffers: tuple[_BufferContract | None, ...]
    launch_tags: tuple[str, ...]
    launch_args: tuple[tir.PrimExpr, ...]


@tvm.instrument.pass_instrument
class _BoundaryCapture:
    """Capture the last direct host ABI before MakePackedAPI rewrites it."""

    def __init__(self) -> None:
        self.after_merge: tvm.IRModule | None = None

    def run_after_pass(self, module: tvm.IRModule, info: Any) -> None:
        if info.name == "tir.MergeSharedMemoryAllocations":
            self.after_merge = tvm.ir.load_json(tvm.ir.save_json(module))


def extract_launches(
    lowered: RelaxLowering | tvm.IRModule,
    logical_plan: RelaxPlan,
    target: tvm.target.Target | str | None = None,
    *,
    module_id: int = 0,
) -> LaunchExtraction:
    """Extract reachable templates and instantiate every logical direct call."""

    module, inferred_target = _input_module(lowered)
    if not isinstance(logical_plan, RelaxPlan):
        raise TirLaunchError(
            f"expected RelaxPlan, found {type(logical_plan).__name__}"
        )
    if isinstance(module_id, bool) or not isinstance(module_id, int):
        raise TirLaunchError(f"module_id must be an integer, found {module_id!r}")
    if module_id < 0 or module_id > _UINT32_MAX:
        raise TirLaunchError(f"module_id is outside uint32: {module_id}")

    bound_target, device_target = _requested_target(target, inferred_target)
    _reject_forbidden_state(module, "input module")
    _validate_prebound_targets(module, bound_target)

    _validate_tensor_table(logical_plan)
    calls_by_symbol: dict[str, list[tuple[int, DirectCall]]] = {}
    symbol_order: list[str] = []
    for call_index, call in enumerate(logical_plan.calls):
        if not isinstance(call, DirectCall):
            raise TirLaunchError(
                f"logical call {call_index} must be DirectCall, "
                f"found {type(call).__name__}"
            )
        if not isinstance(call.global_symbol, str) or not call.global_symbol:
            raise TirLaunchError(f"logical call {call_index} has no global symbol")
        if call.global_symbol not in calls_by_symbol:
            calls_by_symbol[call.global_symbol] = []
            symbol_order.append(call.global_symbol)
        calls_by_symbol[call.global_symbol].append((call_index, call))

    builds: dict[str, _TemplateBuild] = {}
    templates: list[LaunchTemplate] = []
    for template_id, symbol in enumerate(symbol_order):
        rows = calls_by_symbol[symbol]
        representative = rows[0][1]
        for call_index, call in rows[1:]:
            if len(call.arguments) != len(representative.arguments):
                raise TirLaunchError(
                    f"logical call {call_index} to {symbol} has "
                    f"{len(call.arguments)} arguments; expected "
                    f"{len(representative.arguments)}"
                )
        global_var, function = _resolve_called_primfunc(module, symbol)
        build = _extract_template(
            global_var,
            function,
            representative,
            bound_target,
            device_target,
            module.attrs,
            template_id,
        )
        builds[symbol] = build
        templates.append(build.template)

    instances: list[KernelRecord] = []
    arguments: list[ArgumentRecord] = []
    instance_template_ids: list[int] = []
    for kernel_id, call in enumerate(logical_plan.calls):
        build = builds[call.global_symbol]
        grid, block, shared_bytes = _evaluate_geometry(build, call.arguments)
        template = build.template
        if (grid, block, shared_bytes) != (
            template.grid,
            template.block,
            template.shared_bytes,
        ):
            raise TirLaunchError(
                f"repeated call {kernel_id} to {call.global_symbol} changes fixed "
                "launch geometry"
            )
        first_argument = len(arguments)
        arguments.extend(_instantiate_arguments(build, call, logical_plan))
        instances.append(
            KernelRecord(
                id=kernel_id,
                module_id=module_id,
                symbol=template.device_symbol,
                grid=grid,
                block=block,
                shared_bytes=shared_bytes,
                argument_first=first_argument,
                argument_count=len(arguments) - first_argument,
            )
        )
        instance_template_ids.append(template.id)

    return LaunchExtraction(
        templates=tuple(templates),
        instances=tuple(instances),
        arguments=tuple(arguments),
        instance_template_ids=tuple(instance_template_ids),
    )


def _input_module(
    lowered: RelaxLowering | tvm.IRModule,
) -> tuple[tvm.IRModule, str | None]:
    if isinstance(lowered, RelaxLowering):
        return lowered.pre_call_rewrite, lowered.target
    if isinstance(lowered, tvm.IRModule):
        return lowered, None
    raise TirLaunchError(
        f"expected RelaxLowering or tvm.IRModule, found {type(lowered).__name__}"
    )


def _requested_target(
    requested: tvm.target.Target | str | None,
    inferred: str | None,
) -> tuple[tvm.target.Target, tvm.target.Target]:
    try:
        if requested is None:
            candidate = tvm.target.Target(inferred or "cuda -arch=sm_70")
            if candidate.host is None:
                candidate = tvm.target.Target(candidate, host="llvm")
        else:
            candidate = tvm.target.Target(requested)
    except (tvm.TVMError, ValueError, TypeError) as error:
        raise TirLaunchError(f"invalid launch target: {error}") from error

    if candidate.kind.name != "cuda":
        raise TirLaunchError(f"launch target must be CUDA, found {candidate}")
    arch = str(candidate.attrs.get("arch", ""))
    if arch not in ("sm_70", "sm_89"):
        raise TirLaunchError(
            f"launch target must use arch sm_70 or sm_89, found {arch or candidate}"
        )
    if candidate.host is None:
        raise TirLaunchError("launch target must declare an LLVM host target")
    if candidate.host.kind.name != "llvm":
        raise TirLaunchError(
            f"launch target host must be LLVM, found {candidate.host}"
        )

    device = _device_only_target(candidate)
    if inferred is not None:
        try:
            inferred_target = tvm.target.Target(inferred)
        except (tvm.TVMError, ValueError, TypeError) as error:
            raise TirLaunchError(f"invalid lowering target {inferred!r}: {error}") from error
        _require_compatible_target(
            inferred_target,
            candidate,
            "RelaxLowering target",
            require_matching_host=False,
        )
    return candidate, device


def _device_only_target(target: tvm.target.Target) -> tvm.target.Target:
    exported = dict(target.export())
    exported.pop("host", None)
    return tvm.target.Target(exported)


def _require_compatible_target(
    actual: tvm.target.Target | str,
    requested: tvm.target.Target,
    label: str,
    *,
    require_matching_host: bool,
) -> None:
    try:
        actual_target = tvm.target.Target(actual)
    except (tvm.TVMError, ValueError, TypeError) as error:
        raise TirLaunchError(f"{label} is not a valid TVM target: {actual!r}") from error
    actual_device = _device_only_target(actual_target)
    requested_device = _device_only_target(requested)
    if str(actual_device) != str(requested_device):
        raise TirLaunchError(
            f"{label} {actual_target} does not match requested target {requested_device}"
        )
    if actual_target.host is not None:
        if requested.host is None or str(actual_target.host) != str(requested.host):
            raise TirLaunchError(
                f"{label} host {actual_target.host} does not match requested host "
                f"{requested.host}"
            )
    elif require_matching_host:
        raise TirLaunchError(f"{label} is missing the requested LLVM host target")


def _validate_prebound_targets(
    module: tvm.IRModule,
    requested: tvm.target.Target,
) -> None:
    if module.attrs is not None:
        for key in ("target", "device_target"):
            if key in module.attrs:
                _require_compatible_target(
                    module.attrs[key],
                    requested,
                    f"prebound module attr {key}",
                    require_matching_host=False,
                )
    for global_var, function in module.functions_items():
        if (
            isinstance(function, tir.PrimFunc)
            and function.attrs is not None
            and "target" in function.attrs
        ):
            _require_compatible_target(
                function.attrs["target"],
                requested,
                f"prebound PrimFunc {global_var.name_hint} target",
                require_matching_host=False,
            )


def _validate_tensor_table(plan: RelaxPlan) -> None:
    for index, slot in enumerate(plan.storage_slots):
        if slot.id != index:
            raise TirLaunchError(
                f"storage slot IDs must be contiguous: index {index} contains ID {slot.id}"
            )
        if isinstance(slot.bytes, bool) or not isinstance(slot.bytes, int):
            raise TirLaunchError(f"storage slot {index} bytes is not an integer")
        if slot.bytes <= 0 or slot.bytes > _UINT64_MAX:
            raise TirLaunchError(
                f"storage slot {index} bytes must be in uint64 and positive: {slot.bytes}"
            )
    for index, tensor in enumerate(plan.tensors):
        if tensor.id != index:
            raise TirLaunchError(
                f"tensor IDs must be contiguous: index {index} contains ID {tensor.id}"
            )
        if isinstance(tensor.offset, bool) or not isinstance(tensor.offset, int):
            raise TirLaunchError(f"tensor {index} offset is not an integer")
        if tensor.offset < 0:
            raise TirLaunchError(f"tensor {index} has negative offset {tensor.offset}")
        tensor_bytes = _tensor_bytes(tensor, f"tensor {index}")
        slot_id = tensor.storage_slot_id
        if slot_id is not None:
            if (
                isinstance(slot_id, bool)
                or not isinstance(slot_id, int)
                or slot_id < 0
                or slot_id >= len(plan.storage_slots)
            ):
                raise TirLaunchError(
                    f"tensor {index} refers to missing storage slot {slot_id}"
                )
            slot = plan.storage_slots[slot_id]
            end = tensor.offset + tensor_bytes
            if end > slot.bytes:
                raise TirLaunchError(
                    f"tensor {index} range [{tensor.offset}, {end}) exceeds "
                    f"slot {slot_id} bytes {slot.bytes}"
                )
        if tensor.alias_of is not None:
            base_id = tensor.alias_of
            if (
                isinstance(base_id, bool)
                or not isinstance(base_id, int)
                or base_id < 0
                or base_id >= len(plan.tensors)
                or base_id == index
            ):
                raise TirLaunchError(
                    f"tensor {index} has invalid alias base {base_id}"
                )
            base = plan.tensors[base_id]
            base_bytes = _tensor_bytes(base, f"tensor {base_id}")
            if not (
                base.offset <= tensor.offset
                and tensor.offset + tensor_bytes <= base.offset + base_bytes
            ):
                raise TirLaunchError(
                    f"tensor {index} alias range exceeds base tensor {base_id} bounds"
                )


def _resolve_called_primfunc(
    module: tvm.IRModule,
    symbol: str,
) -> tuple[tvm.ir.GlobalVar, tir.PrimFunc]:
    try:
        global_var = module.get_global_var(symbol)
    except (tvm.TVMError, ValueError) as error:
        raise TirLaunchError(f"called PrimFunc missing: {symbol}") from error
    function = module[global_var]
    if not isinstance(function, tir.PrimFunc):
        raise TirLaunchError(
            f"called symbol {symbol} is {type(function).__name__}, not PrimFunc"
        )
    return global_var, function


def _extract_template(
    global_var: tvm.ir.GlobalVar,
    function: tir.PrimFunc,
    representative: DirectCall,
    target: tvm.target.Target,
    device_target: tvm.target.Target,
    module_attrs: Any,
    template_id: int,
) -> _TemplateBuild:
    symbol = representative.global_symbol
    if len(function.params) != len(representative.arguments):
        raise TirLaunchError(
            f"{symbol}: Relax arguments={len(representative.arguments)} do not match "
            f"PrimFunc parameters={len(function.params)}"
        )
    existing_symbol = (
        str(function.attrs["global_symbol"])
        if function.attrs is not None and "global_symbol" in function.attrs
        else None
    )
    if existing_symbol is not None and existing_symbol != symbol:
        raise TirLaunchError(
            f"{symbol}: PrimFunc global_symbol is {existing_symbol}, expected {symbol}"
        )
    _reject_ambiguous_sources(function, symbol)
    logical_buffers = _logical_buffer_contracts(function, symbol)
    _reject_forbidden_state(
        tvm.IRModule({global_var: function}, attrs=module_attrs), symbol
    )

    function = function.with_attr("global_symbol", symbol)
    isolated = tvm.IRModule({global_var: function}, attrs=module_attrs)
    bound = tir.transform.BindTarget(target)(isolated)
    capture = _BoundaryCapture()
    try:
        with target, tvm.transform.PassContext(opt_level=3, instruments=[capture]):
            fully_lowered = tir.get_default_tir_pipeline(target)(bound)
    except (tvm.TVMError, ValueError, TypeError) as error:
        raise TirLaunchError(f"{symbol}: default TIR lowering failed: {error}") from error
    if capture.after_merge is None:
        raise TirLaunchError(
            f"{symbol}: default pipeline did not reach MergeSharedMemoryAllocations"
        )

    metadata_input = _retarget_split_host(capture.after_merge, symbol)
    try:
        metadata = tir.transform.LowerDeviceKernelLaunch()(metadata_input)
    except tvm.TVMError as error:
        raise TirLaunchError(
            f"{symbol}: LowerDeviceKernelLaunch metadata fork failed: {error}"
        ) from error
    metadata_host, metadata_devices = split_host_device_mods(metadata)
    metadata_target, metadata_device_mod = _single_device_module(
        metadata_devices, symbol, "metadata"
    )
    _require_compatible_target(
        metadata_target,
        target,
        f"{symbol}: metadata device target",
        require_matching_host=False,
    )
    metadata_device_var, metadata_device = _single_device_function(
        metadata_device_mod, symbol, "SplitHostDevice"
    )
    device_symbol = _required_string_attr(
        metadata_device, "global_symbol", symbol
    )
    if device_symbol != metadata_device_var.name_hint:
        raise TirLaunchError(
            f"{symbol}: device global_symbol {device_symbol} does not match "
            f"GlobalVar {metadata_device_var.name_hint}"
        )

    try:
        host_function = metadata_host[symbol]
    except tvm.TVMError as error:
        raise TirLaunchError(f"{symbol}: split host wrapper is missing") from error
    if not isinstance(host_function, tir.PrimFunc):
        raise TirLaunchError(f"{symbol}: split host wrapper is not PrimFunc")
    if host_function.attrs is None or "target" not in host_function.attrs:
        raise TirLaunchError(f"{symbol}: split host wrapper has no target")
    if str(host_function.attrs["target"]) != str(target.host):
        raise TirLaunchError(
            f"{symbol}: split host target {host_function.attrs['target']} does not "
            f"match requested host {target.host}"
        )

    tags = _launch_tags(metadata_device, symbol)
    packed_calls = _packed_launches(host_function, device_symbol)
    if len(packed_calls) != 1:
        raise TirLaunchError(
            f"{symbol}: expected exactly one host launch of {device_symbol}; "
            f"found {len(packed_calls)}"
        )
    packed_call = packed_calls[0]
    raw_count = len(metadata_device.params)
    expected_call_args = 1 + raw_count + len(tags)
    if len(packed_call.args) != expected_call_args:
        raise TirLaunchError(
            f"{symbol}: packed launch has {len(packed_call.args)} arguments; "
            f"expected {expected_call_args}"
        )

    source_vars, source_alignments = _host_sources(host_function, symbol)
    raw_args = packed_call.args[1 : 1 + raw_count]
    raw_order: list[int] = []
    for raw_index, (raw_arg, device_param) in enumerate(
        zip(raw_args, metadata_device.params, strict=True)
    ):
        if not isinstance(raw_arg, tir.Var):
            raise TirLaunchError(
                f"{symbol}: raw argument {raw_index} is "
                f"{type(raw_arg).__name__}, not a direct source Var"
            )
        matches = [
            logical_index
            for logical_index, source in enumerate(source_vars)
            if raw_arg.same_as(source)
        ]
        if len(matches) != 1:
            raise TirLaunchError(
                f"{symbol}: raw argument {raw_index} maps ambiguously to "
                f"logical parameters {matches}"
            )
        if str(raw_arg.dtype) != str(device_param.dtype):
            raise TirLaunchError(
                f"{symbol}: raw argument {raw_index} dtype {raw_arg.dtype} "
                f"does not match device parameter {device_param.dtype}"
            )
        logical_index = matches[0]
        raw_order.append(logical_index)

    _, final_devices = split_host_device_mods(fully_lowered)
    final_target, unfinalized_device_mod = _single_device_module(
        final_devices, symbol, "final"
    )
    _require_compatible_target(
        final_target,
        target,
        f"{symbol}: final device target",
        require_matching_host=False,
    )
    if str(final_target) != str(device_target):
        raise TirLaunchError(
            f"{symbol}: final target {final_target} does not equal requested "
            f"device target {device_target}"
        )
    try:
        with final_target, tvm.transform.PassContext(opt_level=3):
            final_device_mod = tir.pipeline.finalize_device_passes()(
                unfinalized_device_mod
            )
    except (tvm.TVMError, ValueError, TypeError) as error:
        raise TirLaunchError(
            f"{symbol}: device finalization failed: {error}"
        ) from error
    final_device_var, final_device = _single_device_function(
        final_device_mod, symbol, "final"
    )
    final_symbol = _required_string_attr(final_device, "global_symbol", symbol)
    if (
        final_device_var.name_hint != metadata_device_var.name_hint
        or final_symbol != device_symbol
    ):
        raise TirLaunchError(f"{symbol}: host/device symbol changed in final pipeline")
    metadata_dtypes = tuple(str(param.dtype) for param in metadata_device.params)
    final_dtypes = tuple(str(param.dtype) for param in final_device.params)
    if final_dtypes != metadata_dtypes:
        raise TirLaunchError(f"{symbol}: raw device ABI changed in final pipeline")
    if _launch_tags(final_device, symbol) != tags:
        raise TirLaunchError(f"{symbol}: launch tags changed in final pipeline")
    if str(final_target) != str(metadata_target):
        raise TirLaunchError(f"{symbol}: device target changed in final pipeline")
    _reject_forbidden_state(final_device_mod, symbol)

    raw_device_buffers = _final_buffer_contracts(final_device, symbol)
    raw_alignments: list[int] = []
    for raw_index, logical_index in enumerate(raw_order):
        logical_buffer = logical_buffers[logical_index]
        device_buffer = raw_device_buffers[raw_index]
        raw_dtype = final_dtypes[raw_index]
        if raw_dtype == "handle":
            if logical_buffer is None or device_buffer is None:
                raise TirLaunchError(
                    f"{symbol}: raw pointer {raw_index} has no complete TIR Buffer "
                    "descriptor"
                )
            if logical_buffer.dtype != device_buffer.dtype:
                raise TirLaunchError(
                    f"{symbol}: raw pointer {raw_index} dtype changed from "
                    f"{logical_buffer.dtype} to {device_buffer.dtype}"
                )
            if not _device_shape_matches(logical_buffer.shape, device_buffer.shape):
                raise TirLaunchError(
                    f"{symbol}: raw pointer {raw_index} shape changed from "
                    f"{logical_buffer.shape} to {device_buffer.shape}"
                )
            if logical_buffer.required_bytes != device_buffer.required_bytes:
                raise TirLaunchError(
                    f"{symbol}: raw pointer {raw_index} required bytes changed from "
                    f"{logical_buffer.required_bytes} to {device_buffer.required_bytes}"
                )
            raw_alignments.append(
                _combined_alignment(
                    source_alignments[logical_index],
                    logical_buffer.alignment,
                    device_buffer.alignment,
                    symbol=symbol,
                    raw_index=raw_index,
                )
            )
        else:
            if logical_buffer is not None or device_buffer is not None:
                raise TirLaunchError(
                    f"{symbol}: scalar raw parameter {raw_index} unexpectedly owns "
                    "a TIR Buffer"
                )
            raw_alignments.append(1)

    provisional = LaunchTemplate(
        id=template_id,
        logical_symbol=symbol,
        device_symbol=device_symbol,
        raw_parameter_order=tuple(raw_order),
        raw_parameter_dtypes=final_dtypes,
        raw_parameter_alignments=tuple(raw_alignments),
        grid=(1, 1, 1),
        block=(1, 1, 1),
        shared_bytes=0,
        device_module=final_device_mod,
        target=final_target,
    )
    build = _TemplateBuild(
        template=provisional,
        source_vars=source_vars,
        logical_buffers=logical_buffers,
        raw_device_buffers=raw_device_buffers,
        launch_tags=tags,
        launch_args=tuple(packed_call.args[1 + raw_count :]),
    )
    grid, block, shared_bytes = _evaluate_geometry(build, representative.arguments)
    template = LaunchTemplate(
        id=template_id,
        logical_symbol=symbol,
        device_symbol=device_symbol,
        raw_parameter_order=tuple(raw_order),
        raw_parameter_dtypes=final_dtypes,
        raw_parameter_alignments=tuple(raw_alignments),
        grid=grid,
        block=block,
        shared_bytes=shared_bytes,
        device_module=final_device_mod,
        target=final_target,
    )
    return _TemplateBuild(
        template=template,
        source_vars=source_vars,
        logical_buffers=logical_buffers,
        raw_device_buffers=raw_device_buffers,
        launch_tags=tags,
        launch_args=build.launch_args,
    )


def _retarget_split_host(module: tvm.IRModule, symbol: str) -> tvm.IRModule:
    functions: dict[tvm.ir.GlobalVar, tvm.ir.BaseFunc] = {}
    host_count = 0
    for global_var, function in module.functions_items():
        target = (
            function.attrs.get("target")
            if isinstance(function, tir.PrimFunc) and function.attrs is not None
            else None
        )
        if target is not None and target.host is not None:
            function = function.with_attr("target", target.host)
            host_count += 1
        functions[global_var] = function
    if host_count != 1:
        raise TirLaunchError(
            f"{symbol}: expected one split host wrapper; found {host_count}"
        )
    return tvm.IRModule(functions, attrs=module.attrs)


def _single_device_module(
    devices: dict[tvm.target.Target, tvm.IRModule],
    symbol: str,
    stage: str,
) -> tuple[tvm.target.Target, tvm.IRModule]:
    if len(devices) != 1:
        raise TirLaunchError(
            f"{symbol}: {stage} lowering produced {len(devices)} device targets; "
            "expected one"
        )
    target, module = next(iter(devices.items()))
    if target is None or target.kind.name != "cuda":
        raise TirLaunchError(f"{symbol}: {stage} device target is not CUDA")
    return target, module


def _single_device_function(
    module: tvm.IRModule,
    symbol: str,
    stage: str,
) -> tuple[tvm.ir.GlobalVar, tir.PrimFunc]:
    functions = list(module.functions_items())
    if len(functions) != 1:
        raise TirLaunchError(
            f"{symbol}: must lower to exactly one device function at {stage}; "
            f"found {len(functions)}"
        )
    global_var, function = functions[0]
    if not isinstance(function, tir.PrimFunc):
        raise TirLaunchError(f"{symbol}: {stage} device function is not PrimFunc")
    return global_var, function


def _required_string_attr(function: tir.PrimFunc, key: str, symbol: str) -> str:
    if function.attrs is None or key not in function.attrs:
        raise TirLaunchError(f"{symbol}: device function is missing {key}")
    value = str(function.attrs[key])
    if not value:
        raise TirLaunchError(f"{symbol}: device function has empty {key}")
    return value


def _launch_tags(function: tir.PrimFunc, symbol: str) -> tuple[str, ...]:
    if function.attrs is None or "tir.kernel_launch_params" not in function.attrs:
        raise TirLaunchError(f"{symbol}: device function has no launch parameters")
    tags = tuple(str(value) for value in function.attrs["tir.kernel_launch_params"])
    if len(tags) != len(set(tags)):
        raise TirLaunchError(f"{symbol}: duplicate launch parameter tags {tags}")
    unknown = set(tags) - _LAUNCH_TAGS
    if unknown:
        raise TirLaunchError(f"{symbol}: unsupported launch tags {sorted(unknown)}")
    if _DYNAMIC_SHARED_TAG in tags and tags[-1] != _DYNAMIC_SHARED_TAG:
        raise TirLaunchError(f"{symbol}: dynamic shared-memory tag must be last")
    return tags


def _packed_launches(function: tir.PrimFunc, symbol: str) -> tuple[tir.Call, ...]:
    launches: list[tir.Call] = []

    def visitor(node: Any) -> None:
        if not isinstance(node, tir.Call) or not node.args:
            return
        op_name = node.op.name if isinstance(node.op, tvm.ir.Op) else None
        first = node.args[0]
        if (
            op_name == "tir.tvm_call_packed"
            and isinstance(first, tir.StringImm)
            and str(first.value) == symbol
        ):
            launches.append(node)

    tir.stmt_functor.post_order_visit(function.body, visitor)
    return tuple(launches)


def _host_sources(
    function: tir.PrimFunc,
    symbol: str,
) -> tuple[tuple[tir.Var, ...], tuple[int, ...]]:
    sources: list[tir.Var] = []
    alignments: list[int] = []
    for parameter_index, parameter in enumerate(function.params):
        if parameter in function.buffer_map:
            buffer = function.buffer_map[parameter]
            source = buffer.data
            alignment = int(buffer.data_alignment)
            if alignment <= 0:
                raise TirLaunchError(
                    f"{symbol}: parameter {parameter_index} has invalid "
                    f"data_alignment {alignment}"
                )
        else:
            source = parameter
            alignment = 1
        sources.append(source)
        alignments.append(alignment)
    return tuple(sources), tuple(alignments)


def _logical_buffer_contracts(
    function: tir.PrimFunc,
    symbol: str,
) -> tuple[_BufferContract | None, ...]:
    contracts: list[_BufferContract | None] = []
    for parameter_index, parameter in enumerate(function.params):
        if parameter in function.buffer_map:
            contracts.append(
                _buffer_contract(
                    function.buffer_map[parameter],
                    symbol,
                    f"logical parameter {parameter_index}",
                )
            )
        elif str(parameter.dtype) == "handle":
            raise TirLaunchError(
                f"{symbol}: logical pointer parameter {parameter_index} has no "
                "TIR Buffer descriptor"
            )
        else:
            contracts.append(None)
    return tuple(contracts)


def _final_buffer_contracts(
    function: tir.PrimFunc,
    symbol: str,
) -> tuple[_BufferContract | None, ...]:
    buffers: list[tir.Buffer] = list(function.buffer_map.values())

    def add(buffer: tir.Buffer) -> None:
        if not any(buffer.same_as(existing) for existing in buffers):
            buffers.append(buffer)

    def visitor(node: Any) -> None:
        if isinstance(node, (tir.BufferLoad, tir.BufferStore, tir.BufferRealize)):
            add(node.buffer)
        elif isinstance(node, tir.Prefetch):
            add(node.buffer)

    tir.stmt_functor.post_order_visit(function.body, visitor)
    contracts: list[_BufferContract | None] = []
    for raw_index, parameter in enumerate(function.params):
        matching = [buffer for buffer in buffers if buffer.data.same_as(parameter)]
        if str(parameter.dtype) != "handle":
            if matching:
                raise TirLaunchError(
                    f"{symbol}: scalar raw parameter {raw_index} backs a TIR Buffer"
                )
            contracts.append(None)
            continue
        scope = _pointer_scope(parameter)
        if not scope.startswith("global"):
            raise TirLaunchError(
                f"{symbol}: raw pointer {raw_index} has non-global scope {scope!r}"
            )
        if not matching:
            raise TirLaunchError(
                f"{symbol}: raw pointer {raw_index} has no final TIR Buffer descriptor"
            )
        candidates = tuple(
            _buffer_contract(buffer, symbol, f"raw pointer {raw_index}")
            for buffer in matching
        )
        first = candidates[0]
        if any(candidate != first for candidate in candidates[1:]):
            raise TirLaunchError(
                f"{symbol}: raw pointer {raw_index} has incompatible final TIR "
                f"Buffer descriptors {candidates}"
            )
        contracts.append(first)
    return tuple(contracts)


def _buffer_contract(
    buffer: tir.Buffer,
    symbol: str,
    label: str,
) -> _BufferContract:
    shape = tuple(
        _static_nonnegative_int(extent, symbol, f"{label} shape dimension {index}")
        for index, extent in enumerate(buffer.shape)
    )
    if any(extent == 0 for extent in shape):
        raise TirLaunchError(f"{symbol}: {label} shape dimensions must be positive")
    item_bytes = _dtype_item_bytes(str(buffer.dtype), f"{symbol}: {label}")
    element_offset = _static_nonnegative_int(
        buffer.elem_offset, symbol, f"{label} element offset"
    )
    if len(buffer.strides):
        if len(buffer.strides) != len(shape):
            raise TirLaunchError(
                f"{symbol}: {label} has {len(buffer.strides)} strides for "
                f"shape rank {len(shape)}"
            )
        strides = tuple(
            _static_nonnegative_int(stride, symbol, f"{label} stride {index}")
            for index, stride in enumerate(buffer.strides)
        )
        if any(stride == 0 for stride in strides):
            raise TirLaunchError(f"{symbol}: {label} has a zero stride")
        span_elements = 1 + sum(
            (extent - 1) * stride
            for extent, stride in zip(shape, strides, strict=True)
        )
    else:
        span_elements = prod(shape)
    required_bytes = (element_offset + span_elements) * item_bytes
    if required_bytes <= 0 or required_bytes > _UINT64_MAX:
        raise TirLaunchError(
            f"{symbol}: {label} required bytes is outside uint64: {required_bytes}"
        )
    alignment = int(buffer.data_alignment)
    if alignment <= 0:
        raise TirLaunchError(
            f"{symbol}: {label} has invalid data_alignment {alignment}"
        )
    return _BufferContract(shape, str(buffer.dtype), required_bytes, alignment)


def _static_nonnegative_int(
    value: tir.PrimExpr,
    symbol: str,
    label: str,
) -> int:
    if not isinstance(value, tir.IntImm):
        raise TirLaunchError(f"{symbol}: {label} is dynamic: {value}")
    result = int(value)
    if result < 0 or result > _UINT64_MAX:
        raise TirLaunchError(f"{symbol}: {label} is outside uint64: {result}")
    return result


def _dtype_item_bytes(dtype_name: str, label: str) -> int:
    try:
        dtype = tvm.DataType(dtype_name)
    except (tvm.TVMError, ValueError, TypeError) as error:
        raise TirLaunchError(f"{label} has invalid dtype {dtype_name!r}") from error
    bits = int(dtype.bits)
    lanes = int(dtype.lanes)
    if bits <= 0 or lanes <= 0:
        raise TirLaunchError(f"{label} has unsized dtype {dtype_name}")
    return ((bits + 7) // 8) * lanes


def _tensor_bytes(tensor: TensorValue, label: str) -> int:
    if not isinstance(tensor.shape, tuple):
        raise TirLaunchError(f"{label} shape must be a tuple")
    shape: list[int] = []
    for index, extent in enumerate(tensor.shape):
        if isinstance(extent, bool) or not isinstance(extent, int) or extent <= 0:
            raise TirLaunchError(
                f"{label} shape dimension {index} must be a positive static integer, "
                f"found {extent!r}"
            )
        shape.append(extent)
    result = prod(shape) * _dtype_item_bytes(tensor.dtype, label)
    if result <= 0 or result > _UINT64_MAX:
        raise TirLaunchError(f"{label} byte size is outside uint64: {result}")
    return result


def _combined_alignment(
    *alignments: int,
    symbol: str,
    raw_index: int,
) -> int:
    for alignment in alignments:
        if alignment <= 0 or alignment & (alignment - 1):
            raise TirLaunchError(
                f"{symbol}: raw pointer {raw_index} alignment must be a positive "
                f"power of two, found {alignment}"
            )
        if (
            alignment > TVM_RUNTIME_ALLOC_ALIGNMENT
            or TVM_RUNTIME_ALLOC_ALIGNMENT % alignment
        ):
            raise TirLaunchError(
                f"{symbol}: raw pointer {raw_index} requires alignment {alignment}, "
                f"but the runtime arena/slot base alignment contract is only "
                f"{TVM_RUNTIME_ALLOC_ALIGNMENT}"
            )
    return max(alignments)


def _reject_ambiguous_sources(function: tir.PrimFunc, symbol: str) -> None:
    sources = tuple(
        function.buffer_map[parameter].data
        if parameter in function.buffer_map
        else parameter
        for parameter in function.params
    )
    for right_index, right in enumerate(sources):
        for left_index, left in enumerate(sources[:right_index]):
            if right.same_as(left):
                raise TirLaunchError(
                    f"{symbol}: logical parameters {left_index} and {right_index} "
                    "share one raw ABI source"
                )


def _evaluate_geometry(
    build: _TemplateBuild,
    logical_arguments: tuple[CallArgument, ...],
) -> tuple[tuple[int, int, int], tuple[int, int, int], int]:
    template = build.template
    if len(logical_arguments) != len(build.source_vars):
        raise TirLaunchError(
            f"{template.logical_symbol}: logical call has {len(logical_arguments)} "
            f"arguments; expected {len(build.source_vars)}"
        )
    substitutions: dict[tir.Var, tir.PrimExpr] = {}
    for logical_index, (source, argument) in enumerate(
        zip(build.source_vars, logical_arguments, strict=True)
    ):
        if argument.kind != "scalar":
            continue
        payload = _pack_scalar(argument, template.logical_symbol, logical_index)
        if not payload:
            raise TirLaunchError("internal scalar encoding error")
        try:
            substitutions[source] = tir.const(
                argument.scalar_value,
                str(argument.scalar_dtype),
            )
        except (tvm.TVMError, ValueError, TypeError) as error:
            raise TirLaunchError(
                f"{template.logical_symbol}: scalar argument {logical_index} "
                "cannot be represented in TIR"
            ) from error

    values: dict[str, int] = {}
    for tag, expression in zip(
        build.launch_tags, build.launch_args, strict=True
    ):
        try:
            expression = tir.stmt_functor.substitute(expression, substitutions)
            expression = tvm.arith.Analyzer().simplify(expression)
        except (tvm.TVMError, ValueError, TypeError) as error:
            raise TirLaunchError(
                f"{template.logical_symbol}: launch parameter {tag} cannot be "
                "statically evaluated"
            ) from error
        if not isinstance(expression, tir.IntImm):
            raise TirLaunchError(
                f"{template.logical_symbol}: launch parameter {tag} is dynamic: "
                f"{expression}"
            )
        value = int(expression)
        if value < 0 or value > _UINT32_MAX:
            raise TirLaunchError(
                f"{template.logical_symbol}: launch parameter {tag} is outside "
                f"uint32: {value}"
            )
        values[tag] = value

    grid = tuple(values.get(f"blockIdx.{axis}", 1) for axis in "xyz")
    block = tuple(values.get(f"threadIdx.{axis}", 1) for axis in "xyz")
    if any(value == 0 for value in (*grid, *block)):
        raise TirLaunchError(
            f"{template.logical_symbol}: grid and block dimensions must be positive"
        )
    return grid, block, values.get(_DYNAMIC_SHARED_TAG, 0)


def _instantiate_arguments(
    build: _TemplateBuild,
    call: DirectCall,
    plan: RelaxPlan,
) -> tuple[ArgumentRecord, ...]:
    template = build.template
    if len(call.arguments) != len(build.source_vars):
        raise TirLaunchError(
            f"{call.global_symbol}: Relax arguments={len(call.arguments)} do not match "
            f"PrimFunc parameters={len(build.source_vars)}"
        )
    records: list[ArgumentRecord] = []
    for raw_index, logical_index in enumerate(template.raw_parameter_order):
        argument = call.arguments[logical_index]
        raw_dtype = template.raw_parameter_dtypes[raw_index]
        alignment = template.raw_parameter_alignments[raw_index]
        if argument.kind == "tensor":
            if raw_dtype != "handle":
                raise TirLaunchError(
                    f"{call.global_symbol}: tensor argument {logical_index} maps to "
                    f"raw dtype {raw_dtype}, not handle"
                )
            tensor_id = argument.tensor_id
            if (
                isinstance(tensor_id, bool)
                or not isinstance(tensor_id, int)
                or tensor_id < 0
                or tensor_id >= len(plan.tensors)
            ):
                raise TirLaunchError(
                    f"{call.global_symbol}: tensor argument {logical_index} refers "
                    f"to missing tensor {tensor_id}"
                )
            tensor = plan.tensors[tensor_id]
            logical_buffer = build.logical_buffers[logical_index]
            device_buffer = build.raw_device_buffers[raw_index]
            if logical_buffer is None or device_buffer is None:
                raise TirLaunchError(
                    f"{call.global_symbol}: tensor argument {logical_index} has no "
                    "complete TIR Buffer contract"
                )
            tensor_bytes = _validate_tensor_binding(
                call.global_symbol,
                tensor,
                logical_buffer,
                device_buffer,
                raw_index,
            )
            record = ArgumentRecord.pointer(tensor_id, 0)
            _validate_pointer_address(
                call.global_symbol,
                tensor_id=tensor_id,
                tensor_offset=tensor.offset,
                tensor_bytes=tensor_bytes,
                argument=record,
                required_bytes=device_buffer.required_bytes,
                required_alignment=alignment,
            )
            records.append(record)
            continue
        if argument.kind == "scalar":
            if (
                build.logical_buffers[logical_index] is not None
                or build.raw_device_buffers[raw_index] is not None
            ):
                raise TirLaunchError(
                    f"{call.global_symbol}: scalar argument {logical_index} maps "
                    "to a TIR Buffer"
                )
            if str(argument.scalar_dtype) != raw_dtype:
                raise TirLaunchError(
                    f"{call.global_symbol}: scalar argument {logical_index} dtype "
                    f"{argument.scalar_dtype} does not match raw dtype {raw_dtype}"
                )
            records.append(
                ArgumentRecord.immediate(
                    _pack_scalar(argument, call.global_symbol, logical_index)
                )
            )
            continue
        raise TirLaunchError(
            f"{call.global_symbol}: argument {logical_index} has unsupported kind "
            f"{argument.kind!r}"
        )
    return tuple(records)


def _validate_tensor_binding(
    symbol: str,
    tensor: TensorValue,
    logical_buffer: _BufferContract,
    device_buffer: _BufferContract,
    raw_index: int,
) -> int:
    if tensor.dtype != logical_buffer.dtype:
        raise TirLaunchError(
            f"{symbol}: tensor {tensor.id} dtype {tensor.dtype} does not match "
            f"TIR Buffer dtype {logical_buffer.dtype} for raw argument {raw_index}"
        )
    if tensor.dtype != device_buffer.dtype:
        raise TirLaunchError(
            f"{symbol}: tensor {tensor.id} dtype {tensor.dtype} does not match "
            f"final device Buffer dtype {device_buffer.dtype} for raw argument "
            f"{raw_index}"
        )
    if tensor.shape != logical_buffer.shape:
        raise TirLaunchError(
            f"{symbol}: tensor {tensor.id} shape {tensor.shape} does not match "
            f"logical TIR Buffer shape {logical_buffer.shape} for raw argument "
            f"{raw_index}"
        )
    if not _device_shape_matches(tensor.shape, device_buffer.shape):
        raise TirLaunchError(
            f"{symbol}: tensor {tensor.id} shape {tensor.shape} does not match "
            f"final device Buffer shape {device_buffer.shape} for raw argument "
            f"{raw_index}"
        )
    tensor_bytes = _tensor_bytes(tensor, f"tensor {tensor.id}")
    if logical_buffer.required_bytes > tensor_bytes:
        raise TirLaunchError(
            f"{symbol}: logical TIR Buffer requires {logical_buffer.required_bytes} "
            f"bytes, but tensor {tensor.id} has {tensor_bytes}"
        )
    if device_buffer.required_bytes > tensor_bytes:
        raise TirLaunchError(
            f"{symbol}: final TIR Buffer requires {device_buffer.required_bytes} "
            f"bytes, but tensor {tensor.id} has {tensor_bytes}"
        )
    return tensor_bytes


def _device_shape_matches(
    logical_shape: tuple[int, ...],
    device_shape: tuple[int, ...],
) -> bool:
    """Accept only exact shape or TVM's final contiguous one-dimensional view."""

    return logical_shape == device_shape or (
        len(device_shape) == 1 and device_shape[0] == prod(logical_shape)
    )


def _validate_pointer_address(
    symbol: str,
    *,
    tensor_id: int,
    tensor_offset: int,
    tensor_bytes: int,
    argument: ArgumentRecord,
    required_bytes: int,
    required_alignment: int,
) -> None:
    if argument.kind is not ArgumentKind.POINTER or argument.tensor_id != tensor_id:
        raise TirLaunchError(
            f"{symbol}: pointer validator received a mismatched argument record"
        )
    values = {
        "tensor offset": tensor_offset,
        "argument tensor offset": argument.tensor_offset,
        "tensor bytes": tensor_bytes,
        "required bytes": required_bytes,
        "required alignment": required_alignment,
    }
    for label, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise TirLaunchError(
                f"{symbol}: tensor {tensor_id} {label} must be a nonnegative "
                f"integer, found {value!r}"
            )
    if tensor_bytes == 0 or required_bytes == 0:
        raise TirLaunchError(f"{symbol}: tensor and required byte sizes must be positive")
    if required_alignment == 0 or required_alignment & (required_alignment - 1):
        raise TirLaunchError(
            f"{symbol}: required pointer alignment must be a positive power of two"
        )
    if (
        required_alignment > TVM_RUNTIME_ALLOC_ALIGNMENT
        or TVM_RUNTIME_ALLOC_ALIGNMENT % required_alignment
    ):
        raise TirLaunchError(
            f"{symbol}: required pointer alignment {required_alignment} exceeds "
            f"the runtime arena/slot base alignment contract "
            f"{TVM_RUNTIME_ALLOC_ALIGNMENT}"
        )
    if tensor_offset > _UINT64_MAX - argument.tensor_offset:
        raise TirLaunchError(f"{symbol}: tensor {tensor_id} pointer offset overflows uint64")
    effective_offset = tensor_offset + argument.tensor_offset
    if effective_offset % required_alignment:
        if argument.tensor_offset == 0:
            detail = f"offset {effective_offset}"
        else:
            detail = f"effective pointer offset {effective_offset}"
        raise TirLaunchError(
            f"{symbol}: tensor {tensor_id} {detail} is not aligned to "
            f"{required_alignment}"
        )
    if (
        argument.tensor_offset > tensor_bytes
        or required_bytes > tensor_bytes - argument.tensor_offset
    ):
        end = argument.tensor_offset + required_bytes
        raise TirLaunchError(
            f"{symbol}: argument range [{argument.tensor_offset}, {end}) exceeds "
            f"tensor {tensor_id} bytes {tensor_bytes}"
        )


def _pack_scalar(argument: CallArgument, symbol: str, index: int) -> bytes:
    dtype_name = argument.scalar_dtype
    value = argument.scalar_value
    if not isinstance(dtype_name, str) or not dtype_name:
        raise TirLaunchError(f"{symbol}: scalar argument {index} has no dtype")
    if value is None:
        raise TirLaunchError(f"{symbol}: scalar argument {index} has no value")
    try:
        dtype = tvm.DataType(dtype_name)
    except (tvm.TVMError, ValueError, TypeError) as error:
        raise TirLaunchError(
            f"{symbol}: scalar argument {index} has invalid dtype {dtype_name}"
        ) from error
    if int(dtype.lanes) != 1:
        raise TirLaunchError(
            f"{symbol}: scalar argument {index} must have one lane, found {dtype.lanes}"
        )

    key = (int(dtype.type_code), int(dtype.bits))
    formats = {
        (0, 8): "b",
        (0, 16): "h",
        (0, 32): "i",
        (0, 64): "q",
        (1, 8): "B",
        (1, 16): "H",
        (1, 32): "I",
        (1, 64): "Q",
        (2, 16): "e",
        (2, 32): "f",
        (2, 64): "d",
    }
    if dtype_name == "bool":
        format_code = "?"
    else:
        format_code = formats.get(key)
    if format_code is None:
        raise TirLaunchError(
            f"{symbol}: scalar argument {index} dtype {dtype_name} is not a "
            "1/2/4/8-byte native scalar"
        )
    try:
        payload = struct.pack("<" + format_code, value)
    except (struct.error, OverflowError, TypeError) as error:
        raise TirLaunchError(
            f"{symbol}: scalar argument {index} value {value!r} does not fit "
            f"{dtype_name}"
        ) from error
    if len(payload) not in (1, 2, 4, 8):
        raise TirLaunchError(
            f"{symbol}: scalar argument {index} encoded to {len(payload)} bytes"
        )
    return payload


def _reject_forbidden_state(module: tvm.IRModule, symbol: str) -> None:
    if module.attrs is not None:
        for key in _STATEFUL_MODULE_ATTRS:
            if key in module.attrs and _module_attr_nonempty(module.attrs[key]):
                raise TirLaunchError(
                    f"{symbol}: module attr {key} contains embedded global state"
                )

    def visitor(node: Any) -> None:
        if isinstance(node, tir.AllocateConst):
            raise TirLaunchError(f"{symbol}: embedded AllocateConst is forbidden")
        if isinstance(node, tir.Allocate):
            scope = _pointer_scope(node.buffer_var)
            if scope.startswith("global"):
                raise TirLaunchError(
                    f"{symbol}: mutable global allocation {node.buffer_var} is forbidden"
                )
        if isinstance(node, tir.Block):
            for buffer in node.alloc_buffers:
                scope = str(buffer.scope())
                if scope.startswith("global"):
                    raise TirLaunchError(
                        f"{symbol}: mutable global allocation {buffer.name} is forbidden"
                    )
        if isinstance(node, tir.Call) and isinstance(node.op, tvm.ir.Op):
            if node.op.name == "tir.call_pure_extern" and _is_device_math_extern(node):
                return
            if node.op.name in {
                "tir.call_extern",
                "tir.call_pure_extern",
                "tir.tvm_call_packed",
            }:
                raise TirLaunchError(
                    f"{symbol}: hidden runtime call {node.op.name} is forbidden"
                )

    for _, function in module.functions_items():
        if isinstance(function, tir.PrimFunc):
            tir.stmt_functor.post_order_visit(function.body, visitor)


def _is_device_math_extern(call: tir.Call) -> bool:
    if len(call.args) < 2 or not isinstance(call.args[0], tir.StringImm):
        return False
    symbol = str(call.args[0].value)
    if symbol not in _DEVICE_MATH_EXTERN_SYMBOLS:
        return False
    return all(str(argument.dtype) == str(call.dtype) for argument in call.args[1:])


def _module_attr_nonempty(value: Any) -> bool:
    if value is None:
        return False
    try:
        return len(value) != 0
    except TypeError:
        pass
    if isinstance(value, tir.IntImm):
        return int(value) != 0
    return True


def _pointer_scope(variable: tir.Var) -> str:
    annotation = variable.type_annotation
    if isinstance(annotation, tvm.ir.PointerType):
        return str(annotation.storage_scope)
    return ""


__all__ = [
    "LaunchExtraction",
    "LaunchTemplate",
    "TirLaunchError",
    "extract_launches",
]
