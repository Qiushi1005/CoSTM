"""Duration-driven request loop used by the staged Orion vision workload."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Sequence

from costm.experiments.arrivals import read_manifest, read_manifest_metadata
from costm.experiments.metrics import summarize_latencies
from costm.runtime.orion_artifacts import (
    OrionArtifactError,
    build_shared_artifact_contract,
    decode_shared_artifact_contracts,
)
from costm.runtime.phase_control import wait as wait_for_phase


WARMUP_REQUESTS = 10
_EPOCH_LOCK = threading.Lock()
_MEASUREMENT_EPOCH_NS: int | None = None


class OrionDurationError(RuntimeError):
    """Raised when duration-driven Orion evidence cannot be produced."""


@dataclass(frozen=True)
class ArtifactBinding:
    evidence: Mapping[str, object]
    reference_output: Any | None = None
    spec: Any | None = None
    runtime_model: Any | None = None
    runtime_inputs: Mapping[str, Any] = field(default_factory=dict)
    reference_outputs: tuple[tuple[str, Any], ...] = ()


def _tensor_rows(
    evidence: Mapping[str, object],
    key: str,
) -> tuple[Mapping[str, object], ...]:
    rows = evidence.get(key)
    if isinstance(rows, list) and rows and all(isinstance(row, Mapping) for row in rows):
        return tuple(rows)
    shape_key = "input_shape" if key == "inputs" else "output_shape"
    hash_key = "input_sha256" if key == "inputs" else "reference_output_sha256"
    dtype = str(evidence.get("dtype", "float32"))
    shape = list(evidence[shape_key])
    element_bytes = {"float32": 4, "int64": 8}.get(dtype)
    if element_bytes is None:
        raise OrionDurationError(f"unsupported legacy artifact dtype: {dtype}")
    return (
        {
            "name": "input" if key == "inputs" else "logits",
            "shape": shape,
            "dtype": dtype,
            "offset": 0,
            "bytes": math.prod(int(value) for value in shape) * element_bytes,
            "sha256": evidence[hash_key],
        },
    )


def _numpy_dtype(np: Any, dtype: object) -> Any:
    mapping = {"float32": np.float32, "int64": np.int64}
    try:
        return mapping[str(dtype)]
    except KeyError as error:
        raise OrionDurationError(f"unsupported artifact tensor dtype: {dtype}") from error


def _runtime_input_mapping(
    gpu_data: Any,
    names: Sequence[str],
) -> dict[str, Any]:
    if isinstance(gpu_data, Mapping):
        if tuple(gpu_data) != tuple(names):
            raise OrionDurationError("runtime input names or order differ from the artifact")
        return dict(gpu_data)
    if len(names) == 1 and gpu_data is not None:
        return {names[0]: gpu_data}
    if isinstance(gpu_data, Sequence) and not isinstance(gpu_data, (str, bytes)):
        if len(gpu_data) != len(names):
            raise OrionDurationError("runtime input count differs from the artifact")
        return dict(zip(names, gpu_data, strict=True))
    raise OrionDurationError("runtime inputs do not match the named artifact contract")


def bind_artifact_workload(
    *,
    model: Any,
    gpu_data: Any,
    tid: int,
    batchsize: int,
    device: Any = 0,
    model_id: str | None = None,
) -> ArtifactBinding:
    """Bind Orion to the exact deterministic checkpoint and input used by native."""

    bindings_text = os.environ.get("COSTM_SHARED_ARTIFACTS_JSON")
    if not bindings_text:
        raise OrionDurationError("COSTM_SHARED_ARTIFACTS_JSON is required")
    import numpy as np
    import torch

    try:
        bindings = decode_shared_artifact_contracts(bindings_text)
    except OrionArtifactError as error:
        raise OrionDurationError(str(error)) from error
    if tid < 0 or tid >= len(bindings):
        raise OrionDurationError(f"artifact binding has no client {tid}")
    expected = bindings[tid]
    if expected["batch"] != batchsize:
        raise OrionDurationError(f"artifact batch differs for client {tid}")
    if model_id is not None and expected["model_id"] != model_id:
        raise OrionDurationError(f"artifact model differs for client {tid}")
    try:
        actual = build_shared_artifact_contract(
            Path(str(expected["artifact"])),
            client_id=tid,
            architecture=str(expected["architecture"]),
            batch=batchsize,
            model_id=str(expected["model_id"]),
        )
    except (OSError, OrionArtifactError, RuntimeError, ValueError) as error:
        raise OrionDurationError(
            f"artifact revalidation failed for client {tid}: {error}"
        ) from error
    if actual != expected:
        raise OrionDurationError(f"artifact binding changed after launch for client {tid}")

    from costm.native.catalog import initialize_model_state, load_catalog, state_dict_sha256

    spec = load_catalog().model(str(expected["model_id"]))
    if model is None:
        from costm.native.models import instantiate_model

        model = instantiate_model(spec).to(device).eval()
        gpu_data = {
            tensor.name: torch.empty(
                tensor.shape,
                dtype={"float32": torch.float32, "int64": torch.int64}[tensor.dtype],
                device=device,
            )
            for tensor in spec.inputs
        }
    else:
        initialize_model_state(model, spec)
    loaded_weights_sha = state_dict_sha256(model)
    if loaded_weights_sha != expected["checkpoint_sha256"]:
        raise OrionDurationError(f"loaded checkpoint differs for client {tid}")
    if loaded_weights_sha != expected["weights_sha256"]:
        raise OrionDurationError(f"loaded model weights differ for client {tid}")

    artifact = Path(str(expected["artifact"]))
    input_path = artifact / "reference/input.bin"
    raw_input = input_path.read_bytes()
    if hashlib.sha256(raw_input).hexdigest() != expected["input_sha256"]:
        raise OrionDurationError(f"artifact input changed for client {tid}")
    input_rows = _tensor_rows(expected, "inputs")
    input_names = tuple(str(row["name"]) for row in input_rows)
    runtime_inputs = _runtime_input_mapping(gpu_data, input_names)
    for row in input_rows:
        name = str(row["name"])
        offset = int(row["offset"])
        byte_count = int(row["bytes"])
        payload = raw_input[offset : offset + byte_count]
        if len(payload) != byte_count or hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise OrionDurationError(f"artifact input slice changed for client {tid}: {name}")
        shape = tuple(int(value) for value in row["shape"])
        array = np.frombuffer(payload, dtype=_numpy_dtype(np, row["dtype"])).reshape(shape).copy()
        runtime_tensor = runtime_inputs[name]
        if tuple(int(value) for value in runtime_tensor.shape) != shape:
            raise OrionDurationError(f"runtime input shape differs for client {tid}: {name}")
        if str(runtime_tensor.dtype).removeprefix("torch.") != row["dtype"]:
            raise OrionDurationError(f"runtime input dtype differs for client {tid}: {name}")
        runtime_tensor.copy_(torch.from_numpy(array), non_blocking=False)

    output_path = artifact / "reference/output.bin"
    raw_reference_output = output_path.read_bytes()
    if (
        hashlib.sha256(raw_reference_output).hexdigest()
        != expected["reference_output_sha256"]
    ):
        raise OrionDurationError(f"artifact reference output changed for client {tid}")
    reference_outputs: list[tuple[str, Any]] = []
    for row in _tensor_rows(expected, "outputs"):
        name = str(row["name"])
        offset = int(row["offset"])
        byte_count = int(row["bytes"])
        payload = raw_reference_output[offset : offset + byte_count]
        if len(payload) != byte_count or hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise OrionDurationError(
                f"artifact reference output slice changed for client {tid}: {name}"
            )
        shape = tuple(int(value) for value in row["shape"])
        array = np.frombuffer(payload, dtype=_numpy_dtype(np, row["dtype"])).reshape(shape).copy()
        reference_outputs.append((name, torch.from_numpy(array)))
    evidence = dict(expected)
    evidence["loaded_weights_sha256"] = loaded_weights_sha
    return ArtifactBinding(
        evidence=evidence,
        reference_output=reference_outputs[0][1],
        spec=spec,
        runtime_model=model,
        runtime_inputs=runtime_inputs,
        reference_outputs=tuple(reference_outputs),
    )


def _bind_artifact_outside_capture(
    *,
    model: Any,
    gpu_data: Any,
    backend_lib: Any,
    tid: int,
    batchsize: int,
    device: Any = 0,
    model_id: str | None = None,
) -> ArtifactBinding:
    backend_lib.costm_capture_set_bypass(True)
    try:
        binding = bind_artifact_workload(
            model=model,
            gpu_data=gpu_data,
            tid=tid,
            batchsize=batchsize,
            device=device,
            model_id=model_id,
        )
        if binding.runtime_model is not None:
            import torch

            # Materialize lazy cuDNN/cuBLAS choices and model-local caches before
            # Orion starts matching the steady-state profile. This setup pass is
            # outside the request stream; the ten explicit warmup requests below
            # remain unchanged and are still captured by Orion.
            with torch.inference_mode():
                _invoke_binding(binding)
            torch.cuda.synchronize(device)
        return binding
    finally:
        backend_lib.costm_capture_set_bypass(False)


def _measurement_epoch(client_barrier: threading.Barrier) -> int:
    global _MEASUREMENT_EPOCH_NS
    token = client_barrier.wait()
    if token == 0:
        with _EPOCH_LOCK:
            _MEASUREMENT_EPOCH_NS = time.monotonic_ns() + 50_000_000
    client_barrier.wait()
    if _MEASUREMENT_EPOCH_NS is None:
        raise OrionDurationError("measurement epoch was not initialized")
    return _MEASUREMENT_EPOCH_NS


def _wait_until(timestamp_ns: int) -> None:
    while True:
        remaining_ns = timestamp_ns - time.monotonic_ns()
        if remaining_ns <= 0:
            return
        if remaining_ns > 2_000_000:
            time.sleep((remaining_ns - 1_000_000) / 1e9)
        else:
            time.sleep(0)


def _completed_row(
    *,
    request_id: str,
    client: int,
    role: str,
    sequence: int,
    scheduled_ns: int,
    submit_ns: int,
    complete_ns: int,
    warmup: bool,
    phase: str = "phase_a",
    boundary_overlap: bool = False,
) -> dict[str, object]:
    queue_wait_ms = (submit_ns - scheduled_ns) / 1e6
    service_ms = (complete_ns - submit_ns) / 1e6
    e2e_ms = (complete_ns - scheduled_ns) / 1e6
    return {
        "client": client,
        "role": role,
        "request_id": request_id,
        "sequence": sequence,
        "scheduled_ns": scheduled_ns,
        "submit_ns": submit_ns,
        "start_ns": submit_ns,
        "complete_ns": complete_ns,
        "queue_wait_ms": queue_wait_ms,
        "service_ms": service_ms,
        "e2e_ms": e2e_ms,
        "latency_ms": e2e_ms,
        "status": "completed",
        "phase": phase,
        "boundary_overlap": boundary_overlap,
        "timing_basis": "client_dispatch_proxy",
        "warmup": warmup,
    }


def _timeout_row(
    *,
    request_id: str,
    client: int,
    role: str,
    sequence: int,
    scheduled_ns: int,
    submit_ns: int | None = None,
    start_ns: int | None = None,
    complete_ns: int | None = None,
    phase: str = "phase_a",
    timing_basis: str | None = None,
) -> dict[str, object]:
    dispatched = submit_ns is not None and start_ns is not None
    queue_wait_ms = (
        (start_ns - scheduled_ns) / 1e6 if dispatched else None
    )
    service_ms = (
        (complete_ns - start_ns) / 1e6
        if dispatched and complete_ns is not None
        else None
    )
    return {
        "client": client,
        "role": role,
        "request_id": request_id,
        "sequence": sequence,
        "scheduled_ns": scheduled_ns,
        "submit_ns": submit_ns,
        "start_ns": start_ns,
        "complete_ns": complete_ns,
        "queue_wait_ms": queue_wait_ms,
        "service_ms": service_ms,
        "e2e_ms": None,
        "latency_ms": None,
        "status": "timed_out",
        "phase": phase,
        "boundary_overlap": complete_ns is not None,
        "timing_basis": (
            timing_basis
            or (
                "completed_after_drain_deadline"
                if complete_ns is not None
                else "not_dispatched_before_drain_deadline"
            )
        ),
        "warmup": False,
    }


def _correctness(
    output: Any, batchsize: int, artifact_binding: ArtifactBinding
) -> dict[str, object]:
    import torch

    if artifact_binding.spec is not None:
        from costm.native.models import normalize_outputs

        actual_outputs = normalize_outputs(artifact_binding.spec, output)
    else:
        actual_outputs = (("logits", output),)
    references = artifact_binding.reference_outputs
    if not references:
        if artifact_binding.reference_output is None:
            raise OrionDurationError("artifact binding has no reference output")
        references = ((str(actual_outputs[0][0]), artifact_binding.reference_output),)
    output_rows = _tensor_rows(artifact_binding.evidence, "outputs")
    rtol = float(artifact_binding.evidence["rtol"])
    atol = float(artifact_binding.evidence["atol"])
    if len(actual_outputs) != len(references) or len(actual_outputs) != len(output_rows):
        raise OrionDurationError("runtime output count differs from the artifact")
    per_output: list[dict[str, object]] = []
    for (name, actual), (reference_name, reference), contract in zip(
        actual_outputs, references, output_rows, strict=True
    ):
        output_cpu = actual.detach().cpu().contiguous()
        reference_cpu = reference.detach().cpu().contiguous()
        expected_shape = list(contract["shape"])
        shape = list(output_cpu.shape)
        dtype = str(output_cpu.dtype).removeprefix("torch.")
        reference_dtype = str(reference_cpu.dtype).removeprefix("torch.")
        finite = bool(torch.isfinite(output_cpu).all().item())
        reference_finite = bool(torch.isfinite(reference_cpu).all().item())
        shape_matches = shape == expected_shape and reference_name == name
        dtype_matches = dtype == reference_dtype == contract["dtype"]
        reference_match = bool(
            shape_matches
            and dtype_matches
            and finite
            and reference_finite
            and torch.allclose(output_cpu, reference_cpu, rtol=rtol, atol=atol)
        )
        max_absolute_error: float | None = None
        max_relative_error: float | None = None
        if shape_matches and dtype_matches:
            absolute_error = torch.abs(output_cpu.float() - reference_cpu.float())
            raw_absolute_error = float(absolute_error.max().item())
            denominator = torch.clamp(
                torch.abs(reference_cpu.float()),
                min=max(atol, torch.finfo(torch.float32).eps),
            )
            raw_relative_error = float((absolute_error / denominator).max().item())
            if math.isfinite(raw_absolute_error):
                max_absolute_error = raw_absolute_error
            if math.isfinite(raw_relative_error):
                max_relative_error = raw_relative_error
        per_output.append(
            {
                "name": name,
                "passed": reference_match,
                "finite": finite,
                "checksum": float(output_cpu.double().sum().item()),
                "mean": float(output_cpu.double().mean().item()),
                "shape": shape,
                "dtype": dtype,
                "output_sha256": hashlib.sha256(
                    output_cpu.numpy().tobytes(order="C")
                ).hexdigest(),
                "reference_checksum": float(reference_cpu.double().sum().item()),
                "reference_finite": reference_finite,
                "reference_match": reference_match,
                "max_absolute_error": max_absolute_error,
                "max_relative_error": max_relative_error,
            }
        )
    first = per_output[0]
    passed = all(bool(row["passed"]) for row in per_output)
    return {
        "passed": passed,
        "finite": all(bool(row["finite"]) for row in per_output),
        "checksum": first["checksum"],
        "mean": first["mean"],
        "shape": first["shape"],
        "output_sha256": first["output_sha256"],
        "reference_checksum": first["reference_checksum"],
        "reference_finite": all(bool(row["reference_finite"]) for row in per_output),
        "reference_match": passed,
        "max_absolute_error": max(
            (float(row["max_absolute_error"]) for row in per_output if row["max_absolute_error"] is not None),
            default=None,
        ),
        "max_relative_error": max(
            (float(row["max_relative_error"]) for row in per_output if row["max_relative_error"] is not None),
            default=None,
        ),
        "outputs": per_output,
        "rtol": rtol,
        "atol": atol,
        "artifact_binding": dict(artifact_binding.evidence),
    }


def _invoke_binding(artifact_binding: ArtifactBinding) -> Any:
    if artifact_binding.spec is None or artifact_binding.runtime_model is None:
        raise OrionDurationError("artifact binding has no runtime workload")
    from costm.native.models import invoke_model

    return invoke_model(
        artifact_binding.runtime_model,
        artifact_binding.spec,
        artifact_binding.runtime_inputs,
    )


def _write_results(
    *,
    result_dir: Path,
    tid: int,
    role: str,
    rows: list[Mapping[str, object]],
    correctness: Mapping[str, object],
    measurement_seconds: float,
) -> None:
    measured = [row for row in rows if row["warmup"] is False]
    completed = [row for row in measured if row["status"] == "completed"]
    timed_out = [row for row in measured if row["status"] == "timed_out"]
    latencies = [float(row["e2e_ms"]) for row in completed]
    summary: dict[str, object] = {
        "client": tid,
        "role": role,
        "offered_requests": len(measured),
        "measured_completed_requests": len(completed),
        "timed_out_requests": len(timed_out),
        "completed_requests": len(completed) + WARMUP_REQUESTS,
        "throughput": len(completed) / measurement_seconds,
        "correctness": dict(correctness),
        "output_shape": correctness.get("shape"),
    }
    if latencies:
        latency_summary = summarize_latencies(latencies)
        summary.update(
            {
                "p50_latency": latency_summary["p50"],
                "p95_latency": latency_summary["p95"],
                "p99_latency": latency_summary["p99"],
            }
        )
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / f"client_{tid}.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (result_dir / f"requests_client_{tid}.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def run_duration_inference(
    *,
    model: Any,
    gpu_data: Any,
    backend_lib: Any,
    barriers: list[threading.Barrier],
    client_barrier: threading.Barrier,
    tid: int,
    role: str,
    batchsize: int,
    num_iters: int,
    device: Any = 0,
    model_id: str | None = None,
) -> None:
    """Run warmup plus one client's portion of a common arrival manifest."""

    import torch

    artifact_binding = _bind_artifact_outside_capture(
        model=model,
        gpu_data=gpu_data,
        backend_lib=backend_lib,
        tid=tid,
        batchsize=batchsize,
        device=device,
        model_id=model_id,
    )
    # Model construction, deterministic state initialization, and the uncaptured
    # setup forward vary substantially across the N-way catalog. Keep fast
    # clients out of captured warmup until every client has finished setup.
    client_barrier.wait()
    manifest_text = os.environ.get("COSTM_ARRIVAL_MANIFEST")
    phase_manifest_text = os.environ.get("COSTM_PHASE_MANIFESTS_JSON")
    result_text = os.environ.get("COSTM_RESULT_DIR")
    if (not manifest_text and not phase_manifest_text) or not result_text:
        raise OrionDurationError(
            "COSTM_ARRIVAL_MANIFEST and COSTM_RESULT_DIR are required"
        )
    phases: list[tuple[str, float, float, tuple[object, ...]]] = []
    if phase_manifest_text:
        raw_phases = json.loads(phase_manifest_text)
        for raw_phase in raw_phases:
            manifest = Path(raw_phase["manifest_path"]).resolve(strict=True)
            phases.append(
                (
                    str(raw_phase["name"]),
                    float(raw_phase["start_seconds"]),
                    float(raw_phase["duration_seconds"]),
                    tuple(
                        arrival
                        for arrival in read_manifest(manifest)
                        if arrival.client_id == tid
                    ),
                )
            )
        measurement_seconds = float(os.environ["COSTM_MEASUREMENT_SECONDS"])
        drain_seconds = float(os.environ["COSTM_DRAIN_SECONDS"])
        arrivals = tuple(arrival for _, _, _, rows in phases for arrival in rows)
    else:
        assert manifest_text is not None
        manifest = Path(manifest_text).resolve(strict=True)
        metadata = read_manifest_metadata(manifest)
        arrivals = tuple(
            arrival for arrival in read_manifest(manifest) if arrival.client_id == tid
        )
        measurement_seconds = float(metadata["measurement_seconds"])
        drain_seconds = float(metadata["drain_seconds"])
        phases = [("phase_a", 0.0, measurement_seconds, arrivals)]
    if num_iters != WARMUP_REQUESTS + len(arrivals):
        raise OrionDurationError(
            f"client {tid} num_iters={num_iters} differs from manifest count "
            f"{WARMUP_REQUESTS + len(arrivals)}"
        )
    rows: list[dict[str, object]] = []
    output: Any | None = None

    with torch.inference_mode():
        for index in range(WARMUP_REQUESTS):
            submit_ns = time.monotonic_ns()
            output = _invoke_binding(artifact_binding)
            backend_lib.block(index)
            complete_ns = time.monotonic_ns()
            rows.append(
                _completed_row(
                    request_id=f"client{tid}-warmup{index:02d}",
                    client=tid,
                    role=role,
                    sequence=index,
                    scheduled_ns=submit_ns,
                    submit_ns=submit_ns,
                    complete_ns=complete_ns,
                    warmup=True,
                )
            )
            if index == 0:
                barriers[0].wait()

        barriers[0].wait()
        barriers[0].wait()
        if phase_manifest_text:
            client_barrier.wait()
            activation = wait_for_phase(phases[0][0])
            epoch_ns = int(activation["epoch_ns"])
            client_barrier.wait()
        else:
            epoch_ns = _measurement_epoch(client_barrier)
        drain_deadline_ns = epoch_ns + int(
            (measurement_seconds + drain_seconds) * 1e9
        )
        timed_out = False
        position = 0
        dispatched = 0
        for phase_name, phase_start, phase_duration, phase_arrivals in phases:
            if phase_manifest_text:
                activation = wait_for_phase(phase_name)
                if int(activation["epoch_ns"]) != epoch_ns:
                    raise OrionDurationError("phase activation epoch changed")
                phase_deadline_ns = int(activation["phase_end_ns"])
            else:
                phase_deadline_ns = drain_deadline_ns
            for phase_position, arrival in enumerate(phase_arrivals):
                scheduled_ns = epoch_ns + int(
                    (phase_start + arrival.offset_seconds) * 1e9
                )
                _wait_until(scheduled_ns)
                if time.monotonic_ns() >= phase_deadline_ns:
                    for remaining in phase_arrivals[phase_position:]:
                        rows.append(
                            _timeout_row(
                                request_id=f"{phase_name}:{remaining.request_id}",
                                client=tid,
                                role=role,
                                sequence=position,
                                scheduled_ns=epoch_ns
                                + int((phase_start + remaining.offset_seconds) * 1e9),
                                phase=phase_name,
                                timing_basis="not_dispatched_before_phase_boundary",
                            )
                        )
                        position += 1
                    break
                if time.monotonic_ns() >= drain_deadline_ns:
                    for remaining in phase_arrivals[phase_position:]:
                        rows.append(
                            _timeout_row(
                                request_id=f"{phase_name}:{remaining.request_id}",
                                client=tid,
                                role=role,
                                sequence=position,
                                scheduled_ns=epoch_ns
                                + int((phase_start + remaining.offset_seconds) * 1e9),
                                phase=phase_name,
                            )
                        )
                        position += 1
                    timed_out = True
                    break
                submit_ns = time.monotonic_ns()
                output = _invoke_binding(artifact_binding)
                backend_lib.block(WARMUP_REQUESTS + dispatched)
                dispatched += 1
                complete_ns = time.monotonic_ns()
                if complete_ns > drain_deadline_ns:
                    rows.append(
                        _timeout_row(
                            request_id=f"{phase_name}:{arrival.request_id}",
                            client=tid,
                            role=role,
                            sequence=position,
                            scheduled_ns=scheduled_ns,
                            submit_ns=submit_ns,
                            start_ns=submit_ns,
                            complete_ns=complete_ns,
                            phase=phase_name,
                        )
                    )
                    position += 1
                    for remaining in phase_arrivals[phase_position + 1 :]:
                        rows.append(
                            _timeout_row(
                                request_id=f"{phase_name}:{remaining.request_id}",
                                client=tid,
                                role=role,
                                sequence=position,
                                scheduled_ns=epoch_ns
                                + int((phase_start + remaining.offset_seconds) * 1e9),
                                phase=phase_name,
                            )
                        )
                        position += 1
                    timed_out = True
                    break
                rows.append(
                    _completed_row(
                        request_id=f"{phase_name}:{arrival.request_id}",
                        client=tid,
                        role=role,
                        sequence=position,
                        scheduled_ns=scheduled_ns,
                        submit_ns=submit_ns,
                        complete_ns=complete_ns,
                        warmup=False,
                        phase=phase_name,
                        boundary_overlap=complete_ns > phase_deadline_ns,
                    )
                )
                position += 1
            if timed_out:
                for later_name, later_start, _, later_arrivals in phases[
                    phases.index((phase_name, phase_start, phase_duration, phase_arrivals)) + 1 :
                ]:
                    for remaining in later_arrivals:
                        rows.append(
                            _timeout_row(
                                request_id=f"{later_name}:{remaining.request_id}",
                                client=tid,
                                role=role,
                                sequence=position,
                                scheduled_ns=epoch_ns
                                + int((later_start + remaining.offset_seconds) * 1e9),
                                phase=later_name,
                            )
                        )
                        position += 1
                break

    has_timeout = any(row["status"] == "timed_out" for row in rows)
    if timed_out and not has_timeout:
        raise OrionDurationError("client marked finished without timeout evidence")
    if has_timeout:
        backend_lib.costm_capture_finish_client()
    barriers[0].wait()
    backend_lib.costm_capture_set_bypass(True)
    if output is None:
        raise OrionDurationError("model produced no output")
    correctness = _correctness(output, batchsize, artifact_binding)
    _write_results(
        result_dir=Path(result_text),
        tid=tid,
        role=role,
        rows=rows,
        correctness=correctness,
        measurement_seconds=measurement_seconds,
    )
    if correctness["passed"] is not True:
        raise OrionDurationError(f"client {tid} output differs from artifact reference")
