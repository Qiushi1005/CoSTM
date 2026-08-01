"""Low-overhead GPU and process resource sampling for CoSTM experiments."""

from __future__ import annotations

import csv
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Protocol


MIB = 1024 * 1024
DEFAULT_INTERVAL_SECONDS = 0.2
DEFAULT_COMMAND_TIMEOUT_SECONDS = 2.0
DEFAULT_JOIN_TIMEOUT_SECONDS = 2 * DEFAULT_COMMAND_TIMEOUT_SECONDS + 1.0

RESOURCE_VALUE_FIELDS = (
    "gpu_index",
    "gpu_uuid",
    "gpu_util_percent",
    "memory_util_percent",
    "memory_used_mib",
    "memory_total_mib",
    "power_watts",
    "temperature_c",
    "sm_clock_mhz",
    "processes_json",
)
RESOURCE_FIELDS = (
    "provider",
    *RESOURCE_VALUE_FIELDS,
    "sample_status",
    "sample_error",
    "unavailable_fields",
)
RESOURCE_CSV_FIELDS = ("timestamp_ns", *RESOURCE_FIELDS)
RESOURCE_TELEMETRY_FIELDS = (
    "gpu_util_percent",
    "memory_util_percent",
    "memory_used_mib",
    "memory_total_mib",
    "power_watts",
    "temperature_c",
    "sm_clock_mhz",
)


class ResourceSamplingError(RuntimeError):
    """Raised when resource evidence cannot be collected completely."""


class ResourceProvider(Protocol):
    """Interface implemented by resource sampling backends."""

    name: str

    def sample(self) -> Mapping[str, object] | Iterable[Mapping[str, object]]:
        """Return one or more rows using the stable resource schema."""


def _error_text(error: BaseException) -> str:
    text = str(error).strip()
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def _cpu_rss_mib(pid: int) -> float | None:
    try:
        lines = (Path("/proc") / str(pid) / "status").read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("VmRSS:"):
            fields = line.split()
            if len(fields) >= 2:
                try:
                    return float(fields[1]) / 1024.0
                except ValueError:
                    return None
    return None


def _empty_values() -> dict[str, object]:
    return {field: "" for field in RESOURCE_VALUE_FIELDS}


def _unavailable_row(provider: str, error: str) -> dict[str, object]:
    row = _empty_values()
    row.update(
        {
            "provider": provider,
            "sample_status": "unavailable",
            "sample_error": error,
            "unavailable_fields": list(RESOURCE_VALUE_FIELDS),
        }
    )
    return row


def _finalize_provider_row(
    provider: str,
    values: Mapping[str, object],
    errors: Mapping[str, str] | None = None,
) -> dict[str, object]:
    errors = dict(errors or {})
    row = _empty_values()
    row.update({field: values[field] for field in RESOURCE_VALUE_FIELDS if field in values})
    unavailable = [
        field
        for field in RESOURCE_VALUE_FIELDS
        if row[field] is None or row[field] == ""
    ]
    for field in unavailable:
        row[field] = ""
    if all(field in unavailable for field in RESOURCE_TELEMETRY_FIELDS):
        status = "unavailable"
    elif unavailable:
        status = "partial"
    else:
        status = "ok"
    row.update(
        {
            "provider": provider,
            "sample_status": status,
            "sample_error": json.dumps(errors, sort_keys=True) if errors else "",
            "unavailable_fields": unavailable,
        }
    )
    return row


class NvmlProvider:
    """Collect GPU and per-process data through the Python NVML bindings."""

    name = "nvml"

    def __init__(self, nvml: Any, gpu_index: int = 0) -> None:
        self._nvml = nvml
        self.gpu_index = gpu_index
        self._closed = False
        nvml.nvmlInit()
        try:
            self._handle = nvml.nvmlDeviceGetHandleByIndex(gpu_index)
        except BaseException:
            try:
                nvml.nvmlShutdown()
            finally:
                self._closed = True
            raise

    def _read(
        self,
        field: str,
        function: Callable[[], object],
        values: dict[str, object],
        errors: dict[str, str],
        transform: Callable[[object], object] | None = None,
    ) -> None:
        try:
            value = function()
            values[field] = transform(value) if transform else value
        except BaseException as error:
            errors[field] = _error_text(error)

    def _processes(self) -> list[dict[str, object]]:
        getter_errors: list[str] = []
        raw_processes: list[object] | None = None
        for name in (
            "nvmlDeviceGetComputeRunningProcesses_v3",
            "nvmlDeviceGetComputeRunningProcesses_v2",
            "nvmlDeviceGetComputeRunningProcesses",
        ):
            candidate = getattr(self._nvml, name, None)
            if candidate is None:
                continue
            try:
                raw_processes = list(candidate(self._handle))
                break
            except BaseException as error:
                getter_errors.append(f"{name}: {_error_text(error)}")
        if raw_processes is None:
            detail = "; ".join(getter_errors) or "no query symbol is available"
            raise ResourceSamplingError(f"NVML compute-process queries failed: {detail}")

        not_available = getattr(self._nvml, "NVML_VALUE_NOT_AVAILABLE", None)
        processes: list[dict[str, object]] = []
        for process in raw_processes:
            pid = int(process.pid)
            used_bytes = getattr(process, "usedGpuMemory", None)
            if used_bytes is None or used_bytes == not_available or used_bytes < 0:
                gpu_memory_mib: float | None = None
            else:
                gpu_memory_mib = float(used_bytes) / MIB
            try:
                process_name = self._nvml.nvmlSystemGetProcessName(pid)
                if isinstance(process_name, bytes):
                    process_name = process_name.decode(errors="replace")
            except BaseException:
                process_name = ""
            processes.append(
                {
                    "pid": pid,
                    "process_name": str(process_name),
                    "gpu_memory_mib": gpu_memory_mib,
                    "cpu_rss_mib": _cpu_rss_mib(pid),
                }
            )
        return processes

    def sample(self) -> dict[str, object]:
        if self._closed:
            raise ResourceSamplingError("NVML provider is closed")
        values: dict[str, object] = {"gpu_index": self.gpu_index}
        errors: dict[str, str] = {}

        self._read("gpu_uuid", lambda: self._nvml.nvmlDeviceGetUUID(self._handle), values, errors)
        if isinstance(values.get("gpu_uuid"), bytes):
            values["gpu_uuid"] = values["gpu_uuid"].decode(errors="replace")

        try:
            utilization = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
            values["gpu_util_percent"] = float(utilization.gpu)
            values["memory_util_percent"] = float(utilization.memory)
        except BaseException as error:
            text = _error_text(error)
            errors["gpu_util_percent"] = text
            errors["memory_util_percent"] = text

        try:
            memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            values["memory_used_mib"] = float(memory.used) / MIB
            values["memory_total_mib"] = float(memory.total) / MIB
        except BaseException as error:
            text = _error_text(error)
            errors["memory_used_mib"] = text
            errors["memory_total_mib"] = text

        self._read(
            "power_watts",
            lambda: self._nvml.nvmlDeviceGetPowerUsage(self._handle),
            values,
            errors,
            lambda value: float(value) / 1000.0,
        )
        self._read(
            "temperature_c",
            lambda: self._nvml.nvmlDeviceGetTemperature(
                self._handle, self._nvml.NVML_TEMPERATURE_GPU
            ),
            values,
            errors,
            float,
        )
        self._read(
            "sm_clock_mhz",
            lambda: self._nvml.nvmlDeviceGetClockInfo(
                self._handle, self._nvml.NVML_CLOCK_SM
            ),
            values,
            errors,
            float,
        )
        self._read("processes_json", self._processes, values, errors)
        return _finalize_provider_row(self.name, values, errors)

    def close(self) -> None:
        if not self._closed:
            self._nvml.nvmlShutdown()
            self._closed = True


CommandRunner = Callable[[list[str], float], subprocess.CompletedProcess[str]]


def _run_command(command: list[str], timeout_seconds: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        text=True,
        capture_output=True,
        check=False,
        timeout=timeout_seconds,
    )


def _parse_number(value: str) -> float | None:
    normalized = value.strip()
    if not normalized or normalized.upper() in {"N/A", "NA", "[NOT SUPPORTED]"}:
        return None
    try:
        return float(normalized)
    except ValueError:
        return None


class NvidiaSmiProvider:
    """Bounded-command fallback using the stable ``nvidia-smi`` CSV interface."""

    name = "nvidia-smi"
    _GPU_QUERY = (
        "index",
        "uuid",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.total",
        "power.draw",
        "temperature.gpu",
        "clocks.current.sm",
    )

    def __init__(
        self,
        gpu_index: int = 0,
        *,
        executable: str = "nvidia-smi",
        timeout_seconds: float = DEFAULT_COMMAND_TIMEOUT_SECONDS,
        runner: CommandRunner = _run_command,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.gpu_index = gpu_index
        self.executable = executable
        self.timeout_seconds = timeout_seconds
        self._runner = runner

    def _run(self, query: str) -> subprocess.CompletedProcess[str]:
        return self._runner(
            [
                self.executable,
                query,
                "--format=csv,noheader,nounits",
                "--id",
                str(self.gpu_index),
            ],
            self.timeout_seconds,
        )

    @staticmethod
    def _csv_rows(text: str) -> list[list[str]]:
        return [
            [field.strip() for field in row]
            for row in csv.reader(text.splitlines())
            if row
        ]

    def _processes(self, gpu_uuid: str) -> list[dict[str, object]]:
        query = "--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid"
        completed = self._run(query)
        if completed.returncode != 0:
            raise ResourceSamplingError(
                f"nvidia-smi process query failed ({completed.returncode}): "
                f"{completed.stderr.strip()}"
            )
        processes: list[dict[str, object]] = []
        for fields in self._csv_rows(completed.stdout):
            if len(fields) not in (3, 4):
                continue
            pid_text, process_name, memory_text = fields[:3]
            if len(fields) == 4 and gpu_uuid and fields[3] != gpu_uuid:
                continue
            try:
                pid = int(pid_text)
            except ValueError:
                continue
            processes.append(
                {
                    "pid": pid,
                    "process_name": process_name,
                    "gpu_memory_mib": _parse_number(memory_text),
                    "cpu_rss_mib": _cpu_rss_mib(pid),
                }
            )
        return processes

    def sample(self) -> dict[str, object]:
        query = f"--query-gpu={','.join(self._GPU_QUERY)}"
        try:
            completed = self._run(query)
        except (OSError, subprocess.TimeoutExpired) as error:
            return _unavailable_row(self.name, _error_text(error))
        if completed.returncode != 0:
            return _unavailable_row(
                self.name,
                f"nvidia-smi GPU query failed ({completed.returncode}): "
                f"{completed.stderr.strip()}",
            )
        rows = self._csv_rows(completed.stdout)
        if not rows or len(rows[0]) != len(self._GPU_QUERY):
            return _unavailable_row(self.name, "nvidia-smi returned an invalid GPU row")

        raw = dict(zip(self._GPU_QUERY, rows[0]))
        field_map = {
            "index": "gpu_index",
            "uuid": "gpu_uuid",
            "utilization.gpu": "gpu_util_percent",
            "utilization.memory": "memory_util_percent",
            "memory.used": "memory_used_mib",
            "memory.total": "memory_total_mib",
            "power.draw": "power_watts",
            "temperature.gpu": "temperature_c",
            "clocks.current.sm": "sm_clock_mhz",
        }
        values: dict[str, object] = {}
        errors: dict[str, str] = {}
        for query_field, output_field in field_map.items():
            if query_field == "uuid":
                value: object | None = raw[query_field] or None
            else:
                value = _parse_number(raw[query_field])
            if value is None:
                errors[output_field] = f"nvidia-smi reported {raw[query_field]!r}"
            else:
                values[output_field] = value

        try:
            values["processes_json"] = self._processes(str(values.get("gpu_uuid", "")))
        except (OSError, subprocess.TimeoutExpired, ResourceSamplingError) as error:
            errors["processes_json"] = _error_text(error)
        return _finalize_provider_row(self.name, values, errors)


class UnavailableProvider:
    """Provider that preserves why neither supported backend could start."""

    name = "unavailable"

    def __init__(self, errors: Iterable[str]) -> None:
        self._error = "; ".join(error for error in errors if error)

    def sample(self) -> dict[str, object]:
        return _unavailable_row(self.name, self._error or "resource backend unavailable")


def create_resource_provider(gpu_index: int = 0) -> ResourceProvider:
    """Create an NVML provider, falling back to a bounded ``nvidia-smi`` query."""

    errors: list[str] = []
    try:
        nvml = importlib.import_module("pynvml")
        return NvmlProvider(nvml, gpu_index=gpu_index)
    except BaseException as error:
        errors.append(f"NVML unavailable: {_error_text(error)}")

    executable = shutil.which("nvidia-smi")
    if executable:
        return NvidiaSmiProvider(gpu_index=gpu_index, executable=executable)
    errors.append("nvidia-smi unavailable: executable not found")
    return UnavailableProvider(errors)


class ResourceSampler:
    """Write timestamped provider samples to CSV on a monotonic schedule."""

    def __init__(
        self,
        output_path: Path | str,
        *,
        interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
        provider: ResourceProvider | None = None,
        join_timeout_seconds: float = DEFAULT_JOIN_TIMEOUT_SECONDS,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        if join_timeout_seconds <= 0:
            raise ValueError("join_timeout_seconds must be positive")
        self.output_path = Path(output_path)
        self.interval_seconds = interval_seconds
        self.provider = provider or create_resource_provider()
        self.join_timeout_seconds = join_timeout_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle: Any | None = None
        self._writer: csv.DictWriter | None = None
        self._rows_written = 0
        self._thread_error: BaseException | None = None
        self._last_timestamp_ns = -1
        self._io_lock = threading.Lock()
        self._stopped = False

    def start(self) -> None:
        if self._thread is not None:
            raise ResourceSamplingError("resource sampler already started")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._handle = self.output_path.open("x", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._handle, fieldnames=RESOURCE_CSV_FIELDS)
            self._writer.writeheader()
            self._handle.flush()
        except BaseException:
            if self._handle is not None:
                self._handle.close()
            self._handle = None
            self._writer = None
            raise
        self._thread = threading.Thread(
            target=self._run,
            name=f"costm-resource-sampler-{os.getpid()}",
            daemon=True,
        )
        self._thread.start()

    def _provider_rows(self) -> list[Mapping[str, object]]:
        sampled = self.provider.sample()
        if isinstance(sampled, Mapping):
            return [sampled]
        if isinstance(sampled, (str, bytes)):
            raise TypeError("resource provider returned text instead of rows")
        rows = list(sampled)
        if not all(isinstance(row, Mapping) for row in rows):
            raise TypeError("resource provider returned a non-mapping row")
        return rows

    def _normalize_row(
        self, raw: Mapping[str, object], *, timestamp_ns: int
    ) -> dict[str, object]:
        provider_name = str(raw.get("provider") or getattr(self.provider, "name", "unknown"))
        values = {field: raw.get(field, "") for field in RESOURCE_VALUE_FIELDS}

        raw_unavailable = raw.get("unavailable_fields", [])
        if isinstance(raw_unavailable, str):
            try:
                decoded = json.loads(raw_unavailable)
                unavailable = list(decoded) if isinstance(decoded, list) else []
            except json.JSONDecodeError:
                unavailable = []
        elif isinstance(raw_unavailable, Iterable):
            unavailable = [str(field) for field in raw_unavailable]
        else:
            unavailable = []
        unavailable.extend(
            field
            for field in RESOURCE_VALUE_FIELDS
            if (values[field] is None or values[field] == "") and field not in unavailable
        )

        explicit_status = str(raw.get("sample_status", ""))
        if explicit_status in {"ok", "partial", "unavailable"}:
            status = explicit_status
        elif len(unavailable) == len(RESOURCE_VALUE_FIELDS):
            status = "unavailable"
        elif unavailable:
            status = "partial"
        else:
            status = "ok"

        if timestamp_ns < self._last_timestamp_ns:
            timestamp_ns = self._last_timestamp_ns
        self._last_timestamp_ns = timestamp_ns
        row: dict[str, object] = {
            "timestamp_ns": timestamp_ns,
            "provider": provider_name,
            **values,
            "sample_status": status,
            "sample_error": raw.get("sample_error", ""),
            "unavailable_fields": sorted(set(unavailable)),
        }
        for field in ("processes_json", "unavailable_fields"):
            value = row[field]
            if not isinstance(value, str):
                row[field] = json.dumps(value, sort_keys=True, separators=(",", ":"))
        if not isinstance(row["sample_error"], str):
            row["sample_error"] = json.dumps(
                row["sample_error"], sort_keys=True, separators=(",", ":")
            )
        return row

    def _write_rows(
        self, rows: Iterable[Mapping[str, object]], *, timestamp_ns: int
    ) -> None:
        with self._io_lock:
            if self._writer is None or self._handle is None:
                raise ResourceSamplingError("resource output is not open")
            for raw in rows:
                self._writer.writerow(
                    self._normalize_row(raw, timestamp_ns=timestamp_ns)
                )
                self._rows_written += 1
            self._handle.flush()

    @staticmethod
    def _next_deadline_ns(
        previous_deadline_ns: int, now_ns: int, interval_ns: int
    ) -> int:
        deadline_ns = previous_deadline_ns + interval_ns
        if deadline_ns <= now_ns:
            missed = (now_ns - deadline_ns) // interval_ns + 1
            deadline_ns += missed * interval_ns
        return deadline_ns

    def _run(self) -> None:
        interval_ns = max(1, int(self.interval_seconds * 1e9))
        next_sample_ns = time.monotonic_ns()
        try:
            while True:
                sample_started_ns = time.monotonic_ns()
                try:
                    self._write_rows(
                        self._provider_rows(), timestamp_ns=sample_started_ns
                    )
                except BaseException as error:
                    self._write_rows(
                        [
                            _unavailable_row(
                                getattr(self.provider, "name", "unknown"),
                                _error_text(error),
                            )
                        ],
                        timestamp_ns=sample_started_ns,
                    )
                if self._stop_event.is_set():
                    return
                next_sample_ns = self._next_deadline_ns(
                    next_sample_ns, time.monotonic_ns(), interval_ns
                )
                wait_seconds = max(
                    0.0, (next_sample_ns - time.monotonic_ns()) / 1e9
                )
                if self._stop_event.wait(wait_seconds):
                    return
        except BaseException as error:
            self._thread_error = error

    def _close_resources(self) -> BaseException | None:
        close_error: BaseException | None = None
        close = getattr(self.provider, "close", None)
        if callable(close):
            try:
                close()
            except BaseException as error:
                close_error = error
        with self._io_lock:
            if self._handle is not None:
                self._handle.close()
                self._handle = None
            self._writer = None
        return close_error

    def stop(self) -> None:
        thread = self._thread
        if thread is None:
            raise ResourceSamplingError("resource sampler is not running")
        if self._stopped:
            return
        self._stop_event.set()
        thread.join(timeout=self.join_timeout_seconds)
        thread_alive = thread.is_alive()
        close_error = self._close_resources()
        self._stopped = True

        if thread_alive:
            raise ResourceSamplingError("resource sampler thread did not stop")
        if self._thread_error is not None:
            raise ResourceSamplingError(
                f"resource sampler failed: {_error_text(self._thread_error)}"
            ) from self._thread_error
        if close_error is not None:
            raise ResourceSamplingError(
                f"resource provider close failed: {_error_text(close_error)}"
            ) from close_error
        if self._rows_written == 0:
            raise ResourceSamplingError("no resource samples were written")

    def __enter__(self) -> "ResourceSampler":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.stop()
