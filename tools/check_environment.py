#!/usr/bin/env python3
"""Report whether the host satisfies the CPU, CUDA, and Python prerequisites."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Sequence


MODULES = {
    "matplotlib": "3.10.8",
    "numpy": "2.2.6",
    "onnx": "1.16.2",
    "onnxruntime": "1.23.2",
    "pandas": "2.3.3",
    "scipy": "1.15.3",
    "seaborn": "0.13.2",
    "torch": "2.5.1",
    "torchvision": "0.20.1",
    "transformers": "4.46.3",
    "yolov5": "7.0.14",
}


def _command(arguments: Sequence[str], timeout: float = 10.0) -> dict[str, object]:
    executable = shutil.which(arguments[0])
    if executable is None:
        return {"available": False, "command": list(arguments)}
    completed = subprocess.run(arguments, text=True, capture_output=True, check=False, timeout=timeout)
    return {
        "available": True,
        "command": list(arguments),
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def _module(name: str, expected: str) -> dict[str, object]:
    try:
        module = importlib.import_module(name)
    except Exception as error:
        return {"available": False, "expected": expected, "error": f"{type(error).__name__}: {error}"}
    actual = str(getattr(module, "__version__", "unknown"))
    normalized = actual.split("+")[0]
    return {"available": True, "expected": expected, "actual": actual, "matches": normalized == expected}


def _gpu() -> dict[str, object]:
    result = _command(("nvidia-smi", "--query-gpu=index,name,compute_cap,multiprocessor_count,memory.total,driver_version", "--format=csv,noheader,nounits"))
    if result.get("returncode") != 0:
        return {**result, "available": False}
    rows = []
    for line in str(result["stdout"]).splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 6:
            rows.append({"index": int(fields[0]), "name": fields[1], "compute_capability": fields[2], "sm_count": int(fields[3]), "memory_mib": int(fields[4]), "driver": fields[5]})
    return {"available": bool(rows), "gpus": rows}


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plot", "v100", "ada4090"), default="plot")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    modules = {name: _module(name, version) for name, version in MODULES.items()}
    document = {
        "schema_version": 1,
        "mode": args.mode,
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "python": {"executable": sys.executable, "version": platform.python_version(), "required": "3.10.x"},
        "tools": {"g++": _command(("g++", "--version")), "nvcc": _command((os.environ.get("COSTM_V100_NVCC", "nvcc"), "--version"))},
        "gpu": _gpu(),
        "modules": modules,
    }
    failures = []
    if args.mode != "plot":
        if sys.version_info[:2] != (3, 10):
            failures.append("Python must be 3.10 for artifact construction")
        gpus = document["gpu"].get("gpus", []) if isinstance(document["gpu"], dict) else []
        expected_cc = "7.0" if args.mode == "v100" else "8.9"
        expected_count = 1 if args.mode == "v100" else 8
        if len(gpus) < expected_count or any(row["compute_capability"] != expected_cc for row in gpus[:expected_count]):
            failures.append(f"expected at least {expected_count} GPU(s) with compute capability {expected_cc}")
        for name in ("torch", "torchvision", "transformers", "onnx", "numpy"):
            if not modules[name].get("matches"):
                failures.append(f"Python module version differs: {name}")
    elif not all(modules[name].get("matches") for name in ("matplotlib", "numpy", "pandas", "seaborn")):
        failures.append("plotting dependency versions differ")
    document["valid"] = not failures
    document["failures"] = failures
    encoded = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.expanduser().resolve(strict=False).write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if not args.strict or not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
