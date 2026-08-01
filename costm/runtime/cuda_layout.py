"""Discover the exact CUDA wheel libraries used by the selected Python."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sysconfig


class CudaLayoutError(RuntimeError):
    """Raised when a CUDA wheel layout is incomplete or ambiguous."""


@dataclass(frozen=True)
class CudaLayout:
    purelib: Path
    nvidia_root: Path
    include_dirs: tuple[Path, ...]
    cudart: Path
    cudnn: Path
    cublas: Path
    cublas_lt: Path
    runpaths: tuple[Path, ...]
    header_cuda_version: int
    library_cuda_major: int
    header_library_version_mismatch: bool

    @property
    def libraries(self) -> dict[str, Path]:
        return {
            "cudart": self.cudart,
            "cudnn": self.cudnn,
            "cublas": self.cublas,
            "cublasLt": self.cublas_lt,
        }


def current_python_purelib() -> Path:
    value = sysconfig.get_path("purelib")
    if not value:
        raise CudaLayoutError("selected Python has no purelib path")
    return Path(value).resolve(strict=True)


def _exact_library(directory: Path, stem: str) -> Path:
    pattern = re.compile(rf"^{re.escape(stem)}\.so\.(\d+(?:\.\d+)*)$")
    candidates = sorted(
        (
            candidate
            for candidate in directory.glob(f"{stem}.so.*")
            if pattern.fullmatch(candidate.name)
            and candidate.is_file()
            and not candidate.is_symlink()
        ),
        key=lambda candidate: candidate.name,
    )
    if not candidates:
        raise CudaLayoutError(f"missing exact versioned {stem} in {directory}")
    if len(candidates) != 1:
        rendered = ", ".join(candidate.name for candidate in candidates)
        raise CudaLayoutError(f"ambiguous exact versioned {stem} in {directory}: {rendered}")
    return candidates[0].resolve(strict=True)


def _require_header(directory: Path, name: str) -> Path:
    path = directory / name
    if not path.is_file():
        raise CudaLayoutError(f"missing CUDA build header: {path}")
    return path.resolve(strict=True)


def _header_version(header: Path) -> int:
    text = header.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"^\s*#\s*define\s+CUDART_VERSION\s+(\d+)\b", text, re.MULTILINE)
    if match is None:
        raise CudaLayoutError(f"cannot determine CUDART_VERSION from {header}")
    return int(match.group(1))


def _library_major(library: Path, stem: str) -> int:
    match = re.fullmatch(rf"{re.escape(stem)}\.so\.(\d+)(?:\.\d+)*", library.name)
    if match is None:
        raise CudaLayoutError(f"cannot determine CUDA library major from {library}")
    return int(match.group(1))


def discover_cuda_layout(
    purelib: Path | None = None,
    *,
    system_include: Path | None = None,
    supplemental_include: Path | None = None,
) -> CudaLayout:
    """Return exact wheel libraries and a matching CUDA header layout."""

    selected_purelib = (purelib or current_python_purelib()).resolve(strict=True)
    nvidia_root = selected_purelib / "nvidia"
    if not nvidia_root.is_dir():
        raise CudaLayoutError(f"selected Python has no nvidia wheel tree: {nvidia_root}")

    runtime_lib = nvidia_root / "cuda_runtime" / "lib"
    cudnn_lib = nvidia_root / "cudnn" / "lib"
    cublas_lib = nvidia_root / "cublas" / "lib"
    runtime_include = nvidia_root / "cuda_runtime" / "include"
    nvcc_include = nvidia_root / "cuda_nvcc" / "include"
    cudnn_include = nvidia_root / "cudnn" / "include"
    cublas_include = nvidia_root / "cublas" / "include"
    selected_system_include = (
        runtime_include if system_include is None else system_include
    ).resolve(strict=True)
    selected_supplemental_include = (
        supplemental_include.resolve(strict=True)
        if supplemental_include is not None
        else None
    )

    _require_header(selected_system_include, "cuda_runtime.h")
    _require_header(selected_system_include, "cuda.h")
    if system_include is None:
        _require_header(nvcc_include / "crt", "host_config.h")
    _require_header(cudnn_include, "cudnn.h")
    _require_header(cublas_include, "cublas.h")
    _require_header(cublas_include, "cublasLt.h")

    cudart = _exact_library(runtime_lib, "libcudart")
    cudnn = _exact_library(cudnn_lib, "libcudnn")
    cublas = _exact_library(cublas_lib, "libcublas")
    cublas_lt = _exact_library(cublas_lib, "libcublasLt")
    header_cuda_version = _header_version(selected_system_include / "cuda_runtime_api.h")
    library_cuda_major = _library_major(cudart, "libcudart")

    return CudaLayout(
        purelib=selected_purelib,
        nvidia_root=nvidia_root.resolve(strict=True),
        include_dirs=(
            selected_system_include,
            *(() if system_include is not None else (nvcc_include.resolve(strict=True),)),
            *(
                ()
                if selected_supplemental_include is None
                else (selected_supplemental_include,)
            ),
            cudnn_include.resolve(strict=True),
            cublas_include.resolve(strict=True),
        ),
        cudart=cudart,
        cudnn=cudnn,
        cublas=cublas,
        cublas_lt=cublas_lt,
        runpaths=(
            runtime_lib.resolve(strict=True),
            cudnn_lib.resolve(strict=True),
            cublas_lib.resolve(strict=True),
        ),
        header_cuda_version=header_cuda_version,
        library_cuda_major=library_cuda_major,
        header_library_version_mismatch=header_cuda_version // 1000 != library_cuda_major,
    )
