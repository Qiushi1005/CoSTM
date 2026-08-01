"""Pinned TVM and CUDA compiler discovery for static artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Mapping


TVM_VERSION = "0.20.0"
CUDA_RELEASE = "11.5"
PYTHON_RELEASE = "3.10"
PINNED_PYTHON = Path(os.environ.get("COSTM_BUILD_PYTHON", sys.executable))
PINNED_PYTHON_SOABI = "cpython-310-x86_64-linux-gnu"
LIBTVM_SHA256 = "8495af0b3ae8cd988694dc9a14852d73be393bc6f058dd469ea8d356ad373268"
PINNED_TREE_MANIFEST_SHA256 = (
    "20066e439385af1afefaa12f4fe47d87092621d410466fa96215b81e6a2374c7"
)
TREE_MANIFEST = ".costm-tree-manifest.json"
ARCHIVE_MARKER = ".costm-archive-sha256"
_SOURCE_METADATA_FILES = frozenset({TREE_MANIFEST, ARCHIVE_MARKER})
_NVCC_RELEASE_RE = re.compile(r"\brelease\s+(\d+\.\d+)\b")
_TVM_VERSION_RE = re.compile(
    r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", re.MULTILINE
)
_PROBE_PATH = "/usr/bin"


class ToolchainError(RuntimeError):
    """The local compiler toolchain does not satisfy the pinned contract."""


@dataclass(frozen=True)
class TvmToolchain:
    """Resolved paths and versions needed by the offline artifact builder."""

    source_root: Path
    library_root: Path
    nvcc: Path
    tvm_version: str
    cuda_release: str
    python: Path
    python_version: str
    python_soabi: str

    def environment(self, base: Mapping[str, str]) -> dict[str, str]:
        """Return a child-process environment without mutating ``base``."""

        result = dict(base)
        result["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                (os.fspath(self.source_root / "python"), result.get("PYTHONPATH")),
            )
        )
        result["TVM_LIBRARY_PATH"] = os.fspath(self.library_root)
        result["TVM_FFI"] = "cython"
        result["PYTHONDONTWRITEBYTECODE"] = "1"
        result["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(
                None,
                (os.fspath(self.library_root), result.get("LD_LIBRARY_PATH")),
            )
        )
        return result


def _isolated_python_environment(
    library_root: Path | None = None,
) -> dict[str, str]:
    """Return the fixed environment used by trust-boundary Python probes."""

    environment = {
        "PATH": _PROBE_PATH,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if library_root is not None:
        library_path = os.fspath(library_root.resolve())
        environment.update(
            {
                "LD_LIBRARY_PATH": library_path,
                "TVM_FFI": "cython",
                "TVM_LIBRARY_PATH": library_path,
            }
        )
    return environment


def _nvcc_release(nvcc: Path) -> str:
    try:
        completed = subprocess.run(
            [os.fspath(nvcc), "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ToolchainError(f"could not execute CUDA compiler {nvcc}: {error}") from error
    output = "\n".join((completed.stdout, completed.stderr))
    if completed.returncode != 0:
        raise ToolchainError(
            f"CUDA compiler {nvcc} exited with status {completed.returncode}: "
            f"{output.strip()}"
        )
    match = _NVCC_RELEASE_RE.search(output)
    if match is None:
        raise ToolchainError(f"could not parse CUDA release from {nvcc}: {output.strip()}")
    return match.group(1)


def _tvm_source_version(source_root: Path) -> str:
    version_file = source_root / "version.py"
    try:
        content = version_file.read_text(encoding="utf-8")
    except OSError as error:
        raise ToolchainError(f"could not read TVM version marker {version_file}: {error}") from error
    match = _TVM_VERSION_RE.search(content)
    if match is None:
        raise ToolchainError(f"could not parse TVM source version from {version_file}")
    return match.group(1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise ToolchainError(f"could not hash toolchain file {path}: {error}") from error
    return digest.hexdigest()


def _source_tree_entries(root: Path) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    try:
        for directory, directory_names, file_names in os.walk(root, followlinks=False):
            directory_names.sort()
            file_names.sort()
            directory_path = Path(directory)
            for name in directory_names:
                path = directory_path / name
                relative = path.relative_to(root).as_posix()
                if path.is_symlink() or not path.is_dir():
                    raise ToolchainError(
                        f"pinned TVM source integrity failure at {relative}"
                    )
                entries.append(
                    {
                        "kind": "directory",
                        "mode": path.stat().st_mode & 0o777,
                        "path": relative,
                    }
                )
            for name in file_names:
                path = directory_path / name
                relative = path.relative_to(root).as_posix()
                if len(Path(relative).parts) == 1 and name in _SOURCE_METADATA_FILES:
                    continue
                if path.is_symlink() or not path.is_file():
                    raise ToolchainError(
                        f"pinned TVM source integrity failure at {relative}"
                    )
                entries.append(
                    {
                        "bytes": path.stat().st_size,
                        "kind": "file",
                        "mode": path.stat().st_mode & 0o777,
                        "path": relative,
                        "sha256": _sha256(path),
                    }
                )
    except OSError as error:
        raise ToolchainError(f"could not verify pinned TVM source: {error}") from error
    return sorted(entries, key=lambda entry: str(entry["path"]))


def _validate_source_tree(source_root: Path, trusted_manifest_sha256: str) -> None:
    manifest_path = source_root / TREE_MANIFEST
    marker_path = source_root / ARCHIVE_MARKER
    try:
        manifest_text = manifest_path.read_text(encoding="utf-8")
        marker = marker_path.read_text(encoding="ascii").strip()
        manifest = json.loads(manifest_text)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ToolchainError(f"pinned TVM source metadata is invalid: {error}") from error
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if manifest_text != canonical or digest != trusted_manifest_sha256:
        raise ToolchainError("pinned TVM source trusted manifest digest mismatch")
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or marker != manifest.get("archive_sha256")
        or manifest.get("entries") != _source_tree_entries(source_root)
    ):
        raise ToolchainError("pinned TVM source integrity mismatch")


def _validate_pinned_source_tree(source_root: Path) -> None:
    _validate_source_tree(source_root, PINNED_TREE_MANIFEST_SHA256)


def _python_identity(python: Path) -> tuple[Path, str, str]:
    python = python.absolute()
    program = (
        "import json,sys,sysconfig;"
        "print(json.dumps({'executable':sys.executable,"
        "'release':f'{sys.version_info.major}.{sys.version_info.minor}',"
        "'soabi':sysconfig.get_config_var('SOABI')}))"
    )
    try:
        completed = subprocess.run(
            [os.fspath(python), "-I", "-c", program],
            check=False,
            capture_output=True,
            cwd="/",
            env=_isolated_python_environment(),
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ToolchainError(f"could not execute Python {python}: {error}") from error
    if completed.returncode != 0:
        raise ToolchainError(
            f"Python {python} exited with status {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )
    try:
        identity = json.loads(completed.stdout)
        executable = Path(identity["executable"]).absolute()
        release = identity["release"]
        soabi = identity["soabi"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ToolchainError(f"could not parse Python identity from {python}") from error
    if release != PYTHON_RELEASE:
        raise ToolchainError(f"expected Python {PYTHON_RELEASE}, found {release}")
    if not isinstance(soabi, str) or not soabi:
        raise ToolchainError(f"Python {python} did not report a SOABI")
    return executable, release, soabi


def _resolve_toolchain(
    source_root: Path,
    library_root: Path,
    nvcc: Path,
    *,
    python: Path,
    expected_libtvm_sha256: str,
) -> TvmToolchain:
    """Resolve a toolchain against an explicit library digest for test fixtures."""

    source_root = Path(source_root)
    library_root = Path(library_root)
    nvcc = Path(nvcc)
    required = (
        (source_root / "python/tvm", "directory"),
        (library_root / "libtvm.so", "file"),
        (nvcc, "file"),
    )
    missing = [
        os.fspath(path)
        for path, expected_type in required
        if not (path.is_dir() if expected_type == "directory" else path.is_file())
    ]
    if missing:
        raise ToolchainError(f"missing TVM toolchain paths: {missing}")

    source_version = _tvm_source_version(source_root)
    if source_version != TVM_VERSION:
        raise ToolchainError(
            f"expected TVM source {TVM_VERSION}, found {source_version}"
        )
    actual_libtvm_sha256 = _sha256(library_root / "libtvm.so")
    if actual_libtvm_sha256 != expected_libtvm_sha256:
        raise ToolchainError(
            "libtvm.so SHA-256 mismatch: "
            f"expected {expected_libtvm_sha256}, found {actual_libtvm_sha256}"
        )
    release = _nvcc_release(nvcc)
    if release != CUDA_RELEASE:
        raise ToolchainError(
            f"expected CUDA compiler {CUDA_RELEASE}, found {release}"
        )
    python_executable, python_version, python_soabi = _python_identity(python)
    return TvmToolchain(
        source_root.resolve(),
        library_root.resolve(),
        nvcc.resolve(),
        source_version,
        release,
        python_executable,
        python_version,
        python_soabi,
    )


def _validate_tvm_import(toolchain: TvmToolchain) -> None:
    source_path = json.dumps(os.fspath((toolchain.source_root / "python").resolve()))
    program = (
        f"import json,sys;sys.path.insert(0,{source_path});"
        "import tvm;from tvm._ffi._cy3 import core;"
        "print(json.dumps({'version':tvm.__version__,'module':tvm.__file__,"
        "'core':core.__file__}))"
    )
    try:
        completed = subprocess.run(
            [os.fspath(toolchain.python), "-I", "-c", program],
            check=False,
            capture_output=True,
            cwd="/",
            env=_isolated_python_environment(toolchain.library_root),
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ToolchainError(f"could not import pinned TVM: {error}") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise ToolchainError(f"could not import pinned TVM: {detail}")
    try:
        result = json.loads(completed.stdout.splitlines()[-1])
        version = result["version"]
        module = Path(result["module"]).resolve()
        core_module = Path(result["core"]).resolve()
    except (IndexError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ToolchainError("could not parse pinned TVM import probe") from error
    expected_package = (toolchain.source_root / "python/tvm").resolve()
    for imported_path in (module, core_module):
        try:
            imported_path.relative_to(expected_package)
        except ValueError as error:
            raise ToolchainError(
                f"pinned TVM import resolved outside source tree: {imported_path}"
            ) from error
    if version != TVM_VERSION:
        raise ToolchainError(f"expected imported TVM {TVM_VERSION}, found {version}")
    expected_suffix = f".{toolchain.python_soabi}.so"
    if not core_module.name.endswith(expected_suffix):
        raise ToolchainError(
            f"pinned TVM core has the wrong Python ABI: {core_module.name}"
        )


def resolve_toolchain(
    source_root: Path,
    library_root: Path,
    nvcc: Path,
    *,
    python: Path = PINNED_PYTHON,
) -> TvmToolchain:
    """Resolve the pinned TVM 0.20/CUDA 11.5 offline build toolchain."""

    _validate_pinned_source_tree(Path(source_root))
    toolchain = _resolve_toolchain(
        source_root,
        library_root,
        nvcc,
        python=python,
        expected_libtvm_sha256=LIBTVM_SHA256,
    )
    if (
        toolchain.python != PINNED_PYTHON.absolute()
        or toolchain.python_soabi != PINNED_PYTHON_SOABI
    ):
        raise ToolchainError(
            "expected pinned Python identity "
            f"{PINNED_PYTHON} [{PINNED_PYTHON_SOABI}], found "
            f"{toolchain.python} [{toolchain.python_soabi}]"
        )
    _validate_tvm_import(toolchain)
    return toolchain
