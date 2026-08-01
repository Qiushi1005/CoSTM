#!/usr/bin/env python3
"""Stage and reproducibly build CoSTM's Orion native adapter."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.runtime.contracts import RuntimeLayout  # noqa: E402
from costm.runtime.cuda_layout import (  # noqa: E402
    CudaLayout,
    CudaLayoutError,
    current_python_purelib,
    discover_cuda_layout,
)
from tools.stage_orion_runtime import StageError, stage_runtime  # noqa: E402


SOURCE_COMMIT = "20f9469764fb96d94ce23a8e70615196e9ce4ba1"


class BuildError(RuntimeError):
    """Raised when compilation or native-output validation fails."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: Sequence[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        list(command),
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        details = "\n".join(
            part for part in (completed.stdout.strip(), completed.stderr.strip()) if part
        )
        raise BuildError(f"command failed ({completed.returncode}): {' '.join(command)}\n{details}")
    return completed


def _readelf(path: Path, *arguments: str) -> str:
    try:
        return _run(("readelf", *arguments, os.fspath(path))).stdout
    except (OSError, BuildError) as error:
        raise BuildError(f"cannot inspect ELF {path}: {error}") from error


def _ldd_metadata(path: Path) -> dict[str, str]:
    output = _run(("ldd", os.fspath(path))).stdout
    if "not found" in output:
        raise BuildError(f"unresolved dependency for {path}:\n{output.strip()}")
    dependencies: dict[str, str] = {}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "=>" in line:
            name, target = (part.strip() for part in line.split("=>", 1))
            dependencies[name] = target.split(" ", 1)[0]
        else:
            dependencies[line.split(" ", 1)[0]] = line
    return dependencies


def elf_metadata(path: Path) -> dict[str, object]:
    output = path.resolve(strict=True)
    header = _readelf(output, "-h")
    if "ELF Header:" not in header:
        raise BuildError(f"not an ELF shared object: {output}")
    notes = _readelf(output, "-n")
    build_id_match = re.search(r"Build ID:\s*([0-9a-fA-F]+)", notes)
    if build_id_match is None:
        raise BuildError(f"ELF has no Build ID: {output}")
    dynamic = _readelf(output, "-d")
    needed = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", dynamic)
    runpath_matches = re.findall(r"\((?:RUNPATH|RPATH)\).*?\[([^\]]*)\]", dynamic)
    runpath: list[str] = []
    for value in runpath_matches:
        runpath.extend(item for item in value.split(":") if item)
    return {
        "path": os.fspath(output),
        "sha256": sha256_file(output),
        "build_id": build_id_match.group(1).lower(),
        "needed": needed,
        "runpath": runpath,
        "ldd": _ldd_metadata(output),
    }


def make_build_manifest(
    *,
    source_commit: str,
    patch_sha256: str,
    compiler: str,
    python_executable: Path,
    commands: Sequence[Sequence[str]],
    libraries: Mapping[str, Path],
    include_dirs: Sequence[Path],
    runpaths: Sequence[Path],
    outputs: Mapping[str, Path],
    header_cuda_version: int,
    library_cuda_major: int,
    header_library_version_mismatch: bool,
) -> dict[str, object]:
    resolved_libraries = {
        name: os.fspath(path.resolve(strict=False)) for name, path in libraries.items()
    }
    library_hashes = {
        name: sha256_file(path.resolve(strict=True)) for name, path in libraries.items()
    }
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": source_commit,
        "patch_sha256": patch_sha256,
        "compiler": compiler,
        "python_executable": os.path.abspath(os.fspath(python_executable)),
        "commands": [list(command) for command in commands],
        "libraries": resolved_libraries,
        "library_sha256": library_hashes,
        "include_dirs": [os.fspath(path.resolve(strict=False)) for path in include_dirs],
        "runpaths": [os.fspath(path.resolve(strict=False)) for path in runpaths],
        "header_cuda_version": header_cuda_version,
        "library_cuda_major": library_cuda_major,
        "header_library_version_mismatch": header_library_version_mismatch,
        "outputs": {name: elf_metadata(path) for name, path in outputs.items()},
    }


def _compile_command(
    *,
    compiler: str,
    sources: Sequence[Path],
    output: Path,
    cuda: CudaLayout,
) -> list[str]:
    runpath = ":".join(os.fspath(path) for path in cuda.runpaths)
    return [
        compiler,
        "-O3",
        "-fPIC",
        "-shared",
        "-std=c++14",
        *(f"-I{path}" for path in cuda.include_dirs),
        *(os.fspath(path) for path in sources),
        "-Wl,--no-as-needed",
        os.fspath(cuda.cudart),
        os.fspath(cuda.cudnn),
        os.fspath(cuda.cublas),
        os.fspath(cuda.cublas_lt),
        "-Wl,--as-needed",
        "-ldl",
        "-pthread",
        f"-Wl,-rpath,{runpath}",
        "-Wl,--enable-new-dtags",
        "-Wl,--build-id=sha1",
        "-o",
        os.fspath(output),
    ]


def _validate_output(metadata: Mapping[str, object], cuda: CudaLayout) -> None:
    needed = set(metadata["needed"])
    expected = {path.name for path in cuda.libraries.values()}
    missing = sorted(expected - needed)
    if missing:
        raise BuildError(f"ELF omitted exact CUDA dependencies: {missing}")
    stale = sorted(
        name
        for name in needed
        if re.match(r"^lib(?:cudart|cublas|cublasLt)\.so\.11(?:\.|$)", name)
    )
    if stale:
        raise BuildError(f"ELF references CUDA 11 libraries: {stale}")
    resolved_dependencies = metadata["ldd"]
    for library in cuda.libraries.values():
        actual = resolved_dependencies.get(library.name)
        expected_path = os.fspath(library.resolve(strict=True))
        if actual != expected_path:
            raise BuildError(
                f"ELF dependency path mismatch for {library.name}: "
                f"expected={expected_path}, actual={actual}"
            )
    actual_runpath = metadata["runpath"]
    expected_runpath = [os.fspath(path) for path in cuda.runpaths]
    if actual_runpath != expected_runpath:
        raise BuildError(
            f"ELF RUNPATH mismatch: expected={expected_runpath}, actual={actual_runpath}"
        )


def _load_after_torch(outputs: Mapping[str, Path], cuda: CudaLayout) -> None:
    expected_libraries = [os.fspath(path.resolve(strict=True)) for path in cuda.libraries.values()]
    script = (
        "import ctypes, pathlib, torch\n"
        f"ctypes.CDLL({os.fspath(outputs['capture'])!r}, mode=ctypes.RTLD_GLOBAL)\n"
        f"ctypes.CDLL({os.fspath(outputs['scheduler'])!r}, mode=ctypes.RTLD_GLOBAL)\n"
        f"audit = ctypes.CDLL({os.fspath(outputs['context_audit'])!r}, mode=ctypes.RTLD_GLOBAL)\n"
        "assert audit.costm_context_checkpoint is not None\n"
        "mapped = pathlib.Path('/proc/self/maps').read_text()\n"
        f"expected = {expected_libraries!r}\n"
        "missing = [path for path in expected if path not in mapped]\n"
        "assert not missing, f'expected CUDA libraries are not mapped: {missing}'\n"
        "assert 'libcudart.so.11' not in mapped, 'CUDA 11 runtime is mapped'\n"
    )
    _run((os.path.abspath(sys.executable), "-c", script))


def _source_manifest_key(path: Path, *, staged_root: Path, costm_root: Path) -> str:
    resolved = path.resolve(strict=True)
    try:
        relative = resolved.relative_to(staged_root.resolve(strict=True))
        return os.fspath(Path("staged") / relative)
    except ValueError:
        try:
            relative = resolved.relative_to(costm_root.resolve(strict=True))
            return os.fspath(Path("costm") / relative)
        except ValueError as error:
            raise BuildError(f"native source is outside trusted roots: {resolved}") from error


def build_orion_runtime(
    costm_root: Path = COSTM_ROOT,
    *,
    clean: bool = False,
    compiler: str = "g++",
    purelib: Path | None = None,
    supplemental_include: Path | None = None,
) -> Path:
    layout = RuntimeLayout.from_costm_root(costm_root)
    if clean and layout.build_root.exists():
        shutil.rmtree(layout.build_root)
    layout.build_root.mkdir(parents=True, exist_ok=True)
    try:
        stage = stage_runtime(layout.vendor_root, layout.build_root, layout.patch_path)
        cuda = discover_cuda_layout(
            purelib or current_python_purelib(),
            supplemental_include=supplemental_include,
        )
    except (StageError, CudaLayoutError, OSError) as error:
        raise BuildError(str(error)) from error

    layout.library_root.mkdir(parents=True, exist_ok=True)
    capture_source = stage.staged_root / "src" / "cuda_capture"
    scheduler_source = stage.staged_root / "src" / "scheduler"
    outputs = {
        "capture": layout.library_root / "libinttemp.so",
        "scheduler": layout.library_root / "scheduler_eval.so",
        "context_audit": layout.library_root / "context_audit.so",
    }
    source_sets = {
        "capture": (
            capture_source / "utils_interc.cpp",
            capture_source / "intercept_cudnn.cpp",
            capture_source / "intercept_cublas.cpp",
            capture_source / "intercept_temp.cpp",
        ),
        "scheduler": (
            scheduler_source / "utils_sched.cpp",
            scheduler_source / "scheduler_eval.cpp",
        ),
        "context_audit": (
            layout.costm_root / "native" / "runtime" / "context_audit.cpp",
        ),
    }
    commands: list[list[str]] = []
    for name in ("capture", "scheduler", "context_audit"):
        command = _compile_command(
            compiler=compiler,
            sources=source_sets[name],
            output=outputs[name],
            cuda=cuda,
        )
        _run(command)
        commands.append(command)

    compiler_identity = _run((compiler, "--version")).stdout.splitlines()[0]
    document = make_build_manifest(
        source_commit=SOURCE_COMMIT,
        patch_sha256=stage.patch_sha256,
        compiler=compiler_identity,
        python_executable=Path(sys.executable),
        commands=commands,
        libraries=cuda.libraries,
        include_dirs=cuda.include_dirs,
        runpaths=cuda.runpaths,
        outputs=outputs,
        header_cuda_version=cuda.header_cuda_version,
        library_cuda_major=cuda.library_cuda_major,
        header_library_version_mismatch=cuda.header_library_version_mismatch,
    )
    for metadata in document["outputs"].values():
        _validate_output(metadata, cuda)
    _load_after_torch(outputs, cuda)
    document["validation"] = {
        "ldd_no_missing": True,
        "loaded_after_torch": True,
        "no_cuda_11_needed": True,
    }
    document["source_files"] = {
        _source_manifest_key(
            path, staged_root=stage.staged_root, costm_root=layout.costm_root
        ): sha256_file(path)
        for paths in source_sets.values()
        for path in paths
    }
    manifest = layout.build_root / "build_manifest.json"
    manifest.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--costm-root", type=Path, default=COSTM_ROOT)
    parser.add_argument("--purelib", type=Path)
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--supplemental-include", type=Path)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        manifest = build_orion_runtime(
            args.costm_root,
            clean=args.clean,
            compiler=args.compiler,
            purelib=args.purelib,
            supplemental_include=args.supplemental_include,
        )
    except BuildError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
