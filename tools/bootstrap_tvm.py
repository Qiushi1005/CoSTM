#!/usr/bin/env python3
"""Verify and unpack the pinned TVM source used by CoSTM native artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Callable, Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.native.toolchain import (
    ARCHIVE_MARKER,
    PINNED_PYTHON,
    PINNED_PYTHON_SOABI,
    PINNED_TREE_MANIFEST_SHA256,
    TREE_MANIFEST,
    ToolchainError,
    _isolated_python_environment,
    _python_identity,
    resolve_toolchain,
)
PINNED_ARCHIVE_SHA256 = (
    "12d43dd28ee2723dbbc4e5273e3e4871c6075165f8a9e54412e3df36eca4f313"
)
PINNED_CYTHON_VERSION = "3.2.4"
PINNED_CC = Path("/usr/bin/gcc")
PINNED_CC_VERSION = "11.4.0"
PINNED_CC_SHA256 = "821af3c74506283c179ca413bb33e6b528805a4dd8a5c09df125e5ad560a9e89"
PINNED_CXX = Path("/usr/bin/g++")
PINNED_CXX_VERSION = "11.4.0"
PINNED_CXX_SHA256 = "2360901d864cf10bfd6296e261cb2c14053552a80377761ab07146ec9ec9a2c0"
PINNED_AS = Path("/usr/bin/as")
PINNED_AS_VERSION = "GNU assembler (GNU Binutils for Ubuntu) 2.38"
PINNED_AS_SHA256 = "4e6b50c3faaa834150db32be778fd7d9440a4e1f5fa8beb8a72277b12159d689"
PINNED_LD = Path("/usr/bin/ld")
PINNED_LD_VERSION = "GNU ld (GNU Binutils for Ubuntu) 2.38"
PINNED_LD_SHA256 = "58937fc20c21e147883b4fdaa0fc7438a8e8f2bb886cfcaa4896100ca91139e7"
PINNED_BUILD_PATH = "/usr/bin"
PINNED_BUILD_IDENTITY = {
    "assembler": os.fspath(PINNED_AS),
    "assembler_sha256": PINNED_AS_SHA256,
    "assembler_version": PINNED_AS_VERSION,
    "build_path": PINNED_BUILD_PATH,
    "cc": os.fspath(PINNED_CC),
    "cc_sha256": PINNED_CC_SHA256,
    "cc_version": PINNED_CC_VERSION,
    "cython_version": PINNED_CYTHON_VERSION,
    "cxx": os.fspath(PINNED_CXX),
    "cxx_sha256": PINNED_CXX_SHA256,
    "cxx_version": PINNED_CXX_VERSION,
    "extension_suffix": f".{PINNED_PYTHON_SOABI}.so",
    "linker": os.fspath(PINNED_LD),
    "linker_sha256": PINNED_LD_SHA256,
    "linker_version": PINNED_LD_VERSION,
    "python": os.fspath(PINNED_PYTHON),
    "python_release": "3.10",
    "python_soabi": PINNED_PYTHON_SOABI,
}
# This digest is the trust anchor for the exact build identity above. ONNX model
# identity and the SM70 compilation target are intentionally enforced by later
# artifact-builder tasks, not by this Task 1 host-toolchain bootstrap.
DEFERRED_ARTIFACT_IDENTITY = frozenset({"onnx_model", "sm70_target"})
ARCHIVE_ROOT = "apache-tvm-src-v0.20.0"
_METADATA_FILES = frozenset({TREE_MANIFEST, ARCHIVE_MARKER})


class BootstrapError(RuntimeError):
    """The pinned source archive cannot be safely bootstrapped."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise BootstrapError(f"could not read TVM archive {path}: {error}") from error
    return digest.hexdigest()


def _member_path(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or not path.parts
        or path.parts[0] != ARCHIVE_ROOT
        or any(part in {"", ".."} for part in path.parts)
    ):
        raise BootstrapError(f"unsafe archive member path: {name!r}")
    return path


def _link_target(member_path: PurePosixPath, link_name: str) -> PurePosixPath:
    link = PurePosixPath(link_name)
    if link.is_absolute():
        raise BootstrapError(
            f"unsafe archive symlink target: {member_path} -> {link_name}"
        )
    parts: list[str] = []
    for part in (member_path.parent / link).parts:
        if part in {"", "."}:
            continue
        if part == "..":
            if not parts:
                raise BootstrapError(
                    f"unsafe archive symlink target: {member_path} -> {link_name}"
                )
            parts.pop()
            continue
        parts.append(part)
    target = PurePosixPath(*parts)
    if not target.parts or target.parts[0] != ARCHIVE_ROOT:
        raise BootstrapError(
            f"unsafe archive symlink target: {member_path} -> {link_name}"
        )
    return target


def _validated_members(archive: tarfile.TarFile) -> dict[PurePosixPath, tarfile.TarInfo]:
    members: dict[PurePosixPath, tarfile.TarInfo] = {}
    for member in archive.getmembers():
        path = _member_path(member.name)
        if path in members:
            raise BootstrapError(f"duplicate archive member: {member.name!r}")
        if not (member.isdir() or member.isfile() or member.issym()):
            raise BootstrapError(f"unsafe archive member type: {member.name!r}")
        if member.issym():
            _link_target(path, member.linkname)
        members[path] = member

    for path, member in members.items():
        if not member.issym():
            continue
        if _link_target(path, member.linkname) not in members:
            raise BootstrapError(
                f"unsafe unresolved archive symlink: {path} -> {member.linkname}"
            )
        final_path = _final_link_target(path, members)
        if members[final_path].isdir() and _is_descendant(path, final_path):
            raise BootstrapError(
                f"unsafe directory alias target is an ancestor: {path} -> {final_path}"
            )
    return members


def _final_link_target(
    path: PurePosixPath,
    members: dict[PurePosixPath, tarfile.TarInfo],
) -> PurePosixPath:
    visited: set[PurePosixPath] = set()
    current = path
    while members[current].issym():
        if current in visited:
            raise BootstrapError(f"unsafe archive symlink cycle at {current}")
        visited.add(current)
        current = _link_target(current, members[current].linkname)
        if current not in members:
            raise BootstrapError(f"unsafe unresolved archive symlink target: {current}")
    return current


def _is_descendant(path: PurePosixPath, ancestor: PurePosixPath) -> bool:
    try:
        relative = path.relative_to(ancestor)
    except ValueError:
        return False
    return bool(relative.parts)


def _materialize_aliases(
    members: dict[PurePosixPath, tarfile.TarInfo],
    temporary_root: Path,
) -> None:
    aliases = {path: member for path, member in members.items() if member.issym()}
    visiting: set[PurePosixPath] = set()
    complete: set[PurePosixPath] = set()

    def materialize(member_path: PurePosixPath) -> None:
        if member_path in complete:
            return
        if member_path in visiting:
            raise BootstrapError(f"unsafe directory alias dependency cycle at {member_path}")
        visiting.add(member_path)
        final_path = _final_link_target(member_path, members)
        final_member = members[final_path]
        if final_member.isdir():
            nested_aliases = sorted(
                path
                for path in aliases
                if path != member_path and _is_descendant(path, final_path)
            )
            for nested_path in nested_aliases:
                materialize(nested_path)

        source = temporary_root.joinpath(*final_path.parts)
        target = temporary_root.joinpath(*member_path.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            raise BootstrapError(f"unsafe archive alias collides with a path: {member_path}")
        if source.is_dir():
            shutil.copytree(source, target)
        elif source.is_file():
            shutil.copy2(source, target)
        else:
            raise BootstrapError(f"unsafe unresolved archive symlink target: {final_path}")
        visiting.remove(member_path)
        complete.add(member_path)

    for member_path in sorted(aliases):
        materialize(member_path)


def _extract_without_links(
    archive: tarfile.TarFile,
    members: dict[PurePosixPath, tarfile.TarInfo],
    temporary_root: Path,
) -> Path:
    # Preserve tar order: seeking backwards in a gzip stream for sorted members
    # turns a 30k-file source archive into an effectively quadratic extraction.
    for member_path, member in members.items():
        target = temporary_root.joinpath(*member_path.parts)
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
            target.chmod(member.mode & 0o777)
        elif member.isfile():
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise BootstrapError(f"could not read archive member: {member.name}")
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            target.chmod(member.mode & 0o777)

    _materialize_aliases(members, temporary_root)
    return temporary_root / ARCHIVE_ROOT


def _tree_entries(root: Path) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    try:
        for directory, directory_names, file_names in os.walk(root, followlinks=False):
            directory_names.sort()
            file_names.sort()
            directory_path = Path(directory)
            for name in directory_names:
                path = directory_path / name
                relative = path.relative_to(root).as_posix()
                if path.is_symlink():
                    raise BootstrapError(
                        f"extracted cache integrity failure: symlink present at {relative}"
                    )
                if not path.is_dir():
                    raise BootstrapError(
                        f"extracted cache integrity failure: invalid directory at {relative}"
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
                if len(Path(relative).parts) == 1 and name in _METADATA_FILES:
                    continue
                if path.is_symlink() or not path.is_file():
                    raise BootstrapError(
                        f"extracted cache integrity failure: invalid file at {relative}"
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
        raise BootstrapError(f"could not verify extracted cache integrity: {error}") from error
    return sorted(entries, key=lambda entry: str(entry["path"]))


def _tree_manifest(
    root: Path,
    archive_sha256: str,
    build_identity: Mapping[str, str],
) -> dict[str, object]:
    return {
        "archive_sha256": archive_sha256,
        "build_identity": dict(sorted(build_identity.items())),
        "entries": _tree_entries(root),
        "schema_version": 1,
    }


def _canonical_manifest(document: dict[str, object]) -> str:
    return json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n"


def _manifest_sha256(canonical_manifest: str) -> str:
    return hashlib.sha256(canonical_manifest.encode("utf-8")).hexdigest()


def _verify_extracted_cache(
    destination: Path,
    archive_sha256: str,
    build_identity: Mapping[str, str],
    trusted_manifest_sha256: str,
) -> None:
    manifest_path = destination / TREE_MANIFEST
    marker_path = destination / ARCHIVE_MARKER
    try:
        marker = marker_path.read_text(encoding="ascii").strip()
        manifest_text = manifest_path.read_text(encoding="utf-8")
        manifest = json.loads(manifest_text)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise BootstrapError(f"extracted cache integrity metadata is invalid: {error}") from error
    actual = _tree_manifest(destination, archive_sha256, build_identity)
    actual_canonical = _canonical_manifest(actual)
    if _manifest_sha256(actual_canonical) != trusted_manifest_sha256:
        raise BootstrapError(
            "extracted cache integrity: trusted manifest digest mismatch"
        )
    if (
        marker != archive_sha256
        or manifest != actual
        or manifest_text != actual_canonical
    ):
        raise BootstrapError("extracted cache integrity mismatch")


def _bootstrap_archive(
    archive_path: Path,
    destination: Path,
    expected_sha256: str,
    *,
    build_identity: Mapping[str, str],
    prepare_source: Callable[[Path], None],
    trusted_manifest_sha256: str,
) -> Path:
    """Hash-check and atomically expand an archive without creating symlinks."""

    archive_path = Path(archive_path)
    destination = Path(destination).resolve(strict=False)
    actual_sha256 = _sha256(archive_path)
    if actual_sha256 != expected_sha256:
        raise BootstrapError(
            f"TVM archive SHA-256 mismatch: expected {expected_sha256}, "
            f"found {actual_sha256}"
        )

    if destination.exists():
        if not destination.is_dir():
            raise BootstrapError(f"refusing to replace existing TVM source: {destination}")
        _verify_extracted_cache(
            destination,
            expected_sha256,
            build_identity,
            trusted_manifest_sha256,
        )
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix=".costm-tvm-", dir=destination.parent)
    )
    try:
        try:
            with tarfile.open(archive_path, "r:gz") as archive:
                members = _validated_members(archive)
                extracted_root = _extract_without_links(archive, members, temporary_root)
        except (OSError, tarfile.TarError) as error:
            raise BootstrapError(f"invalid TVM source archive: {error}") from error
        if not (extracted_root / "python/tvm").is_dir():
            raise BootstrapError("TVM source archive is missing python/tvm")
        prepare_source(extracted_root)
        (extracted_root / ARCHIVE_MARKER).write_text(
            f"{expected_sha256}\n", encoding="ascii"
        )
        manifest = _tree_manifest(extracted_root, expected_sha256, build_identity)
        canonical_manifest = _canonical_manifest(manifest)
        if _manifest_sha256(canonical_manifest) != trusted_manifest_sha256:
            raise BootstrapError("trusted manifest digest mismatch after build")
        (extracted_root / TREE_MANIFEST).write_text(
            canonical_manifest, encoding="utf-8"
        )
        os.replace(extracted_root, destination)
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)
    return destination


def _binding_build_identity(python: Path) -> dict[str, str]:
    executable, release, soabi = _python_identity(python)
    try:
        completed = subprocess.run(
            [
                os.fspath(executable),
                "-I",
                "-c",
                "import Cython; print(Cython.__version__)",
            ],
            check=False,
            capture_output=True,
            cwd="/",
            env=_isolated_python_environment(),
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise BootstrapError(f"could not query pinned Cython: {error}") from error
    cython_version = completed.stdout.strip()
    if completed.returncode != 0 or cython_version != PINNED_CYTHON_VERSION:
        detail = completed.stderr.strip() or cython_version or "not installed"
        raise BootstrapError(
            f"expected Cython {PINNED_CYTHON_VERSION}, found {detail}"
        )
    identity = {
        "assembler": os.fspath(PINNED_AS),
        "assembler_sha256": _validate_binutils(
            PINNED_AS, PINNED_AS_VERSION, PINNED_AS_SHA256
        ),
        "assembler_version": PINNED_AS_VERSION,
        "build_path": PINNED_BUILD_PATH,
        "cc": os.fspath(PINNED_CC),
        "cc_sha256": _validate_compiler(
            PINNED_CC, PINNED_CC_VERSION, PINNED_CC_SHA256
        ),
        "cc_version": PINNED_CC_VERSION,
        "cython_version": cython_version,
        "cxx": os.fspath(PINNED_CXX),
        "cxx_sha256": _validate_compiler(
            PINNED_CXX, PINNED_CXX_VERSION, PINNED_CXX_SHA256
        ),
        "cxx_version": PINNED_CXX_VERSION,
        "extension_suffix": f".{soabi}.so",
        "linker": os.fspath(PINNED_LD),
        "linker_sha256": _validate_binutils(
            PINNED_LD, PINNED_LD_VERSION, PINNED_LD_SHA256
        ),
        "linker_version": PINNED_LD_VERSION,
        "python": os.fspath(executable),
        "python_release": release,
        "python_soabi": soabi,
    }
    if identity != PINNED_BUILD_IDENTITY:
        raise BootstrapError(
            f"expected pinned binding build identity {PINNED_BUILD_IDENTITY}, "
            f"found {identity}"
        )
    return identity


def _validate_compiler(path: Path, expected_version: str, expected_sha256: str) -> str:
    if not path.is_file():
        raise BootstrapError(f"missing pinned compiler: {path}")
    try:
        completed = subprocess.run(
            [os.fspath(path), "-dumpfullversion", "-dumpversion"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise BootstrapError(f"could not query pinned compiler {path}: {error}") from error
    version = completed.stdout.strip()
    if completed.returncode != 0 or version != expected_version:
        detail = completed.stderr.strip() or version or "unknown"
        raise BootstrapError(
            f"expected compiler {path} version {expected_version}, found {detail}"
        )
    actual_sha256 = _sha256(path)
    if actual_sha256 != expected_sha256:
        raise BootstrapError(
            f"compiler {path} SHA-256 mismatch: expected {expected_sha256}, "
            f"found {actual_sha256}"
        )
    return actual_sha256


def _validate_binutils(path: Path, expected_banner: str, expected_sha256: str) -> str:
    if not path.is_file():
        raise BootstrapError(f"missing pinned build tool: {path}")
    try:
        completed = subprocess.run(
            [os.fspath(path), "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise BootstrapError(f"could not query pinned build tool {path}: {error}") from error
    banner = completed.stdout.splitlines()[0] if completed.stdout.splitlines() else ""
    if completed.returncode != 0 or banner != expected_banner:
        detail = completed.stderr.strip() or banner or "unknown"
        raise BootstrapError(
            f"expected build tool {path} version {expected_banner}, found {detail}"
        )
    actual_sha256 = _sha256(path)
    if actual_sha256 != expected_sha256:
        raise BootstrapError(
            f"build tool {path} SHA-256 mismatch: expected {expected_sha256}, "
            f"found {actual_sha256}"
        )
    return actual_sha256


def _build_python_bindings(
    source_root: Path,
    build_identity: Mapping[str, str],
) -> None:
    setup = source_root / "python/setup.py"
    if not setup.is_file():
        raise BootstrapError(f"TVM source archive is missing Python setup: {setup}")
    python = Path(build_identity["python"])
    prefix_map = f"-ffile-prefix-map={source_root}=/{ARCHIVE_ROOT}"
    fixed_flags = f"-O2 -fPIC {prefix_map}"
    environment = {
        "CC": build_identity["cc"],
        "CFLAGS": fixed_flags,
        "CXX": build_identity["cxx"],
        "CXXFLAGS": fixed_flags,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "LDSHARED": f"{build_identity['cxx']} -shared",
        "PATH": build_identity["build_path"],
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "SOURCE_DATE_EPOCH": "0",
        "TVM_FFI": "cython",
    }
    try:
        previous_umask = os.umask(0o022)
        try:
            completed = subprocess.run(
                [os.fspath(python), "setup.py", "build_ext", "--inplace", "--force"],
                cwd=source_root / "python",
                env=environment,
                check=False,
                capture_output=True,
                text=True,
                timeout=300,
            )
        finally:
            os.umask(previous_umask)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise BootstrapError(f"could not build TVM Python bindings: {error}") from error
    if completed.returncode != 0:
        detail = "\n".join((completed.stdout, completed.stderr)).strip()
        raise BootstrapError(
            f"TVM Python binding build failed with status {completed.returncode}: {detail}"
        )
    shutil.rmtree(source_root / "python/build", ignore_errors=True)
    extension = (
        source_root
        / "python/tvm/_ffi/_cy3"
        / f"core{build_identity['extension_suffix']}"
    )
    if not extension.is_file():
        raise BootstrapError(f"TVM Python binding build did not produce {extension}")
    for bytecode_directory in source_root.rglob("__pycache__"):
        if bytecode_directory.is_dir():
            shutil.rmtree(bytecode_directory)


def bootstrap_archive(
    archive_path: Path,
    destination: Path,
    expected_sha256: str = PINNED_ARCHIVE_SHA256,
    *,
    python: Path = PINNED_PYTHON,
) -> Path:
    """Bootstrap a hash-checked source tree with bindings for one exact Python ABI."""

    build_identity = _binding_build_identity(python)
    return _bootstrap_archive(
        archive_path,
        destination,
        expected_sha256,
        build_identity=build_identity,
        prepare_source=lambda source_root: _build_python_bindings(
            source_root, build_identity
        ),
        trusted_manifest_sha256=PINNED_TREE_MANIFEST_SHA256,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    cache_root = COSTM_ROOT / ".cache/costm_tvm"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=cache_root / "apache-tvm-src-v0.20.0.tar.gz",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=cache_root / "apache-tvm-src-v0.20.0",
    )
    parser.add_argument("--library-root", type=Path, default=cache_root / "build_local")
    parser.add_argument("--nvcc", type=Path, default=Path("/usr/bin/nvcc"))
    parser.add_argument("--python", type=Path, default=PINNED_PYTHON)
    parser.add_argument(
        "--print-env",
        action="store_true",
        help="print shell exports for the verified toolchain",
    )
    return parser.parse_args(argv)


def _export(name: str, value: str) -> None:
    print(f"export {name}={shlex.quote(value)}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        source_root = bootstrap_archive(
            args.archive, args.destination, python=args.python
        )
        toolchain = resolve_toolchain(
            source_root,
            args.library_root,
            args.nvcc,
            python=args.python,
        )
    except (BootstrapError, ToolchainError) as error:
        raise SystemExit(f"error: {error}") from error
    if args.print_env:
        environment = toolchain.environment(os.environ)
        _export("COSTM_TVM_SOURCE", os.fspath(toolchain.source_root))
        _export("COSTM_NVCC", os.fspath(toolchain.nvcc))
        _export("COSTM_PYTHON", os.fspath(toolchain.python))
        for name in (
            "PYTHONPATH",
            "TVM_LIBRARY_PATH",
            "LD_LIBRARY_PATH",
            "TVM_FFI",
            "PYTHONDONTWRITEBYTECODE",
        ):
            _export(name, environment[name])
    else:
        print(
            f"TVM {toolchain.tvm_version} / CUDA {toolchain.cuda_release} "
            f"toolchain ready at {toolchain.source_root}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
