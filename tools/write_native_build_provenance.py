#!/usr/bin/env python3
"""Write an atomic, fail-closed provenance sidecar for a native binary."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import tempfile
from typing import Sequence


SCHEMA_VERSION = 1
CONTEXT_ENGINE_DOMAIN = b"costm.native.context-engine.v1\0"
BENCHMARK_BUILD_TARGET = "costm_runtime"
FROZEN_REPLAY_BUILD_TARGET = "costm_frozen_replay"
NATIVE_CANARY_BUILD_TARGET = "costm_native_canary"
CANONICAL_CONTEXT_ENGINE_SOURCES = (
    "native/costm/native_executor.cpp",
    "native/costm/native_executor.h",
    "native/costm/context_pool.cpp",
    "native/costm/context_pool.h",
    "native/costm/vmm_arena.cpp",
    "native/costm/vmm_arena.h",
    "native/costm/memory_contract.cpp",
    "native/costm/memory_contract.h",
    "native/costm/cuda_status.cpp",
    "native/costm/cuda_status.h",
)
CANARY_CONTEXT_ENGINE_SOURCES = (
    "native/costm/vmm_arena.cpp",
    "native/costm/vmm_arena.h",
    "native/costm/cuda_status.cpp",
    "native/costm/cuda_status.h",
)
CANARY_COMPILED_SOURCES = (
    *CANARY_CONTEXT_ENGINE_SOURCES,
    "native/costm/native_canary_main.cpp",
)
_BUILD_TARGET_CONTRACTS = {
    BENCHMARK_BUILD_TARGET: (
        CANONICAL_CONTEXT_ENGINE_SOURCES,
        "native/costm/benchmark_main.cpp",
        "native/costm/frozen_replay_main.cpp",
    ),
    FROZEN_REPLAY_BUILD_TARGET: (
        CANONICAL_CONTEXT_ENGINE_SOURCES,
        "native/costm/frozen_replay_main.cpp",
        "native/costm/benchmark_main.cpp",
    ),
    NATIVE_CANARY_BUILD_TARGET: (
        CANARY_CONTEXT_ENGINE_SOURCES,
        "native/costm/native_canary_main.cpp",
        "native/costm/benchmark_main.cpp",
    ),
}
_EXACT_COMPILED_SOURCE_CONTRACTS = {
    NATIVE_CANARY_BUILD_TARGET: frozenset(CANARY_COMPILED_SOURCES),
}


class ProvenanceError(RuntimeError):
    """Raised when build provenance cannot be established exactly."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _logical_path(value: str) -> str:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or str(path) == ".":
        raise ProvenanceError(f"source path must be a logical relative path: {value!r}")
    return str(path)


def _source_records(
    source_root: Path, names: Sequence[str], *, preserve_order: bool = False
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    seen: set[str] = set()
    for value in names:
        logical = _logical_path(value)
        if logical in seen:
            raise ProvenanceError(f"duplicate source path: {logical}")
        seen.add(logical)
        physical = source_root / logical
        if not physical.is_file():
            raise ProvenanceError(f"source file does not exist: {physical}")
        records.append(
            {
                "path": logical,
                "sha256": _sha256(physical),
                "size_bytes": physical.stat().st_size,
            }
        )
    if not records:
        raise ProvenanceError("at least one compiled source is required")
    if preserve_order:
        return records
    return sorted(records, key=lambda item: str(item["path"]))


def _dependency_sources(source_root: Path, dependency_file: Path) -> tuple[str, ...]:
    if not dependency_file.is_file():
        raise ProvenanceError(f"compiler dependency file does not exist: {dependency_file}")
    content = dependency_file.read_text(encoding="utf-8").replace("\\\n", " ")
    root = source_root.resolve()
    logical_paths: set[str] = set()
    for rule in content.splitlines():
        if not rule.strip():
            continue
        _, separator, dependency_text = rule.partition(":")
        if not separator:
            raise ProvenanceError(f"invalid compiler dependency file: {dependency_file}")
        for value in shlex.split(dependency_text):
            physical = Path(value)
            if not physical.is_absolute():
                physical = Path.cwd() / physical
            try:
                relative = physical.resolve().relative_to(root)
            except ValueError as error:
                raise ProvenanceError(
                    f"compiler dependency is outside source root: {physical}"
                ) from error
            logical_paths.add(relative.as_posix())
    if not logical_paths:
        raise ProvenanceError(f"compiler dependency file is empty: {dependency_file}")
    return tuple(sorted(logical_paths))


def _context_engine_hash(records: Sequence[dict[str, object]]) -> str:
    digest = hashlib.sha256(CONTEXT_ENGINE_DOMAIN)
    for record in records:
        digest.update(str(record["path"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(str(record["sha256"])))
    return digest.hexdigest()


def _run_checked(argv: Sequence[str], description: str) -> str:
    completed = subprocess.run(argv, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise ProvenanceError(f"cannot read {description}: {detail}")
    return completed.stdout.strip()


def _compiler_record(compiler_argv: Sequence[str]) -> dict[str, str]:
    if not compiler_argv:
        raise ProvenanceError("exact compiler argv is required after --")
    executable = shutil.which(compiler_argv[0])
    if executable is None:
        raise ProvenanceError(f"compiler is not executable: {compiler_argv[0]}")
    compiler = Path(executable).resolve()
    version = _run_checked([os.fspath(compiler), "--version"], "compiler version")
    if not version:
        raise ProvenanceError("compiler version is empty")
    return {"path": os.fspath(compiler), "version": version}


def _git_record(repo_root: Path) -> dict[str, object]:
    commit = _run_checked(
        ["git", "-C", os.fspath(repo_root), "rev-parse", "HEAD"], "git commit"
    )
    if len(commit) != 40 or any(
        character not in "0123456789abcdef" for character in commit
    ):
        raise ProvenanceError(f"git returned an invalid commit: {commit!r}")
    status = _run_checked(
        ["git", "-C", os.fspath(repo_root), "status", "--porcelain=v1"],
        "git status",
    )
    if status:
        raise ProvenanceError("refusing to attest a dirty git worktree")
    return {"commit": commit, "dirty": False}


def build_provenance(
    *,
    binary: Path,
    source_root: Path,
    repo_root: Path,
    sources: Sequence[str],
    build_target: str,
    compiler_argv: Sequence[str],
    context_engine_sources: Sequence[str] | None = None,
    dependency_file: Path | None = None,
    published_binary: Path | None = None,
) -> dict[str, object]:
    if not binary.is_file():
        raise ProvenanceError(f"binary does not exist: {binary}")
    with binary.open("rb") as stream:
        if stream.read(4) != b"\x7fELF":
            raise ProvenanceError(f"binary is not ELF: {binary}")

    if dependency_file is not None:
        if sources:
            raise ProvenanceError("use either --dependency-file or --source, not both")
        sources = _dependency_sources(source_root, dependency_file)
    target_contract = (
        _BUILD_TARGET_CONTRACTS.get(build_target)
        if isinstance(build_target, str)
        else None
    )
    if target_contract is None:
        raise ProvenanceError(f"unsupported native build target: {build_target!r}")
    canonical_engine_sources, required_entrypoint, forbidden_entrypoint = target_contract
    if (
        context_engine_sources is not None
        and tuple(context_engine_sources) != canonical_engine_sources
    ):
        raise ProvenanceError(
            f"{build_target} context-engine sources must exactly match the canonical list"
        )

    compile_records = _source_records(source_root, sources)
    engine_records = _source_records(
        source_root, canonical_engine_sources, preserve_order=True
    )
    compile_paths = {str(record["path"]) for record in compile_records}
    exact_compile_paths = _EXACT_COMPILED_SOURCE_CONTRACTS.get(build_target)
    if exact_compile_paths is not None and compile_paths != exact_compile_paths:
        raise ProvenanceError(
            f"{build_target} compiled sources must exactly match its source contract"
        )
    if required_entrypoint not in compile_paths or forbidden_entrypoint in compile_paths:
        raise ProvenanceError(
            f"compiled sources do not identify the {build_target} entrypoint exactly"
        )
    missing = sorted(
        str(record["path"])
        for record in engine_records
        if record["path"] not in compile_paths
    )
    if missing:
        raise ProvenanceError(
            "context-engine sources are absent from compiled sources: " + ", ".join(missing)
        )

    recorded_binary = (published_binary or binary).expanduser().resolve(strict=False)
    return {
        "schema_version": SCHEMA_VERSION,
        "build_target": build_target,
        "binary": {
            "path": os.fspath(recorded_binary),
            "sha256": _sha256(binary),
            "size_bytes": binary.stat().st_size,
        },
        "compiler": _compiler_record(compiler_argv),
        "compiler_argv": list(compiler_argv),
        "git": _git_record(repo_root),
        "compiled_sources": compile_records,
        "context_engine_sources": engine_records,
        "context_engine_contract_sha256": _context_engine_hash(engine_records),
    }


def write_atomic(path: Path, payload: dict[str, object], *, force: bool = False) -> None:
    path.parent.mkdir(parents=False, exist_ok=True)
    if path.exists() and not force:
        raise ProvenanceError(f"refusing to overwrite provenance: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if force:
            os.replace(temporary, path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError as error:
                raise ProvenanceError(f"refusing to overwrite provenance: {path}") from error
    finally:
        temporary.unlink(missing_ok=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument(
        "--build-target", required=True, choices=tuple(_BUILD_TARGET_CONTRACTS)
    )
    parser.add_argument("--dependency-file", type=Path)
    parser.add_argument(
        "--published-binary",
        type=Path,
        help="final binary path to attest while hashing a private staged ELF",
    )
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--context-engine-source", action="append", default=[])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("compiler_argv", nargs=argparse.REMAINDER)
    parsed = parser.parse_args(argv)
    if parsed.compiler_argv[:1] == ["--"]:
        parsed.compiler_argv = parsed.compiler_argv[1:]
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        payload = build_provenance(
            binary=args.binary,
            source_root=args.source_root,
            repo_root=args.repo_root,
            sources=args.source,
            compiler_argv=args.compiler_argv,
            build_target=args.build_target,
            context_engine_sources=(args.context_engine_source or None),
            dependency_file=args.dependency_file,
            published_binary=args.published_binary,
        )
        write_atomic(args.output, payload, force=args.force)
    except (OSError, ProvenanceError) as error:
        print(f"build provenance error: {error}", file=os.sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
