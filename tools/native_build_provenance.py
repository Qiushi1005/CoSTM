#!/usr/bin/env python3
"""Validate a CoSTM native-build provenance sidecar from first principles."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from typing import Mapping, Sequence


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


class NativeBuildProvenanceError(RuntimeError):
    """The native binary provenance is absent, stale, or internally inconsistent."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise NativeBuildProvenanceError(f"cannot hash provenance input {path}: {error}") from error
    return digest.hexdigest()


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _sha(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise NativeBuildProvenanceError(f"{label} is not a lowercase SHA-256")
    return value


def _resolve_file(value: object, *, base: Path, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise NativeBuildProvenanceError(f"{label} must be a non-empty path")
    selected = Path(value).expanduser()
    if not selected.is_absolute():
        selected = base / selected
    try:
        selected = selected.resolve(strict=True)
    except OSError as error:
        raise NativeBuildProvenanceError(f"missing {label}: {selected}") from error
    if not selected.is_file():
        raise NativeBuildProvenanceError(f"{label} is not a file: {selected}")
    return selected


def _logical_path(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise NativeBuildProvenanceError(f"{label}.path must be non-empty")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) == ".":
        raise NativeBuildProvenanceError(f"{label}.path is not logical: {value!r}")
    return str(path)


def _source_records(
    raw: object,
    *,
    source_root: Path,
    label: str,
    expected_paths: Sequence[str] | None = None,
) -> tuple[tuple[str, str, int], ...]:
    if not isinstance(raw, list) or not raw:
        raise NativeBuildProvenanceError(f"{label} must be a non-empty list")
    records: list[tuple[str, str, int]] = []
    for index, row in enumerate(raw):
        item = f"{label}[{index}]"
        if not isinstance(row, Mapping) or set(row) != {"path", "sha256", "size_bytes"}:
            raise NativeBuildProvenanceError(f"{item} has invalid fields")
        logical = _logical_path(row.get("path"), item)
        digest = _sha(row.get("sha256"), f"{item}.sha256")
        size = row.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise NativeBuildProvenanceError(f"{item}.size_bytes is invalid")
        records.append((logical, digest, size))
    paths = tuple(record[0] for record in records)
    if len(set(paths)) != len(paths):
        raise NativeBuildProvenanceError(f"{label} must contain unique paths")
    if expected_paths is None:
        if records != sorted(records):
            raise NativeBuildProvenanceError(f"{label} must be sorted with unique paths")
    elif paths != tuple(expected_paths):
        raise NativeBuildProvenanceError(
            f"{label} must exactly match the canonical path list and order"
        )
    for index, (logical, digest, size) in enumerate(records):
        physical = (source_root / logical).resolve(strict=False)
        try:
            physical.relative_to(source_root)
        except ValueError as error:
            raise NativeBuildProvenanceError(f"{label}[{index}] escapes source_root") from error
        if not physical.is_file():
            raise NativeBuildProvenanceError(f"missing compiled source: {physical}")
        if physical.stat().st_size != size or _sha256(physical) != digest:
            raise NativeBuildProvenanceError(f"compiled source changed: {physical}")
    return tuple(records)


def _context_engine_hash(records: Sequence[tuple[str, str, int]]) -> str:
    digest = hashlib.sha256(CONTEXT_ENGINE_DOMAIN)
    for logical, source_sha, _ in records:
        digest.update(logical.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(source_sha))
    return digest.hexdigest()


def _run(argv: Sequence[str], label: str) -> str:
    try:
        completed = subprocess.run(argv, check=False, capture_output=True, text=True)
    except OSError as error:
        raise NativeBuildProvenanceError(f"cannot read {label}: {error}") from error
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise NativeBuildProvenanceError(f"cannot read {label}: {detail}")
    return completed.stdout.strip()


def _current_git_state(repo_root: Path) -> tuple[str, bool]:
    commit = _run(
        ("git", "-C", os.fspath(repo_root), "rev-parse", "HEAD"), "current git commit"
    )
    status = _run(
        ("git", "-C", os.fspath(repo_root), "status", "--porcelain=v1"),
        "current git status",
    )
    return commit, bool(status)


def validate_native_build_provenance(
    reference: object,
    *,
    base: Path,
    binary: Path,
    source_root: Path,
    repo_root: Path,
) -> dict[str, object]:
    """Return a compact evidence binding after independently revalidating a sidecar."""

    if not isinstance(reference, Mapping) or set(reference) != {"path", "sha256"}:
        raise NativeBuildProvenanceError(
            "native_build_provenance must contain exactly path and sha256"
        )
    sidecar = _resolve_file(
        reference.get("path"), base=base, label="native build provenance"
    )
    sidecar_sha = _sha(reference.get("sha256"), "native_build_provenance.sha256")
    try:
        sidecar_bytes = sidecar.read_bytes()
    except OSError as error:
        raise NativeBuildProvenanceError(
            f"cannot read native build provenance {sidecar}: {error}"
        ) from error
    if _sha256_bytes(sidecar_bytes) != sidecar_sha:
        raise NativeBuildProvenanceError("native build provenance sidecar changed")
    try:
        document = json.loads(sidecar_bytes.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise NativeBuildProvenanceError(f"invalid native build provenance: {error}") from error
    expected_fields = {
        "schema_version",
        "build_target",
        "binary",
        "compiler",
        "compiler_argv",
        "git",
        "compiled_sources",
        "context_engine_sources",
        "context_engine_contract_sha256",
    }
    if not isinstance(document, Mapping) or set(document) != expected_fields:
        raise NativeBuildProvenanceError("native build provenance has invalid fields")
    if document.get("schema_version") != SCHEMA_VERSION:
        raise NativeBuildProvenanceError("native build provenance must use schema_version=1")
    build_target = document.get("build_target")
    target_contract = (
        _BUILD_TARGET_CONTRACTS.get(build_target)
        if isinstance(build_target, str)
        else None
    )
    if target_contract is None:
        raise NativeBuildProvenanceError("native build provenance build_target is invalid")
    canonical_engine_sources, required_entrypoint, forbidden_entrypoint = target_contract

    selected_binary = binary.expanduser().resolve(strict=True)
    binary_row = document.get("binary")
    if not isinstance(binary_row, Mapping) or set(binary_row) != {
        "path",
        "sha256",
        "size_bytes",
    }:
        raise NativeBuildProvenanceError("native build provenance binary has invalid fields")
    recorded_binary = _resolve_file(
        binary_row.get("path"), base=sidecar.parent, label="provenance binary"
    )
    binary_sha = _sha(binary_row.get("sha256"), "provenance binary.sha256")
    binary_size = binary_row.get("size_bytes")
    if (
        recorded_binary != selected_binary
        or isinstance(binary_size, bool)
        or not isinstance(binary_size, int)
        or binary_size <= 0
        or selected_binary.stat().st_size != binary_size
        or _sha256(selected_binary) != binary_sha
    ):
        raise NativeBuildProvenanceError("native binary differs from its provenance")

    source_root = source_root.expanduser().resolve(strict=True)
    repo_root = repo_root.expanduser().resolve(strict=True)
    compiled = _source_records(
        document.get("compiled_sources"),
        source_root=source_root,
        label="compiled_sources",
    )
    context = _source_records(
        document.get("context_engine_sources"),
        source_root=source_root,
        label="context_engine_sources",
        expected_paths=canonical_engine_sources,
    )
    compiled_by_path = {record[0]: record for record in compiled}
    exact_compile_paths = _EXACT_COMPILED_SOURCE_CONTRACTS.get(build_target)
    if exact_compile_paths is not None and set(compiled_by_path) != exact_compile_paths:
        raise NativeBuildProvenanceError(
            f"{build_target} compiled sources differ from its exact source contract"
        )
    if required_entrypoint not in compiled_by_path or forbidden_entrypoint in compiled_by_path:
        raise NativeBuildProvenanceError(
            f"compiled_sources do not identify the {build_target} entrypoint exactly"
        )
    if any(compiled_by_path.get(record[0]) != record for record in context):
        raise NativeBuildProvenanceError(
            "context_engine_sources are not an exact subset of compiled_sources"
        )
    engine_sha = _sha(
        document.get("context_engine_contract_sha256"),
        "context_engine_contract_sha256",
    )
    if _context_engine_hash(context) != engine_sha:
        raise NativeBuildProvenanceError("context engine contract hash is inconsistent")

    git_row = document.get("git")
    if not isinstance(git_row, Mapping) or set(git_row) != {"commit", "dirty"}:
        raise NativeBuildProvenanceError("native build provenance git has invalid fields")
    recorded_commit = git_row.get("commit")
    if (
        not isinstance(recorded_commit, str)
        or len(recorded_commit) != 40
        or any(character not in "0123456789abcdef" for character in recorded_commit)
    ):
        raise NativeBuildProvenanceError("native build provenance git commit is invalid")
    if git_row.get("dirty") is not False:
        raise NativeBuildProvenanceError("native binary was built from a dirty worktree")
    current_commit, current_dirty = _current_git_state(repo_root)
    if current_dirty:
        raise NativeBuildProvenanceError("current worktree is dirty")
    if current_commit != recorded_commit:
        raise NativeBuildProvenanceError("native binary was built from a different git commit")

    compiler = document.get("compiler")
    if not isinstance(compiler, Mapping) or set(compiler) != {"path", "version"}:
        raise NativeBuildProvenanceError("native build provenance compiler has invalid fields")
    compiler_path = _resolve_file(
        compiler.get("path"), base=sidecar.parent, label="provenance compiler"
    )
    if not compiler_path.is_absolute() or not os.access(compiler_path, os.X_OK):
        raise NativeBuildProvenanceError("provenance compiler is not executable")
    version = compiler.get("version")
    if not isinstance(version, str) or not version or _run(
        (os.fspath(compiler_path), "--version"), "current compiler version"
    ) != version:
        raise NativeBuildProvenanceError("compiler version differs from provenance")
    argv = document.get("compiler_argv")
    if (
        not isinstance(argv, list)
        or len(argv) < 4
        or any(not isinstance(value, str) or not value for value in argv)
        or argv.count("-o") != 1
        or argv.index("-o") == len(argv) - 1
    ):
        raise NativeBuildProvenanceError("compiler_argv is incomplete")
    resolved_compiler = shutil.which(argv[0])
    if resolved_compiler is None or Path(resolved_compiler).resolve() != compiler_path:
        raise NativeBuildProvenanceError("compiler_argv executable differs from compiler record")
    argv_sources = {
        Path(value).expanduser().resolve(strict=False)
        for value in argv
        if value.endswith((".cc", ".cpp", ".cxx", ".c"))
    }
    compiled_translation_units = {
        (source_root / logical).resolve()
        for logical, _, _ in compiled
        if logical.endswith((".cc", ".cpp", ".cxx", ".c"))
    }
    if not compiled_translation_units or not compiled_translation_units.issubset(argv_sources):
        raise NativeBuildProvenanceError("compiler_argv omits a compiled translation unit")

    return {
        "schema_version": SCHEMA_VERSION,
        "path": os.fspath(sidecar),
        "sha256": sidecar_sha,
        "binary_sha256": binary_sha,
        "binary_size_bytes": binary_size,
        "git_commit": recorded_commit,
        "context_engine_contract_sha256": engine_sha,
    }
