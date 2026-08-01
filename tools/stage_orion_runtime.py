#!/usr/bin/env python3
"""Validate, copy, and patch the fixed Orion snapshot for a CoSTM build."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from typing import Any


EXPECTED_COMMIT = "20f9469764fb96d94ce23a8e70615196e9ce4ba1"
MANIFEST_NAME = "UPSTREAM.json"


class StageError(RuntimeError):
    """Raised when source verification or exact patch application fails."""


@dataclass(frozen=True)
class StageResult:
    staged_root: Path
    manifest_path: Path
    source_digest: str
    staged_digest_before: str
    staged_digest_after: str
    patch_sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_id(path: Path) -> str:
    content = path.read_bytes()
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content).hexdigest()


def _regular_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for current_root, directories, names in os.walk(root, followlinks=False):
        current = Path(current_root)
        for directory in directories:
            candidate = current / directory
            if candidate.is_symlink():
                raise StageError(f"source contains directory symlink: {candidate}")
        for name in names:
            candidate = current / name
            if candidate.is_symlink() or not candidate.is_file():
                raise StageError(f"source path is not a regular file: {candidate}")
            files.append(candidate)
    return sorted(files, key=lambda item: item.relative_to(root).as_posix())


def tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in _regular_files(root):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        mode = stat.S_IMODE(path.stat().st_mode)
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(mode.to_bytes(4, "big"))
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _load_manifest(vendor_root: Path) -> dict[str, Any]:
    manifest_path = vendor_root / MANIFEST_NAME
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StageError(f"invalid Orion source manifest: {error}") from error
    if not isinstance(document, dict) or document.get("commit") != EXPECTED_COMMIT:
        raise StageError("Orion source manifest does not identify the fixed commit")
    records = document.get("files")
    if not isinstance(records, list) or not records:
        raise StageError("Orion source manifest has no files")
    return document


def verify_vendor(vendor_root: Path) -> dict[str, Any]:
    vendor_root = vendor_root.resolve(strict=True)
    document = _load_manifest(vendor_root)
    records = document["files"]
    expected_paths = {MANIFEST_NAME}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise StageError("Orion source manifest contains an invalid file record")
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise StageError(f"unsafe Orion source path: {relative}")
        expected_paths.add(relative.as_posix())
        source = vendor_root / relative
        if source.is_symlink() or not source.is_file():
            raise StageError(f"missing or non-regular Orion source file: {relative}")
        if source.stat().st_size != record.get("size"):
            raise StageError(f"Orion source size mismatch: {relative}")
        if sha256_file(source) != record.get("sha256"):
            raise StageError(f"Orion source SHA-256 mismatch: {relative}")
        if git_blob_id(source) != record.get("blob"):
            raise StageError(f"Orion source Git blob mismatch: {relative}")

    actual_paths = {
        path.relative_to(vendor_root).as_posix() for path in _regular_files(vendor_root)
    }
    unexpected = sorted(actual_paths - expected_paths)
    missing = sorted(expected_paths - actual_paths)
    if unexpected or missing:
        raise StageError(
            f"Orion source file set mismatch: unexpected={unexpected}, missing={missing}"
        )
    return document


def _copy_manifest_files(
    vendor_root: Path, target_root: Path, document: dict[str, Any]
) -> None:
    for record in document["files"]:
        relative = Path(record["path"])
        source = vendor_root / relative
        target = target_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        target.chmod(0o755 if record.get("mode") == "100755" else 0o644)
    shutil.copyfile(vendor_root / MANIFEST_NAME, target_root / MANIFEST_NAME)


def _apply_patch(staged_root: Path, patch_path: Path) -> None:
    if not patch_path.is_file():
        raise StageError(f"runtime patch is missing: {patch_path}")
    completed = subprocess.run(
        [
            "patch",
            "--batch",
            "--forward",
            "--fuzz=0",
            "-p1",
            "-i",
            os.fspath(patch_path.resolve()),
        ],
        cwd=staged_root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        detail = "\n".join(
            item for item in (completed.stdout.strip(), completed.stderr.strip()) if item
        )
        raise StageError(f"runtime patch did not apply exactly: {detail}")


def stage_runtime(
    vendor_root: Path, build_root: Path, patch_path: Path
) -> StageResult:
    vendor_root = vendor_root.resolve(strict=True)
    build_root = build_root.resolve(strict=False)
    patch_path = patch_path.resolve(strict=False)
    document = verify_vendor(vendor_root)
    source_digest = tree_digest(vendor_root)
    patch_sha256 = sha256_file(patch_path) if patch_path.is_file() else ""
    build_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".staged-", dir=build_root))
    staged_root = build_root / "staged"
    try:
        _copy_manifest_files(vendor_root, temporary, document)
        staged_digest_before = tree_digest(temporary)
        _apply_patch(temporary, patch_path)
        staged_digest_after = tree_digest(temporary)
        if staged_root.exists():
            if staged_root.is_symlink() or not staged_root.is_dir():
                raise StageError(f"unsafe existing staged root: {staged_root}")
            shutil.rmtree(staged_root)
        temporary.replace(staged_root)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

    verify_vendor(vendor_root)
    if tree_digest(vendor_root) != source_digest:
        raise StageError("vendor tree changed during staging")
    manifest_path = build_root / "stage_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_commit": EXPECTED_COMMIT,
                "source_digest": source_digest,
                "patch_path": os.fspath(patch_path),
                "patch_sha256": patch_sha256,
                "staged_digest_before": staged_digest_before,
                "staged_digest_after": staged_digest_after,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return StageResult(
        staged_root=staged_root,
        manifest_path=manifest_path,
        source_digest=source_digest,
        staged_digest_before=staged_digest_before,
        staged_digest_after=staged_digest_after,
        patch_sha256=patch_sha256,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--vendor-root", type=Path, default=root / "third_party" / "orion")
    parser.add_argument("--build-root", type=Path, default=root / "build" / "orion_runtime")
    parser.add_argument("--patch", type=Path, default=root / "patches" / "orion-v100-runtime.patch")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = stage_runtime(args.vendor_root, args.build_root, args.patch)
    except StageError as error:
        print(f"ERROR: {error}")
        return 1
    print(result.manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
