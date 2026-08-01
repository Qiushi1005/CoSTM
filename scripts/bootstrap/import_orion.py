#!/usr/bin/env python3
"""Import a curated Orion snapshot directly from a fixed Git commit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any


UPSTREAM_REPOSITORY = "user-provided-upstream-source"
UPSTREAM_COMMIT = "20f9469764fb96d94ce23a8e70615196e9ce4ba1"
SELECTED_FILES = (
    "ARCHITECTURE.md",
    "DEBUGGING.md",
    "INSTALL.md",
    "LICENSE",
    "PROFILE.md",
    "README.md",
    "benchmarking/config.json",
    "benchmarking/launch_jobs.py",
    "benchmarking/multi_client_example.json",
    "compile.sh",
    "orion_architecture.png",
    "setup.py",
)
SELECTED_TREES = (
    "benchmarking/benchmark_suite",
    "benchmarking/model_kernels/v100",
    "profiling",
    "src",
)
EXCLUSIONS = (
    ".git/",
    ".gitignore",
    "artifact_evaluation/",
    "benchmarking/model_kernels/h100/",
    "h100_results/",
    "my_config.conf",
    "related/",
    "setup/",
    "**/.cache/**",
    "**/__pycache__/**",
    "*.bad*",
    "*.o",
    "*.pyc",
    "*.so",
)
GENERATED_MANIFEST = "UPSTREAM.json"
COMPILED_SUFFIXES = (".o", ".so", ".pyc")
CACHE_COMPONENTS = frozenset({".cache", "__pycache__"})


class SnapshotError(RuntimeError):
    pass


def run_git(source_repo: Path, *arguments: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", os.fspath(source_repo), *arguments],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise SnapshotError(f"git {' '.join(arguments)} failed: {detail}")
    return result.stdout


def verify_commit(source_repo: Path) -> None:
    resolved = run_git(
        source_repo, "rev-parse", "--verify", f"{UPSTREAM_COMMIT}^{{commit}}"
    ).decode("ascii").strip()
    if resolved != UPSTREAM_COMMIT:
        raise SnapshotError(
            f"fixed commit resolved to {resolved}, expected {UPSTREAM_COMMIT}"
        )


def is_selected(path: str) -> bool:
    if path in SELECTED_FILES:
        return True
    return any(path.startswith(f"{tree}/") for tree in SELECTED_TREES)


def is_excluded(path: str) -> bool:
    pure_path = PurePosixPath(path)
    if any(component in CACHE_COMPONENTS for component in pure_path.parts):
        return True
    if pure_path.name in {".gitignore", "my_config.conf"}:
        return True
    if any(path.startswith(prefix) for prefix in (
        "artifact_evaluation/",
        "benchmarking/model_kernels/h100/",
        "h100_results/",
        "related/",
        "setup/",
    )):
        return True
    lowered_name = pure_path.name.lower()
    return lowered_name.endswith(COMPILED_SUFFIXES) or ".bad" in lowered_name


def parse_tree(source_repo: Path) -> list[dict[str, str]]:
    raw_tree = run_git(
        source_repo,
        "ls-tree",
        "-r",
        "-z",
        "--full-tree",
        UPSTREAM_COMMIT,
    )
    selected: list[dict[str, str]] = []
    for record in raw_tree.split(b"\0"):
        if not record:
            continue
        metadata, encoded_path = record.split(b"\t", 1)
        mode, object_type, blob = metadata.decode("ascii").split()
        path = encoded_path.decode("utf-8")
        if not is_selected(path) or is_excluded(path):
            continue
        if object_type != "blob" or mode not in {"100644", "100755"}:
            raise SnapshotError(
                f"unsupported selected Git object {path}: {mode} {object_type}"
            )
        selected.append({"path": path, "mode": mode, "blob": blob})

    selected.sort(key=lambda item: item["path"])
    selected_paths = {item["path"] for item in selected}
    missing_files = sorted(set(SELECTED_FILES) - selected_paths)
    missing_trees = sorted(
        tree
        for tree in SELECTED_TREES
        if not any(path.startswith(f"{tree}/") for path in selected_paths)
    )
    if missing_files or missing_trees:
        raise SnapshotError(
            "fixed commit is missing selections: "
            f"files={missing_files}, trees={missing_trees}"
        )
    if not selected:
        raise SnapshotError("fixed commit produced an empty selection")
    return selected


def git_blob_id(content: bytes) -> str:
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content).hexdigest()


def load_objects(
    source_repo: Path, tree_entries: list[dict[str, str]]
) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    for tree_entry in tree_entries:
        path = tree_entry["path"]
        content = run_git(source_repo, "show", f"{UPSTREAM_COMMIT}:{path}")
        computed_blob = git_blob_id(content)
        if computed_blob != tree_entry["blob"]:
            raise SnapshotError(
                f"Git object mismatch for {path}: {computed_blob} != {tree_entry['blob']}"
            )
        objects.append(
            {
                "path": path,
                "mode": tree_entry["mode"],
                "blob": tree_entry["blob"],
                "size": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
                "content": content,
            }
        )
    return objects


def manifest_payload(objects: list[dict[str, Any]], generated_at: str) -> dict[str, Any]:
    files = [
        {
            "blob": item["blob"],
            "mode": item["mode"],
            "path": item["path"],
            "sha256": item["sha256"],
            "size": item["size"],
        }
        for item in objects
    ]
    return {
        "commit": UPSTREAM_COMMIT,
        "exclusions": list(EXCLUSIONS),
        "files": files,
        "generated_at": generated_at,
        "import_method": "git ls-tree and git show from the fixed commit",
        "repository": UPSTREAM_REPOSITORY,
        "selections": {
            "files": list(SELECTED_FILES),
            "trees": list(SELECTED_TREES),
        },
    }


def validate_relative_path(path: str) -> PurePosixPath:
    pure_path = PurePosixPath(path)
    if pure_path.is_absolute() or not pure_path.parts or ".." in pure_path.parts:
        raise SnapshotError(f"unsafe target-relative path: {path}")
    return pure_path


def ensure_safe_target_root(target_root: Path) -> None:
    current = Path(target_root.anchor)
    for component in target_root.parts[1:]:
        current = current / component
        if not os.path.lexists(current):
            break
        if current.is_symlink():
            raise SnapshotError(f"target path contains a symlink: {current}")
    if os.path.lexists(target_root):
        if not target_root.is_dir():
            raise SnapshotError(f"target root is not a real directory: {target_root}")
        for current_root, directories, files in os.walk(target_root, followlinks=False):
            current = Path(current_root)
            for name in directories:
                candidate = current / name
                if candidate.is_symlink():
                    raise SnapshotError(
                        f"target contains a directory symlink: {candidate}"
                    )
            for name in files:
                candidate = current / name
                if candidate.is_symlink():
                    raise SnapshotError(f"target contains a file symlink: {candidate}")


def expected_mode(git_mode: str) -> int:
    return 0o755 if git_mode == "100755" else 0o644


def validate_existing_files(target_root: Path, objects: list[dict[str, Any]]) -> None:
    expected_paths = {item["path"] for item in objects}
    expected_paths.add(GENERATED_MANIFEST)
    if target_root.exists():
        for candidate in target_root.rglob("*"):
            if not candidate.is_file():
                continue
            relative = candidate.relative_to(target_root).as_posix()
            if relative not in expected_paths:
                raise SnapshotError(f"unexpected file in target snapshot: {relative}")

    for item in objects:
        relative = validate_relative_path(item["path"])
        destination = target_root.joinpath(*relative.parts)
        if not os.path.lexists(destination):
            continue
        if destination.is_symlink() or not destination.is_file():
            raise SnapshotError(f"target path is not a regular file: {destination}")
        if destination.read_bytes() != item["content"]:
            raise SnapshotError(f"refusing to overwrite conflicting file: {destination}")
        actual_mode = stat.S_IMODE(destination.stat().st_mode)
        if actual_mode != expected_mode(item["mode"]):
            raise SnapshotError(
                f"mode conflict for {destination}: {oct(actual_mode)} != "
                f"{oct(expected_mode(item['mode']))}"
            )


def load_existing_manifest(
    manifest_path: Path, objects: list[dict[str, Any]]
) -> dict[str, Any] | None:
    if not os.path.lexists(manifest_path):
        return None
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise SnapshotError(f"manifest path is not a regular file: {manifest_path}")
    try:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SnapshotError(f"cannot read existing manifest: {error}") from error
    generated_at = existing.get("generated_at") if isinstance(existing, dict) else None
    if not isinstance(generated_at, str) or not generated_at:
        raise SnapshotError("existing manifest has no valid generated_at")
    expected = manifest_payload(objects, generated_at)
    if existing != expected:
        raise SnapshotError("refusing to overwrite conflicting UPSTREAM.json")
    return existing


def ensure_safe_parent(target_root: Path, destination: Path) -> None:
    relative_parent = destination.parent.relative_to(target_root)
    current = target_root
    for component in relative_parent.parts:
        current = current / component
        if os.path.lexists(current):
            if current.is_symlink() or not current.is_dir():
                raise SnapshotError(f"unsafe parent directory: {current}")
        else:
            current.mkdir()


def create_exclusive_file(destination: Path, content: bytes, mode: int) -> bool:
    try:
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    except FileExistsError:
        if destination.is_symlink() or not destination.is_file():
            raise SnapshotError(f"target path changed during import: {destination}")
        if destination.read_bytes() != content:
            raise SnapshotError(f"target file changed during import: {destination}")
        return False
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(destination, mode)
    except BaseException:
        try:
            destination.unlink()
        except OSError:
            pass
        raise
    return True


def import_snapshot(source_repo: Path, target_root: Path) -> tuple[int, int, bool]:
    verify_commit(source_repo)
    tree_entries = parse_tree(source_repo)
    objects = load_objects(source_repo, tree_entries)

    ensure_safe_target_root(target_root)
    validate_existing_files(target_root, objects)
    manifest_path = target_root / GENERATED_MANIFEST
    existing_manifest = load_existing_manifest(manifest_path, objects)

    target_root.mkdir(parents=True, exist_ok=True)
    created = 0
    unchanged = 0
    for item in objects:
        relative = validate_relative_path(item["path"])
        destination = target_root.joinpath(*relative.parts)
        ensure_safe_parent(target_root, destination)
        if create_exclusive_file(
            destination, item["content"], expected_mode(item["mode"])
        ):
            created += 1
        else:
            unchanged += 1

    manifest_created = False
    if existing_manifest is None:
        generated_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        manifest = manifest_payload(objects, generated_at)
        encoded_manifest = (
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        if create_exclusive_file(manifest_path, encoded_manifest, 0o644):
            manifest_created = True
        else:
            load_existing_manifest(manifest_path, objects)

    return created, unchanged, manifest_created


def parse_args(arguments: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Import the approved Orion files from commit "
            f"{UPSTREAM_COMMIT} without reading worktree file contents."
        )
    )
    parser.add_argument(
        "--source-repo",
        type=Path,
        required=True,
        help="Git repository containing the fixed Orion commit",
    )
    parser.add_argument(
        "--target",
        type=Path,
        required=True,
        help="Destination for the immutable curated snapshot",
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if arguments is None else arguments)
    source_repo = args.source_repo.expanduser().resolve()
    target_root = Path(os.path.abspath(os.fspath(args.target.expanduser())))
    try:
        created, unchanged, manifest_created = import_snapshot(
            source_repo, target_root
        )
    except SnapshotError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    total = created + unchanged
    if created == 0 and not manifest_created:
        print(f"unchanged: verified {total} Orion files and UPSTREAM.json")
    else:
        print(
            f"imported: {created} files created, {unchanged} already verified; "
            f"manifest_created={str(manifest_created).lower()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
