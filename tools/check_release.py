#!/usr/bin/env python3
"""Validate the anonymous release structure and frozen experiment contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "README.md", "LICENSE", "THIRD_PARTY.md", "pyproject.toml",
    "models/catalog.json",
    "configs/single-node/n3.json", "configs/single-node/n5.json", "configs/single-node/n7.json",
    "configs/multi-node/paper.json", "native/costm/benchmark_main.cpp",
    "costm/reporting.py", "tools/demo.py", "tools/run_single_node.py",
    "tools/run_five_baseline.py", "tools/run_edge_exp5_exp8.py",
    "costm/runtime/orion_launcher.py", "tools/build_orion_runtime.py",
    "scripts/bootstrap/import_orion.py", "patches/orion-v100-runtime.patch",
    "docs/REPRODUCIBILITY.md", "docs/RESULT_PROVENANCE.md",
)
FORBIDDEN_SUFFIXES = {
    ".pt", ".pth", ".onnx", ".tar", ".gz", ".zip", ".pyc", ".pyo",
    ".pdf", ".png", ".jpg", ".jpeg",
}
IGNORED_TOP_LEVEL = {".cache", ".venv", "build"}
IGNORED_PARTS = {"__pycache__", ".pytest_cache"}
EXECUTABLES = (
    "scripts/run_demo.sh", "scripts/reproduce_figures.sh", "scripts/smoke_test.sh",
    "scripts/build_costm_runtime.sh",
    "scripts/build_costm_profiler.sh",
    "scripts/build_costm_worker.sh",
)
FIGURE_FILES = {
    "figures/exp1_exp8_metrics.json",
    "figures/exp1_five_baseline/plot_five_baseline.py",
    "figures/exp2_sm_hp/plot_sm_hp_sweep.py",
    "figures/exp3_exp4/plot_exp3_exp4.py",
    "figures/exp5_exp8/plot_edge_exp5_exp8.py",
}


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    return parser.parse_args(argv)


def _release_paths(root: Path) -> list[Path]:
    if (root / ".git").exists():
        completed = subprocess.run(
            ("git", "-C", str(root), "ls-files", "-z"),
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.decode("utf-8", errors="replace").strip())
        return [root / Path(item.decode("utf-8")) for item in completed.stdout.split(b"\0") if item]
    paths = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(part in IGNORED_PARTS or part == ".git" for part in relative.parts):
            continue
        if relative.parts[0] in IGNORED_TOP_LEVEL:
            continue
        if relative.parts[:2] == ("data", "local"):
            continue
        if relative.parts[0] == "results" and relative.as_posix() != "results/README.md":
            continue
        paths.append(path)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    root = _arguments(argv).root.expanduser().resolve(strict=True)
    errors = []
    try:
        release_paths = _release_paths(root)
    except (OSError, RuntimeError, UnicodeDecodeError) as error:
        print(f"error: cannot enumerate release files: {error}", file=sys.stderr)
        return 2
    release_files = [path for path in release_paths if path.is_file()]
    release_names = {path.relative_to(root).as_posix() for path in release_files}
    for relative in REQUIRED:
        if relative not in release_names:
            errors.append(f"missing required file: {relative}")
    for relative in EXECUTABLES:
        path = root / relative
        if relative in release_names and path.stat().st_mode & 0o111 == 0:
            errors.append(f"script is not executable: {relative}")
    actual_figure_files = {
        relative for relative in release_names if relative.startswith("figures/")
    }
    if actual_figure_files != FIGURE_FILES:
        errors.append(
            "figures/ must contain four plotting scripts and one aggregate JSON: "
            f"observed={sorted(actual_figure_files)}"
        )
    aggregate_path = root / "figures/exp1_exp8_metrics.json"
    try:
        aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
        experiments = aggregate["experiments"]
        if aggregate.get("schema_version") != 1 or set(experiments) != {
            f"exp{index}" for index in range(1, 9)
        }:
            errors.append("aggregate plotting data must contain exactly EXP1-EXP8")
        prohibited_keys = {"path", "sha256", "timestamp", "request_id", "repeat"}

        def walk(value: object) -> None:
            if isinstance(value, dict):
                overlap = prohibited_keys & set(value)
                if overlap:
                    errors.append(f"aggregate plotting data leaks detailed keys: {sorted(overlap)}")
                for nested in value.values():
                    walk(nested)
            elif isinstance(value, list):
                for nested in value:
                    walk(nested)

        walk(aggregate)
    except (KeyError, OSError, TypeError, json.JSONDecodeError) as error:
        errors.append(f"cannot validate aggregate plotting data: {error}")
    for path in release_paths:
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            errors.append(f"symbolic link is not allowed: {relative}")
        elif path.is_file():
            if path.suffix.lower() in FORBIDDEN_SUFFIXES:
                errors.append(f"large/generated asset type is not allowed: {relative}")
            if path.stat().st_size > 16 * 1024 * 1024:
                errors.append(f"file exceeds 16 MiB: {relative}")
    try:
        catalog = json.loads((root / "models/catalog.json").read_text(encoding="utf-8"))
        models = catalog["models"]
        if len(models) != 16 or len({row["id"] for row in models}) != 16:
            errors.append("model catalog must contain 16 unique models")
        readme = (root / "README.md").read_text(encoding="utf-8")
        missing_readme_models = sorted(
            row["id"] for row in models if f"`{row['id']}`" not in readme
        )
        if missing_readme_models:
            errors.append(
                "README model table is incomplete: "
                f"missing={missing_readme_models}"
            )
        for size in (3, 5, 7):
            config = json.loads((root / f"configs/single-node/n{size}.json").read_text(encoding="utf-8"))
            rows = config["models"]
            if config.get("model_set_size") != size or len(rows) != size:
                errors.append(f"N={size} configuration cardinality differs")
            if [row["client_id"] for row in rows] != list(range(size)):
                errors.append(f"N={size} client IDs differ")
    except (KeyError, OSError, TypeError, json.JSONDecodeError) as error:
        errors.append(f"cannot validate JSON contracts: {error}")
    for requirement in ("runtime.txt", "plot.txt", "test.txt"):
        path = root / "requirements" / requirement
        try:
            lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        except OSError as error:
            errors.append(f"cannot read requirements/{requirement}: {error}")
            continue
        for line in lines:
            if line and not line.startswith("#") and "==" not in line:
                errors.append(f"dependency is not exactly pinned in requirements/{requirement}: {line}")
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 2
    count = len(release_files)
    print(f"release check passed: {count} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
