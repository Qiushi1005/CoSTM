"""Single deployment entry point for CoSTM native model artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Sequence

from .builder import (
    ArtifactBuildError,
    build_catalog_artifact,
    repository_commit,
    validate_artifact,
)
from .catalog import CatalogError, DEFAULT_CATALOG


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="build and atomically publish an artifact")
    build.add_argument("--model", required=True)
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    build.add_argument("--builder-commit")
    build.add_argument(
        "--target",
        default="cuda -arch=sm_70",
        choices=("cuda -arch=sm_70", "cuda -arch=sm_89"),
    )
    build.add_argument(
        "--schedule-bundle",
        type=Path,
        help="audited PrimFunc bundle; --model selects its formal identity",
    )
    build.add_argument("--replace", action="store_true")
    build.add_argument("--evidence-dir", type=Path)

    for name in ("validate", "verify"):
        validate = commands.add_parser(name, help="validate an artifact without TVM")
        validate.add_argument("artifact", type=Path)
    return parser.parse_args(argv)


def _validation_result(path: Path) -> dict[str, object]:
    manifest = validate_artifact(path)
    manifest_path = path / "manifest.json"
    return {
        "artifact": str(path),
        "kernel_count": manifest["kernel_count"],
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "model_id": manifest["model"]["id"],
        "status": "valid",
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command in ("validate", "verify"):
            print(json.dumps(_validation_result(args.artifact), sort_keys=True))
            return 0
        commit = repository_commit()
        if args.builder_commit is not None and args.builder_commit != commit:
            raise ArtifactBuildError(
                "--builder-commit must equal the clean repository HEAD"
            )
        result = build_catalog_artifact(
            args.model,
            args.output,
            catalog_path=args.catalog,
            builder_commit=commit,
            target=args.target,
            schedule_bundle=args.schedule_bundle,
            replace=args.replace,
            evidence_dir=args.evidence_dir,
        )
        print(json.dumps(_validation_result(result.path), sort_keys=True))
        return 0
    except (ArtifactBuildError, CatalogError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main", "parse_args"]
