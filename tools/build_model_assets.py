#!/usr/bin/env python3
"""Build a selected or complete native artifact catalog for SM70 or SM89."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from costm.native.builder import build_catalog_artifact, validate_artifact  # noqa: E402
from costm.native.catalog import load_catalog  # noqa: E402


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=("sm_70", "sm_89"))
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--catalog", type=Path, default=ROOT / "models/catalog.json")
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--builder-identity", default="anonymous-release")
    parser.add_argument("--use-tuned-sm70-schedules", action="store_true")
    return parser.parse_args(argv)


def _schedule_map() -> dict[str, Path]:
    schedules: dict[str, Path] = {}
    for manifest in sorted((ROOT / "data/tuned_schedules").glob("**/manifest.json")):
        document = json.loads(manifest.read_text(encoding="utf-8"))
        if document.get("compiler", {}).get("target") != "cuda -arch=sm_70":
            continue
        for model in document.get("models", []):
            model_id = model.get("id") if isinstance(model, dict) else None
            if not isinstance(model_id, str) or model_id in schedules:
                raise ValueError(f"ambiguous tuned schedule identity: {model_id!r}")
            schedules[model_id] = manifest
    return schedules


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        if args.use_tuned_sm70_schedules and args.target != "sm_70":
            raise ValueError("the included tuned schedules are SM70-only")
        catalog_path = args.catalog.expanduser().resolve(strict=True)
        catalog = load_catalog(catalog_path)
        available = tuple(model.id for model in catalog.models)
        selected = tuple(args.models or available)
        if not selected or len(selected) != len(set(selected)) or set(selected) - set(available):
            raise ValueError("requested model set is empty, duplicated, or unknown")
        output_root = args.artifact_root.expanduser().resolve(strict=False)
        output_root.mkdir(parents=True, exist_ok=True)
        schedules = _schedule_map() if args.use_tuned_sm70_schedules else {}
        rows = []
        for index, model_id in enumerate(selected, start=1):
            destination = output_root / model_id
            if destination.is_dir():
                manifest = validate_artifact(destination)
                status = "validated-existing"
            else:
                result = build_catalog_artifact(
                    model_id,
                    destination,
                    catalog_path=catalog_path,
                    builder_commit=args.builder_identity,
                    target=f"cuda -arch={args.target}",
                    schedule_bundle=schedules.get(model_id),
                )
                manifest = result.manifest
                status = "built"
            if manifest.get("target") != f"cuda -arch={args.target}" or manifest.get("model", {}).get("id") != model_id:
                raise ValueError(f"artifact identity differs for {model_id}")
            row = {"index": index, "model_id": model_id, "status": status, "schedule_bundle": str(schedules[model_id]) if model_id in schedules else None}
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
        (output_root / "build_manifest.json").write_text(json.dumps({"schema_version": 1, "target": args.target, "models": rows}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return 0
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
