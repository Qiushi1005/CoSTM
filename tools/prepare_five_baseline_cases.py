#!/usr/bin/env python3
"""Create portable N=3/N=5/N=7 case files for the five-baseline runner."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from costm.native.catalog import load_catalog  # noqa: E402
from costm.experiments.arrivals import ArrivalSpec, write_manifest  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--profile-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--physical-sm", required=True, type=int)
    parser.add_argument("--rps", type=float, default=1.0)
    parser.add_argument("--duration-seconds", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=8916)
    parser.add_argument("--distribution", choices=("uniform", "exponential", "poisson"), default="poisson")
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        if args.physical_sm <= 0 or args.rps <= 0 or args.duration_seconds <= 0 or args.seed < 0:
            raise ValueError("physical SM, RPS, duration, and seed are invalid")
        catalog = load_catalog(ROOT / "models/catalog.json")
        by_id = {model.id: model for model in catalog.models}
        artifact_root = args.artifact_root.expanduser().resolve(strict=True)
        profile_root = args.profile_root.expanduser().resolve(strict=True)
        output_root = args.output_root.expanduser().resolve(strict=False)
        outputs = []
        for size in (3, 5, 7):
            config_path = ROOT / f"configs/single-node/n{size}.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            case_root = output_root / f"n{size}_low"
            case_path = case_root / "case.json"
            arrival = case_root / "arrival.csv"
            metadata_path = arrival.with_suffix(".csv.metadata.json")
            if not args.replace and any(path.exists() for path in (case_path, arrival, metadata_path)):
                raise ValueError(f"case already exists; pass --replace: {case_root}")
            specs = tuple(
                ArrivalSpec(index, args.rps, args.duration_seconds, args.seed + index, args.distribution)
                for index in range(size)
            )
            metadata = write_manifest(arrival, specs)
            models = []
            for row in config["models"]:
                model_id = str(row["model_id"])
                spec = by_id[model_id]
                artifact = (artifact_root / model_id).resolve(strict=True)
                profile = (profile_root / model_id / "profile.json").resolve(strict=True)
                models.append({
                    "client_id": int(row["client_id"]),
                    "architecture": spec.architecture,
                    "model_id": model_id,
                    "role": str(row["role"]),
                    "batch": spec.batch,
                    "artifact": str(artifact),
                    "profile": str(profile),
                    "restricted_sms": list(row["restricted_sms"]),
                })
            case = {
                "schema_version": 1,
                "name": f"n{size}_equal_rps",
                "seed": args.seed,
                "measurement_seconds": args.duration_seconds,
                "arrival": str(arrival.resolve()),
                "arrival_sha256": _sha256(arrival),
                "arrival_metadata": metadata,
                "gpu_contract": {"physical_sm": args.physical_sm},
                "models": models,
            }
            case_path.write_text(json.dumps(case, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            outputs.append(str(case_path.resolve()))
        print(json.dumps({"cases": outputs}, indent=2, sort_keys=True))
        return 0
    except (KeyError, OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
