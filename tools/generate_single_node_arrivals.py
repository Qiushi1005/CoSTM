#!/usr/bin/env python3
"""Generate a hash-bound equal-RPS arrival trace for N=3, N=5, or N=7."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from costm.experiments.arrivals import ArrivalSpec, write_manifest  # noqa: E402


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", required=True, type=int, choices=(3, 5, 7))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rps", type=float)
    parser.add_argument("--duration-seconds", type=float)
    parser.add_argument("--distribution", choices=("uniform", "exponential", "poisson"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args(argv)


def _config(path: Path, size: int) -> dict[str, object]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("model_set_size") != size:
        raise ValueError(f"configuration does not describe N={size}: {path}")
    models = document.get("models")
    if not isinstance(models, list) or len(models) != size:
        raise ValueError("configuration model count differs from N")
    if [row.get("client_id") for row in models if isinstance(row, dict)] != list(range(size)):
        raise ValueError("configuration client IDs must be contiguous from zero")
    return document


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        path = (args.config or ROOT / f"configs/single-node/n{args.n}.json").resolve(strict=True)
        document = _config(path, args.n)
        defaults = document["arrival"]
        output = args.output.expanduser().resolve(strict=False)
        metadata = output.with_suffix(output.suffix + ".metadata.json")
        if not args.replace and (output.exists() or metadata.exists()):
            raise ValueError("arrival output already exists; pass --replace to overwrite")
        rps = float(defaults["rps_per_model"] if args.rps is None else args.rps)
        duration = float(defaults["duration_seconds"] if args.duration_seconds is None else args.duration_seconds)
        distribution = str(defaults["distribution"] if args.distribution is None else args.distribution)
        seed = int(defaults["seed"] if args.seed is None else args.seed)
        specs = tuple(
            ArrivalSpec(client_id=index, rps=rps, duration_seconds=duration, seed=seed + index, distribution=distribution)
            for index in range(args.n)
        )
        result = write_manifest(output, specs)
        print(json.dumps({"arrival": str(output), "metadata": str(metadata), "request_count": result["request_count"]}, sort_keys=True))
        return 0
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
