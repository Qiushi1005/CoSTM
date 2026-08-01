#!/usr/bin/env python3
"""Export the frozen model contracts and optional exact parameter counts."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from costm.native.catalog import load_catalog  # noqa: E402


CORE_MODELS = {
    "resnet50_bs4",
    "resnet101_bs4",
    "mobilenet_v2_bs4",
    "bert_base_qa_bs4_seq384",
    "densenet121_bs4",
    "vgg16_bs4",
    "yolov5s_bs4_640",
}


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=ROOT / "models/catalog.json",
    )
    parser.add_argument("--include-parameters", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def _parameter_count(spec) -> int:
    from costm.native.models import instantiate_model

    model = instantiate_model(spec)
    try:
        return sum(parameter.numel() for parameter in model.parameters())
    finally:
        del model
        gc.collect()


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        catalog = load_catalog(args.catalog.expanduser().resolve(strict=True))
        rows = []
        for spec in catalog.models:
            row = {
                "model_id": spec.id,
                "architecture": spec.architecture,
                "core_model": spec.id in CORE_MODELS,
                "batch": spec.batch,
                "dtype": spec.dtype,
                "seed": spec.seed,
                "inputs": [
                    {"name": tensor.name, "shape": list(tensor.shape), "dtype": tensor.dtype}
                    for tensor in spec.inputs
                ],
                "outputs": [
                    {"name": tensor.name, "shape": list(tensor.shape), "dtype": tensor.dtype}
                    for tensor in spec.outputs
                ],
                "parameters": _parameter_count(spec) if args.include_parameters else None,
            }
            rows.append(row)
            print(f"{spec.id}: {row['parameters'] if args.include_parameters else 'contract-only'}", file=sys.stderr, flush=True)
        document = {
            "schema_version": 1,
            "initialization": "deterministic random weights; no checkpoints",
            "models": rows,
        }
        encoded = json.dumps(document, indent=2, sort_keys=True) + "\n"
        if args.output:
            output = args.output.expanduser().resolve(strict=False)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(encoded, encoding="utf-8")
        else:
            print(encoded, end="")
        return 0
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
