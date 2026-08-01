#!/usr/bin/env python3
"""Create auditable configuration projections for five-way proxy experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping, Sequence


BLESS_LABEL = "BLESS-inspired (ours)"
N3_HP_TIMESLICE_LABEL = "CoSTM N=3 HP time-slice"


class ProxyConfigurationError(ValueError):
    """Raised when a source case cannot be projected without ambiguity."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_object(path: Path) -> tuple[Path, dict[str, object]]:
    try:
        selected = path.expanduser().resolve(strict=True)
        document = json.loads(selected.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ProxyConfigurationError(f"cannot read source case {path}: {error}") from error
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ProxyConfigurationError("source case must be a schema_version=1 object")
    return selected, document


def _write_object(path: Path, document: Mapping[str, object]) -> None:
    selected = path.expanduser().resolve(strict=False)
    selected.parent.mkdir(parents=True, exist_ok=True)
    selected.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def project_bless_inspired(source_path: Path, output_path: Path) -> dict[str, object]:
    """Project an accepted CoSTM case into the frozen BLESS-inspired ablation."""

    source, document = _read_object(source_path)
    if document.get("native_mode") != "adaptive":
        raise ProxyConfigurationError("BLESS-inspired source must use adaptive mode")
    name = document.get("name")
    if not isinstance(name, str) or not name:
        raise ProxyConfigurationError("source case name must be a non-empty string")
    options = document.get("native_options")
    if not isinstance(options, dict):
        raise ProxyConfigurationError("source native_options must be an object")
    models = document.get("models")
    if not isinstance(models, list) or not models or not all(
        isinstance(model, dict) for model in models
    ):
        raise ProxyConfigurationError("source models must be a non-empty object list")
    hp_count = sum(model.get("role") == "HP" for model in models)
    if hp_count != 1:
        raise ProxyConfigurationError("source must retain exactly one HP workload role")
    if any(model.get("batch") != 4 for model in models):
        raise ProxyConfigurationError("BLESS-inspired target models must all use batch 4")

    projected = json.loads(json.dumps(document))
    projected["name"] = f"{name}_bless_inspired_ours"
    projected_options = projected["native_options"]
    assert isinstance(projected_options, dict)
    projected_options["hp_policy"] = "none"
    projected_options["prefer_be_completion"] = False
    projected_models = projected["models"]
    assert isinstance(projected_models, list)
    for model in projected_models:
        assert isinstance(model, dict)
        model.pop("nsp_isolation", None)
    projected["proxy_contract"] = {
        "label": BLESS_LABEL,
        "kind": "costm_component_ablation",
        "source_case": os.fspath(source),
        "source_case_sha256": _sha256(source),
        "semantic_changes": {
            "hp_policy": "none",
            "prefer_be_completion": False,
            "nsp_isolation": False,
        },
    }
    _write_object(output_path, projected)
    return projected


def project_n3_hp_timeslice(source_path: Path, output_path: Path) -> dict[str, object]:
    """Project the accepted N=3 case into the bounded HP time-slice candidate."""

    source, document = _read_object(source_path)
    if document.get("native_mode") != "adaptive":
        raise ProxyConfigurationError("N=3 time-slice source must use adaptive mode")
    name = document.get("name")
    if not isinstance(name, str) or not name:
        raise ProxyConfigurationError("source case name must be a non-empty string")
    options = document.get("native_options")
    if not isinstance(options, dict):
        raise ProxyConfigurationError("source native_options must be an object")
    if options.get("squad_kernels") != 100 or options.get("max_hp_squads") != 4:
        raise ProxyConfigurationError(
            "N=3 time-slice source must use the accepted 100-kernel/4-HP settings"
        )
    models = document.get("models")
    if not isinstance(models, list):
        raise ProxyConfigurationError("source models must be an object list")
    identities = [
        (model.get("model_id"), model.get("role"), model.get("batch"))
        for model in models
        if isinstance(model, dict)
    ]
    if identities != [
        ("mobilenet_v2_bs4", "BE", 4),
        ("resnet101_bs4", "BE", 4),
        ("resnet50_bs4", "HP", 4),
    ]:
        raise ProxyConfigurationError(
            "N=3 time-slice source must be MV2/R101/R50 batch4 with R50 HP"
        )

    projected = json.loads(json.dumps(document))
    projected["name"] = f"{name}_n3_hp_timeslice_v1"
    projected_options = projected["native_options"]
    assert isinstance(projected_options, dict)
    projected_options["squad_kernels"] = 32
    projected_options["max_hp_squads"] = 1
    projected["tuning_contract"] = {
        "label": N3_HP_TIMESLICE_LABEL,
        "kind": "costm_configuration_candidate",
        "source_case": os.fspath(source),
        "source_case_sha256": _sha256(source),
        "semantic_changes": {
            "squad_kernels": {"from": 100, "to": 32},
            "max_hp_squads": {"from": 4, "to": 1},
        },
    }
    _write_object(output_path, projected)
    return projected


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--projection",
        choices=("bless", "n3-hp-timeslice"),
        default="bless",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        projected = (
            project_bless_inspired(args.source, args.output)
            if args.projection == "bless"
            else project_n3_hp_timeslice(args.source, args.output)
        )
    except ProxyConfigurationError as error:
        print(f"error: {error}")
        return 2
    contract_key = "proxy_contract" if args.projection == "bless" else "tuning_contract"
    print(json.dumps(projected[contract_key], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
