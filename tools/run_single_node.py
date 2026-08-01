#!/usr/bin/env python3
"""Build and optionally execute one auditable native N=3/N=5/N=7 command."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from costm.native.catalog import load_catalog  # noqa: E402
from costm.native.model_sets import model_set  # noqa: E402


_STRIPPED_ENVIRONMENT = {
    "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
    "CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING",
    "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT",
    "LD_PRELOAD",
}


def native_environment(source: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a clean native environment while preserving the MPS connection."""

    environment = dict(os.environ if source is None else source)
    for name in tuple(environment):
        if name in _STRIPPED_ENVIRONMENT or name.startswith("ORION_"):
            environment.pop(name, None)
    return environment


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", required=True, type=int, choices=(3, 5, 7))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mechanism", choices=("costm", "bless"), default="costm")
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--arrival", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--profile-root", required=True, type=Path)
    parser.add_argument("--result-dir", required=True, type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--hp-policy", help="binding, none, auto, or a model ID")
    parser.add_argument("--ddl-aware", action="store_true")
    parser.add_argument("--ddl-multiplier", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _load_config(path: Path, size: int) -> dict[str, object]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") != 1 or document.get("model_set_size") != size:
        raise ValueError(f"invalid N={size} configuration: {path}")
    models = document.get("models")
    runtime = document.get("runtime")
    if not isinstance(models, list) or len(models) != size or not isinstance(runtime, dict):
        raise ValueError("configuration model/runtime section is invalid")
    expected = model_set(size)
    actual_ids = tuple(row.get("model_id") for row in models if isinstance(row, dict))
    actual_roles = tuple(row.get("role") for row in models if isinstance(row, dict))
    if actual_ids != tuple(row.model_id for row in expected) or actual_roles != tuple(row.role for row in expected):
        raise ValueError("configuration differs from the canonical runtime model order")
    if [row.get("client_id") for row in models] != list(range(size)):
        raise ValueError("configuration client IDs must be contiguous from zero")
    catalog = load_catalog(ROOT / "models/catalog.json")
    for row in models:
        catalog.model(str(row["model_id"]))
        sms = row.get("restricted_sms")
        if not isinstance(sms, list) or not sms or any(not isinstance(value, int) or value <= 0 for value in sms) or len(sms) != len(set(sms)):
            raise ValueError(f"invalid restricted SM set for {row['model_id']}")
    return document


def _command(args: argparse.Namespace, config: dict[str, object]) -> list[str]:
    runtime = config["runtime"]
    hp_policy = str(runtime["hp_policy"] if args.hp_policy is None else args.hp_policy)
    if args.ddl_aware:
        if args.mechanism != "costm":
            raise ValueError("DDL awareness is available only for CoSTM")
        hp_policy = "auto"
        if args.ddl_multiplier <= 1.0:
            raise ValueError("DDL multiplier must be greater than one")
    command = [
        str(args.binary.expanduser().resolve(strict=not args.dry_run)),
        "--arrival", str(args.arrival.expanduser().resolve(strict=not args.dry_run)),
        "--result-dir", str(args.result_dir.expanduser().resolve(strict=False)),
        "--mode", "adaptive",
    ]
    artifact_root = args.artifact_root.expanduser().resolve(strict=not args.dry_run)
    profile_root = args.profile_root.expanduser().resolve(strict=not args.dry_run)
    for row in config["models"]:
        model_id = str(row["model_id"])
        artifact = artifact_root / model_id
        profile = profile_root / model_id / "profile.json"
        if not args.dry_run:
            artifact.resolve(strict=True)
            profile.resolve(strict=True)
        role = str(row["role"])
        sms = "|".join(str(value) for value in row["restricted_sms"])
        command.extend(("--model", f"{row['client_id']},{role},{artifact},{profile},{sms},shared"))
    command.extend((
        "--squad-kernels", str(runtime["squad_kernels"]),
        "--be-only-kernels", str(runtime["be_only_kernels"] if args.mechanism == "costm" else 50),
        "--hp-u-quantum-us", str(runtime["hp_u_quantum_us"]),
        "--be-u-quantum-us", str(runtime["be_u_quantum_us"]),
        "--max-hp-squads", str(runtime["max_hp_squads"]),
        "--context-handoff-us", "auto",
    ))
    if args.mechanism == "costm":
        command.extend((
            "--prefer-be-completion",
            "--hp-policy", hp_policy,
            "--max-per-model-nsp-slowdown", str(runtime["max_per_model_nsp_slowdown"]),
        ))
        if args.ddl_aware:
            command.extend(("--ddl-aware", "--ddl-multiplier", f"{args.ddl_multiplier:g}"))
    else:
        command.extend(("--hp-policy", "none", "--host-ordered-handoff", "--bless-paper-objective"))
    command.extend(("--device", str(args.device)))
    return command


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        config_path = (args.config or ROOT / f"configs/single-node/n{args.n}.json").resolve(strict=True)
        config = _load_config(config_path, args.n)
        command = _command(args, config)
        record = {
            "schema_version": 1,
            "mechanism": args.mechanism,
            "model_set_size": args.n,
            "config": str(config_path),
            "config_sha256": _sha256(config_path),
            "command": command,
        }
        if args.dry_run:
            print(json.dumps(record, indent=2, sort_keys=True))
            return 0
        result_dir = args.result_dir.expanduser().resolve(strict=False)
        if result_dir.exists() and any(result_dir.iterdir()):
            raise ValueError(f"result directory is not empty: {result_dir}")
        completed = subprocess.run(command, env=native_environment(), check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"native runtime exited with status {completed.returncode}")
        record.update({
            "binary_sha256": _sha256(args.binary.expanduser().resolve(strict=True)),
            "arrival_sha256": _sha256(args.arrival.expanduser().resolve(strict=True)),
        })
        (result_dir / "run_command.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(result_dir)
        return 0
    except (OSError, RuntimeError, ValueError, TypeError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
