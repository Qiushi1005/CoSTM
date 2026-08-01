#!/usr/bin/env python3
"""Build and profile the persistent 16-model SM89 native asset catalog."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from typing import Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.native.builder import (  # noqa: E402
    build_catalog_artifact,
    validate_artifact,
)
from costm.native.catalog import load_catalog  # noqa: E402
from costm.runtime.lane_manager import IsolatedMPS  # noqa: E402


NEW_MODELS = (
    "efficientnet_b0_bs4",
    "squeezenet1_1_bs4",
    "shufflenet_v2_x1_0_bs4",
    "resnet18_bs4",
    "resnet34_bs4",
    "convnext_tiny_bs2",
    "vit_b_16_bs1",
    "distilbert_qa_bs2_seq256",
    "roberta_base_qa_bs1_seq256",
)
ALL_MODELS = tuple(
    model.id
    for model in load_catalog(COSTM_ROOT / "models/catalog.json").models
)
PHYSICAL_SM = 128
CONTEXT_SMS = (16, 32, 64, 96, PHYSICAL_SM)
RESTRICTED_SMS = tuple(value for value in CONTEXT_SMS if value < PHYSICAL_SM)


class Model16AssetError(RuntimeError):
    """Raised when an SM89 model asset is incomplete or inconsistent."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> Mapping[str, object]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, Mapping):
        raise Model16AssetError(f"JSON root must be an object: {path}")
    return document


def _write_json(path: Path, document: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _source_identity(catalog: Path) -> tuple[str, list[dict[str, object]]]:
    files = [catalog.resolve()]
    files.extend(sorted((COSTM_ROOT / "costm/bless_static").glob("*.py")))
    records = []
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(COSTM_ROOT).as_posix()
        file_hash = _sha256(path)
        records.append({"path": relative, "sha256": file_hash})
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(file_hash))
    return digest.hexdigest(), records


def _validate_sm89_artifact(path: Path, model_id: str) -> Mapping[str, object]:
    document = validate_artifact(path)
    if document.get("target") != "cuda -arch=sm_89":
        raise Model16AssetError(f"artifact target is not sm_89: {path}")
    model = document.get("model")
    if not isinstance(model, Mapping) or model.get("id") != model_id:
        raise Model16AssetError(f"artifact identity differs: {path}")
    return document


def _validate_profile(path: Path, model_id: str) -> Mapping[str, object]:
    document = _json(path)
    if (
        document.get("model_id") != model_id
        or document.get("physical_sm") != PHYSICAL_SM
        or document.get("correctness") is not True
    ):
        raise Model16AssetError(f"profile identity/correctness differs: {path}")
    contexts = document.get("contexts")
    if not isinstance(contexts, list):
        raise Model16AssetError(f"profile has no contexts: {path}")
    actual = [
        row.get("actual_sm") for row in contexts if isinstance(row, Mapping)
    ]
    if sorted(actual) != list(CONTEXT_SMS):
        raise Model16AssetError(
            f"profile contexts differ for {model_id}: expected {CONTEXT_SMS}, found {actual}"
        )
    return document


def _asset_rows(
    model_ids: Sequence[str], asset_root: Path
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model_id in model_ids:
        artifact = asset_root / "artifacts" / model_id
        profile = asset_root / "profiles" / model_id / "profile.json"
        artifact_valid = False
        profile_valid = False
        if artifact.is_dir():
            _validate_sm89_artifact(artifact, model_id)
            artifact_valid = True
        if profile.is_file():
            _validate_profile(profile, model_id)
            profile_valid = True
        rows.append(
            {
                "model_id": model_id,
                "artifact": os.fspath(artifact),
                "artifact_status": "validated" if artifact_valid else "pending",
                "artifact_manifest_sha256": (
                    _sha256(artifact / "manifest.json") if artifact_valid else None
                ),
                "profile": os.fspath(profile),
                "profile_status": "validated" if profile_valid else "pending",
                "profile_sha256": _sha256(profile) if profile_valid else None,
            }
        )
    return rows


def _record_manifest(
    path: Path,
    catalog: Path,
    asset_root: Path,
    source_hash: str,
    source_files: Sequence[Mapping[str, object]],
) -> None:
    model_ids = tuple(model.id for model in load_catalog(catalog).models)
    rows = _asset_rows(model_ids, asset_root)
    _write_json(
        path,
        {
            "schema_version": 1,
            "kind": "costm_ada4090_model16_assets",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "catalog": {"path": os.fspath(catalog), "sha256": _sha256(catalog)},
            "source_tree_sha256": source_hash,
            "source_files": list(source_files),
            "architecture": "sm_89",
            "physical_sm": PHYSICAL_SM,
            "required_context_sm": list(CONTEXT_SMS),
            "models": rows,
            "artifact_validated": sum(
                row["artifact_status"] == "validated" for row in rows
            ),
            "profile_validated": sum(
                row["profile_status"] == "validated" for row in rows
            ),
            "total": len(rows),
        },
    )


def build_models(
    model_ids: Sequence[str],
    *,
    catalog: Path,
    asset_root: Path,
    source_hash: str,
    root_manifest: Path,
    source_files: Sequence[Mapping[str, object]],
) -> None:
    builder_identity = f"uncommitted-source-tree-sha256:{source_hash}"
    for index, model_id in enumerate(model_ids, start=1):
        destination = asset_root / "artifacts" / model_id
        if destination.is_dir():
            _validate_sm89_artifact(destination, model_id)
            print(f"[{index}/{len(model_ids)}] artifact existing {model_id}", flush=True)
        else:
            print(f"[{index}/{len(model_ids)}] artifact build {model_id}", flush=True)
            build_catalog_artifact(
                model_id,
                destination,
                catalog_path=catalog,
                builder_commit=builder_identity,
                target="cuda -arch=sm_89",
            )
            _validate_sm89_artifact(destination, model_id)
            print(f"[{index}/{len(model_ids)}] artifact validated {model_id}", flush=True)
        _record_manifest(
            root_manifest, catalog, asset_root, source_hash, source_files
        )
        gc.collect()


def profile_models(
    model_ids: Sequence[str],
    *,
    profiler: Path,
    asset_root: Path,
    catalog: Path,
    source_hash: str,
    source_files: Sequence[Mapping[str, object]],
    root_manifest: Path,
    timeout_seconds: float,
) -> None:
    pending = [
        model_id
        for model_id in model_ids
        if not (asset_root / "profiles" / model_id / "profile.json").is_file()
    ]
    for model_id in model_ids:
        _validate_sm89_artifact(asset_root / "artifacts" / model_id, model_id)
    if not pending:
        for model_id in model_ids:
            _validate_profile(
                asset_root / "profiles" / model_id / "profile.json", model_id
            )
        return
    session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    mps = IsolatedMPS(
        Path("/tmp") / f"costm_mps_{os.getpid()}_{secrets.token_hex(6)}",
        asset_root / "profile_sessions" / session / "mps_evidence",
    )
    try:
        mps.start()
        environment = dict(os.environ)
        environment.update(mps.environment)
        environment["CUDA_VISIBLE_DEVICES"] = "0"
        for index, model_id in enumerate(model_ids, start=1):
            output_root = asset_root / "profiles" / model_id
            profile = output_root / "profile.json"
            csv_path = output_root / "kernels.csv"
            if profile.is_file():
                _validate_profile(profile, model_id)
                print(f"[{index}/{len(model_ids)}] profile existing {model_id}", flush=True)
                continue
            allowed_retry_files = {"command.json", "stdout.txt", "stderr.txt"}
            unexpected = (
                {path.name for path in output_root.iterdir()} - allowed_retry_files
                if output_root.exists()
                else set()
            )
            if unexpected:
                raise Model16AssetError(
                    f"partial profile directory requires inspection: {output_root} "
                    f"contains {sorted(unexpected)}"
                )
            output_root.mkdir(parents=True, exist_ok=True)
            command = (
                os.fspath(profiler),
                "--artifact",
                os.fspath(asset_root / "artifacts" / model_id),
                "--restricted-sm",
                ",".join(str(value) for value in RESTRICTED_SMS),
                "--device",
                "0",
                "--warmups",
                "10",
                "--repeats",
                "50",
                "--json",
                os.fspath(profile),
                "--csv",
                os.fspath(csv_path),
            )
            (output_root / "command.json").write_text(
                json.dumps(list(command), indent=2) + "\n", encoding="utf-8"
            )
            print(f"[{index}/{len(model_ids)}] profile run {model_id}", flush=True)
            completed = subprocess.run(
                command,
                env=environment,
                text=True,
                capture_output=True,
                check=False,
                timeout=timeout_seconds,
            )
            (output_root / "stdout.txt").write_text(
                completed.stdout, encoding="utf-8"
            )
            (output_root / "stderr.txt").write_text(
                completed.stderr, encoding="utf-8"
            )
            if completed.returncode != 0:
                raise Model16AssetError(
                    f"profiler failed for {model_id}: {completed.stderr[-2000:]}"
                )
            _validate_profile(profile, model_id)
            print(f"[{index}/{len(model_ids)}] profile validated {model_id}", flush=True)
            _record_manifest(
                root_manifest, catalog, asset_root, source_hash, source_files
            )
    finally:
        mps.stop()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "profile", "all", "manifest"))
    parser.add_argument(
        "--catalog",
        type=Path,
        default=COSTM_ROOT / "models/catalog.json",
    )
    parser.add_argument(
        "--asset-root", type=Path, default=COSTM_ROOT / "data/local/ada4090"
    )
    parser.add_argument(
        "--profiler",
        type=Path,
        default=COSTM_ROOT / "build/ada4090/costm-kernel-profiler",
    )
    parser.add_argument("--models", nargs="+", default=list(ALL_MODELS))
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        catalog = args.catalog.expanduser().resolve(strict=True)
        asset_root = args.asset_root.expanduser().resolve(strict=False)
        asset_root.mkdir(parents=True, exist_ok=True)
        available = {model.id for model in load_catalog(catalog).models}
        models = tuple(args.models)
        if len(available) != 16:
            raise Model16AssetError(f"catalog must contain exactly 16 models, found {len(available)}")
        unknown = sorted(set(models) - available)
        if unknown:
            raise Model16AssetError(f"unknown requested models: {unknown}")
        source_hash, source_files = _source_identity(catalog)
        root_manifest = asset_root / "model16_manifest.json"
        if args.action in {"build", "all"}:
            build_models(
                models,
                catalog=catalog,
                asset_root=asset_root,
                source_hash=source_hash,
                root_manifest=root_manifest,
                source_files=source_files,
            )
        if args.action in {"profile", "all"}:
            profiler = args.profiler.expanduser().resolve(strict=True)
            profile_models(
                models,
                profiler=profiler,
                asset_root=asset_root,
                catalog=catalog,
                source_hash=source_hash,
                source_files=source_files,
                root_manifest=root_manifest,
                timeout_seconds=args.timeout_seconds,
            )
        _record_manifest(
            root_manifest, catalog, asset_root, source_hash, source_files
        )
        print(os.fspath(root_manifest), flush=True)
        return 0
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
