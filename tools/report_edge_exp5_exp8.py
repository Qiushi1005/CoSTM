#!/usr/bin/env python3
"""Build direct-native publication-preview tables for edge EXP5-EXP8."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Iterable, Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.edge.scenarios import DEFAULT_NETWORK_TOTAL_MS, DEFAULT_RHO  # noqa: E402


PUBLIC_LABELS = {
    "costm": "costm",
    "jellyfish": "Jellyfish",
    "inss": "InSS-MEC",
    "jsas": "JSAS-MEC",
}
PRESETS = {
    "costm": "costm",
    "jellyfish": "jellyfish_adapted",
    "inss": "inss_adapted",
    "jsas": "jsas_mtmgs_adapted",
}
ALGORITHM_ORDER = tuple(PUBLIC_LABELS.values())
DIRECT_EVIDENCE = "direct native GPU measurement"
ABLATIONS = {
    "g0i0": (0, 0, "Neither"),
    "g1i0": (1, 0, "GPU sharing only"),
    "g0i1": (0, 1, "Interference only"),
    "costm": (1, 1, "costm"),
}


class ExpReportError(RuntimeError):
    """Raised when raw evidence cannot support a plotted value."""


@dataclass(frozen=True)
class Cell:
    directory: Path
    algorithm: str
    preset: str
    summary: Mapping[str, object]
    manifest: Mapping[str, object]
    requests: tuple[Mapping[str, str], ...]
    batches: tuple[Mapping[str, str], ...]

    @property
    def evidence(self) -> Mapping[str, object]:
        value = self.manifest.get("experiment_evidence")
        if not isinstance(value, Mapping):
            raise ExpReportError(f"missing experiment evidence: {self.directory}")
        return value

    @property
    def cell_id(self) -> str:
        cell = self.evidence.get("cell")
        if not isinstance(cell, Mapping) or not isinstance(cell.get("cell_id"), str):
            raise ExpReportError(f"missing cell ID: {self.directory}")
        return str(cell["cell_id"])


def _json(path: Path) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ExpReportError(f"invalid JSON {path}: {error}") from error
    if not isinstance(value, Mapping):
        raise ExpReportError(f"JSON root is not an object: {path}")
    return value


def _csv(path: Path) -> tuple[Mapping[str, str], ...]:
    try:
        with path.open(newline="", encoding="utf-8") as source:
            rows = tuple(csv.DictReader(source))
    except (OSError, csv.Error) as error:
        raise ExpReportError(f"invalid CSV {path}: {error}") from error
    if not rows:
        raise ExpReportError(f"CSV is empty: {path}")
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: Sequence[float], q: float) -> float:
    if not values or not 0.0 <= q <= 1.0:
        raise ExpReportError("invalid percentile input")
    selected = sorted(float(value) for value in values)
    position = (len(selected) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return selected[lower]
    weight = position - lower
    return selected[lower] * (1.0 - weight) + selected[upper] * weight


def weighted_percentile(values: Sequence[tuple[float, int]], q: float) -> float:
    if not values or not 0.0 <= q <= 1.0:
        raise ExpReportError("invalid weighted percentile input")
    selected = sorted((float(value), int(weight)) for value, weight in values)
    if any(not math.isfinite(value) or weight <= 0 for value, weight in selected):
        raise ExpReportError("invalid weighted percentile sample")
    threshold = q * sum(weight for _, weight in selected)
    cumulative = 0
    for value, weight in selected:
        cumulative += weight
        if cumulative >= threshold:
            return value
    return selected[-1][0]


def reject_indirect_evidence(*groups: Iterable[Mapping[str, object]]) -> None:
    for group in groups:
        for row in group:
            value = str(row.get("evidence_type", "")).lower()
            if value != DIRECT_EVIDENCE.lower():
                raise ExpReportError(f"indirect evidence is forbidden: {value or 'missing'}")


def inspect_native(
    directory: Path,
    algorithm: str,
    run_stage: str,
    expected_preset: str | None = None,
) -> Cell:
    directory = directory.expanduser().resolve(strict=True)
    if algorithm not in PRESETS:
        raise ExpReportError(f"unknown algorithm: {algorithm}")
    manifest = _json(directory / "manifest.json")
    summary = _json(directory / "summary.json")
    if manifest.get("kind") != "costm_native_online_run":
        raise ExpReportError(f"not native online evidence: {directory}")
    preset = manifest.get("preset")
    selected_preset = PRESETS[algorithm] if expected_preset is None else expected_preset
    if not isinstance(preset, Mapping) or preset.get("name") != selected_preset:
        raise ExpReportError(f"preset mismatch for {directory}")
    evidence = manifest.get("experiment_evidence")
    if not isinstance(evidence, Mapping):
        raise ExpReportError(f"missing experiment identity: {directory}")
    reject_indirect_evidence((evidence,))
    if evidence.get("run_stage") != run_stage:
        raise ExpReportError(f"run stage differs for {directory}")
    requests = _csv(directory / "online_requests.csv")
    batches = _csv(directory / "online_batches.csv")
    offered = int(summary.get("offered", -1))
    completed = int(summary.get("completed", -1))
    if offered <= 0 or completed != offered or len(requests) != offered:
        raise ExpReportError(f"incomplete request conservation: {directory}")
    if any(row.get("status") != "completed" for row in requests):
        raise ExpReportError(f"censored request latency is forbidden: {directory}")
    validation = summary.get("validation")
    if not isinstance(validation, Mapping) or validation.get("all_offered_accounted") is not True:
        raise ExpReportError(f"native validation failed: {directory}")
    return Cell(directory, algorithm, selected_preset, summary, manifest, requests, batches)


def _tier_name(rho: float) -> str:
    return f"rho_{rho:.3f}".replace(".", "p")


def _network_name(total_ms: float) -> str:
    return f"total_{int(total_ms)}ms"


def _cv_name(value: float) -> str:
    return f"cv_{value:.2f}".replace(".", "p")


def load_directory(root: Path, rho: float, algorithm: str) -> Path:
    if math.isclose(rho, DEFAULT_RHO):
        return root / "canonical" / _tier_name(DEFAULT_RHO) / algorithm
    return root / "load" / _tier_name(rho) / algorithm


def network_directory(root: Path, total_ms: float, algorithm: str) -> Path:
    if math.isclose(total_ms, DEFAULT_NETWORK_TOTAL_MS):
        return load_directory(root, DEFAULT_RHO, algorithm)
    return root / "network_absolute" / _network_name(total_ms) / algorithm


def imbalance_directory(root: Path, ingress_cv: float, algorithm: str) -> Path:
    return root / "imbalance" / _cv_name(ingress_cv) / algorithm


def _float(row: Mapping[str, str], field: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ExpReportError(f"invalid {field}") from error
    if not math.isfinite(value):
        raise ExpReportError(f"non-finite {field}")
    return value


def _bool(row: Mapping[str, str], field: str) -> bool:
    value = row.get(field, "").lower()
    if value not in {"true", "false"}:
        raise ExpReportError(f"invalid Boolean {field}")
    return value == "true"


def _latencies(cell: Cell) -> list[float]:
    return [_float(row, "e2e_ms") for row in cell.requests]


def metric_row(cell: Cell, coordinate: str, value: float) -> dict[str, object]:
    latencies = _latencies(cell)
    within = sum(_bool(row, "within_slo") for row in cell.requests)
    offloaded = sum(_bool(row, "offloaded") for row in cell.requests)
    duration = float(cell.manifest["formal_window"]["duration_seconds"])
    row: dict[str, object] = {
        coordinate: value,
        "algorithm": PUBLIC_LABELS[cell.algorithm],
        "offered": len(latencies),
        "completed": len(latencies),
        "ddl_attainment_pct": 100.0 * within / len(latencies),
        "slo_goodput_rps": within / duration,
        "mean_ms": statistics.fmean(latencies),
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "p99_ms": percentile(latencies, 0.99),
        "offload_rate_pct": 100.0 * offloaded / len(latencies),
        "batch_wait_mean_ms": statistics.fmean(
            _float(request, "batch_wait_ms") for request in cell.requests
        ),
        "gpu_queue_mean_ms": statistics.fmean(
            _float(request, "worker_queue_ms") for request in cell.requests
        ),
        "native_service_mean_ms": statistics.fmean(
            _float(request, "native_service_ms") for request in cell.requests
        ),
        "network_mean_ms": statistics.fmean(
            _float(request, "network_request_ms") + _float(request, "network_response_ms")
            for request in cell.requests
        ),
        "evidence_type": DIRECT_EVIDENCE,
        "run_stage": cell.evidence["run_stage"],
        "cell_id": cell.cell_id,
        "result_directory": os.fspath(cell.directory),
    }
    return row


def box_row(cell: Cell, rho: float) -> dict[str, object]:
    values = _latencies(cell)
    q1 = percentile(values, 0.25)
    median = percentile(values, 0.50)
    q3 = percentile(values, 0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    inside = [value for value in values if lower_fence <= value <= upper_fence]
    return {
        "rho": rho,
        "algorithm": PUBLIC_LABELS[cell.algorithm],
        "q1_ms": q1,
        "median_ms": median,
        "q3_ms": q3,
        "whisker_low_ms": min(inside),
        "whisker_high_ms": max(inside),
        "outliers": len(values) - len(inside),
        "requests": len(values),
        "evidence_type": DIRECT_EVIDENCE,
        "cell_id": cell.cell_id,
    }


def cdf_rows(cell: Cell, rho: float, points: int = 401) -> list[dict[str, object]]:
    values = _latencies(cell)
    return [
        {
            "rho": rho,
            "algorithm": PUBLIC_LABELS[cell.algorithm],
            "quantile": index / (points - 1),
            "cdf": index / (points - 1),
            "e2e_ms": percentile(values, index / (points - 1)),
            "evidence_type": DIRECT_EVIDENCE,
            "cell_id": cell.cell_id,
        }
        for index in range(points)
    ]


def utilization_row(cell: Cell) -> dict[str, object]:
    monitor = cell.manifest.get("hardware_monitor")
    if not isinstance(monitor, Mapping) or monitor.get("metric") != "nvidia_smi_dmon_sm":
        raise ExpReportError(f"missing dmon evidence: {cell.directory}")
    entry = monitor.get("summary")
    if not isinstance(entry, Mapping):
        raise ExpReportError(f"invalid dmon summary entry: {cell.directory}")
    path = cell.directory / str(entry.get("path", ""))
    if not path.is_file() or _sha256(path) != entry.get("sha256"):
        raise ExpReportError(f"dmon evidence hash mismatch: {cell.directory}")
    summary = _json(path)
    if int(summary.get("valid_samples", 0)) < 8 * 10:
        raise ExpReportError(f"insufficient pilot dmon samples: {cell.directory}")
    return {
        "rho": DEFAULT_RHO,
        "algorithm": PUBLIC_LABELS[cell.algorithm],
        "mean_gpu_util_pct": summary["mean_sm_activity_pct"],
        "p25_gpu_util_pct": summary["p25_sm_activity_pct"],
        "p75_gpu_util_pct": summary["p75_sm_activity_pct"],
        "samples": summary["valid_samples"],
        "metric": "nvidia-smi dmon SM activity",
        "evidence_type": DIRECT_EVIDENCE,
        "cell_id": cell.cell_id,
    }


def degradation_rows(cell: Cell) -> list[dict[str, object]]:
    grouped: dict[str, list[tuple[float, int]]] = {}
    for batch in cell.batches:
        actual = _float(batch, "native_service_ms")
        reference = _float(batch, "isolated_reference_ms")
        items = int(batch["items"])
        if actual <= 0.0 or reference <= 0.0 or items <= 0:
            raise ExpReportError(f"invalid same-quota batch evidence: {cell.directory}")
        grouped.setdefault(batch["model_id"], []).append((actual / reference, items))
    rows = []
    for model_id, values in sorted(grouped.items()):
        total = sum(items for _, items in values)
        ratio_p95 = weighted_percentile(values, 0.95)
        rows.append(
            {
                "rho": DEFAULT_RHO,
                "algorithm": PUBLIC_LABELS[cell.algorithm],
                "model_id": model_id,
                "requests": total,
                "shared_service_p95_to_isolated_profile_p95_ratio": ratio_p95,
                "service_deviation_pct": 100.0 * (ratio_p95 - 1.0),
                "reference": "request-weighted P95 shared service / isolated profile P95 at selected SM tier",
                "evidence_type": DIRECT_EVIDENCE,
                "cell_id": cell.cell_id,
            }
        )
    return rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> Path:
    if not rows:
        raise ExpReportError(f"cannot write empty table: {path}")
    fields = tuple(rows[0])
    if any(tuple(row) != fields for row in rows):
        raise ExpReportError(f"inconsistent table schema: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return path.resolve(strict=True)


def _write_json(path: Path, document: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(path)
    return path.resolve(strict=True)


def _parse_floats(value: str) -> tuple[float, ...]:
    result = tuple(float(item) for item in value.split(",") if item.strip())
    if not result or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("coordinate list must be non-empty and unique")
    return result


def build_report(
    *,
    result_root: Path,
    network_result_root: Path | None,
    imbalance_result_root: Path | None,
    output_root: Path,
    run_stage: str,
    loads: Sequence[float],
    network_ms: Sequence[float],
    ingress_cv: Sequence[float],
    ablation_loads: Sequence[float],
    cdf_rho: float,
) -> tuple[Path, ...]:
    result_root = result_root.expanduser().resolve(strict=True)
    imbalance_root = (
        result_root
        if imbalance_result_root is None
        else imbalance_result_root.expanduser().resolve(strict=True)
    )
    network_root = (
        result_root
        if network_result_root is None
        else network_result_root.expanduser().resolve(strict=True)
    )
    output_root = output_root.expanduser().resolve(strict=False)
    outputs: list[Path] = []
    source_cells: dict[str, Cell] = {}

    def cell(directory: Path, algorithm: str) -> Cell:
        key = os.fspath(directory.resolve(strict=True))
        if key not in source_cells:
            source_cells[key] = inspect_native(directory, algorithm, run_stage)
        elif source_cells[key].algorithm != algorithm:
            raise ExpReportError(f"one raw directory is assigned to two algorithms: {key}")
        return source_cells[key]

    exp5 = []
    boxes = []
    per_model = []
    for rho in loads:
        for algorithm in PUBLIC_LABELS:
            selected = cell(load_directory(result_root, rho, algorithm), algorithm)
            exp5.append(metric_row(selected, "rho", rho))
            boxes.append(box_row(selected, rho))
            for model_id in sorted({row["model_id"] for row in selected.requests}):
                model_rows = [row for row in selected.requests if row["model_id"] == model_id]
                model_latency = [_float(row, "e2e_ms") for row in model_rows]
                per_model.append(
                    {
                        "rho": rho,
                        "algorithm": PUBLIC_LABELS[algorithm],
                        "model_id": model_id,
                        "requests": len(model_rows),
                        "ddl_attainment_pct": 100.0 * sum(_bool(row, "within_slo") for row in model_rows) / len(model_rows),
                        "mean_ms": statistics.fmean(model_latency),
                        "p95_ms": percentile(model_latency, 0.95),
                        "evidence_type": DIRECT_EVIDENCE,
                        "cell_id": selected.cell_id,
                    }
                )
    outputs.append(_write_csv(output_root / "exp5_load_metrics.csv", exp5))
    outputs.append(_write_csv(output_root / "exp5_latency_boxes.csv", boxes))
    outputs.append(_write_csv(output_root / "exp5_per_model_metrics.csv", per_model))

    cdf = []
    for algorithm in PUBLIC_LABELS:
        cdf.extend(cdf_rows(cell(load_directory(result_root, cdf_rho, algorithm), algorithm), cdf_rho))
    outputs.append(_write_csv(output_root / "exp6_latency_cdf.csv", cdf))

    ablation = []
    for rho in ablation_loads:
        for name, (sharing, interference, label) in ABLATIONS.items():
            selected = (
                cell(load_directory(result_root, rho, "costm"), "costm")
                if name == "costm"
                else inspect_native(
                    result_root / "ablation" / _tier_name(rho) / name,
                    "costm",
                    run_stage,
                    expected_preset={
                        "g0i0": "ablation_l0_c0",
                        "g1i0": "ablation_l1_c0",
                        "g0i1": "ablation_l0_c1",
                    }[name],
                )
            )
            row = metric_row(selected, "rho", rho)
            row.update(
                {
                    "configuration": label,
                    "sharing_factor": sharing,
                    "interference_factor": interference,
                }
            )
            ablation.append(row)
    outputs.append(_write_csv(output_root / "exp6_ablation_load.csv", ablation))

    network = []
    for total_ms in network_ms:
        for algorithm in PUBLIC_LABELS:
            selected = cell(network_directory(network_root, total_ms, algorithm), algorithm)
            network.append(metric_row(selected, "network_total_ms", total_ms))
    outputs.append(_write_csv(output_root / "exp7_network_sensitivity.csv", network))

    imbalance = []
    for target_cv in ingress_cv:
        for algorithm in PUBLIC_LABELS:
            selected = cell(imbalance_directory(imbalance_root, target_cv, algorithm), algorithm)
            row = metric_row(selected, "target_ingress_cv", target_cv)
            row["realized_ingress_cv"] = selected.evidence["ingress_cv"]
            imbalance.append(row)
    outputs.append(_write_csv(output_root / "exp7_ingress_imbalance.csv", imbalance))

    canonical = {
        algorithm: cell(load_directory(result_root, DEFAULT_RHO, algorithm), algorithm)
        for algorithm in PUBLIC_LABELS
    }
    outputs.append(
        _write_csv(
            output_root / "exp8_gpu_utilization.csv",
            [utilization_row(canonical[algorithm]) for algorithm in PUBLIC_LABELS],
        )
    )
    degradation = [
        row
        for algorithm in PUBLIC_LABELS
        for row in degradation_rows(canonical[algorithm])
    ]
    outputs.append(_write_csv(output_root / "exp8_same_quota_degradation.csv", degradation))
    macro = []
    for algorithm in ALGORITHM_ORDER:
        values = [float(row["service_deviation_pct"]) for row in degradation if row["algorithm"] == algorithm]
        macro.append(
            {
                "rho": DEFAULT_RHO,
                "algorithm": algorithm,
                "models": len(values),
                "macro_mean_service_deviation_pct": statistics.fmean(values),
                "model_p25_service_deviation_pct": percentile(values, 0.25),
                "model_p75_service_deviation_pct": percentile(values, 0.75),
                "evidence_type": DIRECT_EVIDENCE,
            }
        )
    outputs.append(_write_csv(output_root / "exp8_same_quota_degradation_macro.csv", macro))

    canonical_ids = {
        algorithm: canonical[algorithm].cell_id for algorithm in PUBLIC_LABELS
    }
    manifest = {
        "schema_version": 1,
        "kind": "costm_edge_exp5_exp8_direct_native_preview",
        "run_stage": run_stage,
        "publication_status": "pilot preview; not final publication evidence" if run_stage == "pilot" else "preliminary",
        "algorithms": list(ALGORITHM_ORDER),
        "coordinates": {
            "loads": list(loads),
            "network_total_ms": list(network_ms),
            "ingress_cv": list(ingress_cv),
            "ablation_loads": list(ablation_loads),
            "cdf_rho": cdf_rho,
        },
        "canonical_cell_ids": canonical_ids,
        "raw_cells": [
            {
                "algorithm": selected.algorithm,
                "cell_id": selected.cell_id,
                "result_directory": os.fspath(selected.directory),
            }
            for selected in sorted(source_cells.values(), key=lambda item: os.fspath(item.directory))
        ],
        "tables": {
            path.name: {"path": path.name, "sha256": _sha256(path)} for path in outputs
        },
    }
    outputs.append(_write_json(output_root / "experiment_manifest.json", manifest))
    return tuple(outputs)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", required=True, type=Path)
    parser.add_argument("--network-result-root", type=Path)
    parser.add_argument("--imbalance-result-root", type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--run-stage", choices=("pilot", "preliminary"), default="pilot")
    parser.add_argument("--loads", type=_parse_floats, default=(0.05, 0.4, 0.6, 1.0))
    parser.add_argument("--network-ms", type=_parse_floats, default=(1.0, 5.0, 10.0))
    parser.add_argument("--ingress-cv", type=_parse_floats, default=(0.0, 0.5, 1.0))
    parser.add_argument("--ablation-loads", type=_parse_floats, default=(0.05, 0.4, 0.6, 1.0))
    parser.add_argument("--cdf-rho", type=float, default=0.4)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        for path in build_report(
            result_root=args.result_root,
            network_result_root=args.network_result_root,
            imbalance_result_root=args.imbalance_result_root,
            output_root=args.output_root,
            run_stage=args.run_stage,
            loads=args.loads,
            network_ms=args.network_ms,
            ingress_cv=args.ingress_cv,
            ablation_loads=args.ablation_loads,
            cdf_rho=args.cdf_rho,
        ):
            print(path)
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
