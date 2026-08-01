#!/usr/bin/env python3
"""Aggregate and plot the cooperative edge baseline and 2x2 experiment."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from typing import Mapping, Sequence


COSTM_ROOT = Path(__file__).resolve().parents[1]
if os.fspath(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(COSTM_ROOT))

from costm.edge.presets import NATIVE_HIL_SUPPORT  # noqa: E402


MAIN_ORDER = (
    "costm",
    "inss_adapted",
    "jellyfish_adapted",
    "jsas_mtmgs_adapted",
)
ABLATION_ORDER = (
    "ablation_l0_c0",
    "ablation_l1_c0",
    "ablation_l0_c1",
    "costm",
)
LABELS = {
    "costm": "CoSTM",
    "inss_adapted": "InSS-adapted",
    "jellyfish_adapted": "Jellyfish-adapted",
    "jsas_mtmgs_adapted": "JSAS+MPS",
    "ablation_l0_c0": "L0 C0",
    "ablation_l1_c0": "L1 C0",
    "ablation_l0_c1": "L0 C1",
}
SUMMARY_FIELDS = (
    "preset",
    "label",
    "rho",
    "offered",
    "completed",
    "slo_attainment_pct",
    "slo_goodput_rps",
    "mean_ms",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "throughput_rps",
    "offload_rate_pct",
    "model_slo_fairness",
    "mean_gpu_utilization_pct",
    "mean_batch_fill_pct",
    "prediction_mae_ms",
    "simulation_wall_time_s",
)
HIL_RHO = 0.8
HIL_ORDER = (
    "costm",
    "inss_adapted",
    "jellyfish_adapted",
    "jsas_mtmgs_adapted",
    "ablation_l0_c0",
    "ablation_l1_c0",
    "ablation_l0_c1",
)
HIL_FIELDS = (
    "preset",
    "label",
    "rho",
    "native_support",
    "native_runtime_mapping",
    "support_reason",
    "offered",
    "completed",
    "sim_slo_attainment_pct",
    "native_slo_attainment_pct",
    "native_minus_sim_slo_pp",
    "sim_mean_ms",
    "native_mean_ms",
    "sim_p50_ms",
    "native_p50_ms",
    "sim_p95_ms",
    "native_p95_ms",
    "sim_p99_ms",
    "native_p99_ms",
    "native_batches",
    "native_batch_service_mean_ms",
    "native_batch_service_p95_ms",
    "native_batch_service_p99_ms",
    "identity_validation_passed",
)


class EdgeReportError(RuntimeError):
    """Raised when an experiment suite is incomplete or incomparable."""


def _json(path: Path) -> Mapping[str, object]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise EdgeReportError(f"invalid JSON {path}: {error}") from error
    if not isinstance(document, Mapping):
        raise EdgeReportError(f"JSON root must be an object: {path}")
    return document


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EdgeReportError(f"{field} must be numeric")
    selected = float(value)
    if not math.isfinite(selected):
        raise EdgeReportError(f"{field} must be finite")
    return selected


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _summary_row(preset: str, rho: float, summary: Mapping[str, object]) -> dict[str, object]:
    overall = summary["overall"]
    latency = overall["latency"]
    resource = summary["resource"]
    batching = summary["batching"]
    return {
        "preset": preset,
        "label": LABELS[preset],
        "rho": rho,
        "offered": overall["offered"],
        "completed": overall["completed"],
        "slo_attainment_pct": 100.0 * _number(
            overall["offered_slo_attainment"], "offered_slo_attainment"
        ),
        "slo_goodput_rps": overall["slo_goodput_rps"],
        "mean_ms": latency["mean_ms"],
        "p50_ms": latency["p50_ms"],
        "p95_ms": latency["p95_ms"],
        "p99_ms": latency["p99_ms"],
        "throughput_rps": overall["throughput_rps"],
        "offload_rate_pct": 100.0 * _number(overall["offload_rate"], "offload_rate"),
        "model_slo_fairness": summary["model_slo_fairness"],
        "mean_gpu_utilization_pct": 100.0
        * _number(resource["utilization"]["mean"], "utilization.mean"),
        "mean_batch_fill_pct": 100.0
        * _number(batching["mean_fill_ratio"], "mean_fill_ratio"),
        "prediction_mae_ms": overall["prediction_mae_ms"],
        "simulation_wall_time_s": summary["simulation_wall_time_seconds"],
    }


def _cell_map(rows: Sequence[Mapping[str, object]], field: str, rho: float) -> dict[str, float]:
    selected = {
        str(row["preset"]): _number(row[field], field)
        for row in rows
        if math.isclose(_number(row["rho"], "rho"), rho)
        and str(row["preset"]) in ABLATION_ORDER
    }
    if set(selected) != set(ABLATION_ORDER):
        raise EdgeReportError(f"2x2 cell is incomplete at rho={rho}: {sorted(selected)}")
    return selected


def _effect_rows(rows: Sequence[Mapping[str, object]], tiers: Sequence[float]):
    result = []
    for rho in tiers:
        for field in ("slo_attainment_pct", "mean_ms", "p95_ms", "p99_ms"):
            values = _cell_map(rows, field, rho)
            y00 = values["ablation_l0_c0"]
            y10 = values["ablation_l1_c0"]
            y01 = values["ablation_l0_c1"]
            y11 = values["costm"]
            result.append(
                {
                    "rho": rho,
                    "metric": field,
                    "y00": y00,
                    "y10": y10,
                    "y01": y01,
                    "y11": y11,
                    "local_main_effect": ((y10 - y00) + (y11 - y01)) / 2.0,
                    "cooperative_main_effect": ((y01 - y00) + (y11 - y10)) / 2.0,
                    "interaction": y11 - y10 - y01 + y00,
                }
            )
    return result


def _hil_row(
    preset: str, rho: float, metrics: Mapping[str, object]
) -> dict[str, object]:
    if metrics.get("kind") != "costm_edge_hardware_in_the_loop_metrics":
        raise EdgeReportError(f"native replay identity differs for {preset}")
    support = NATIVE_HIL_SUPPORT[preset]
    overall = metrics["overall"]
    native_latency = overall["latency"]
    simulator = metrics["simulator_reference"]
    sim_latency = simulator["latency"]
    native_batches = metrics["native_batches"]
    native_service = native_batches["service_latency"]
    validation = metrics["validation"]
    validation_passed = all(
        validation.get(field) is True
        for field in (
            "all_native_batches_completed",
            "all_workers",
            "batch_item_counts_match",
            "exact_batch_identity",
            "exact_request_identity",
        )
    )
    sim_slo = 100.0 * _number(
        simulator["offered_slo_attainment"], "simulator offered_slo_attainment"
    )
    native_slo = 100.0 * _number(
        overall["offered_slo_attainment"], "native offered_slo_attainment"
    )
    return {
        "preset": preset,
        "label": LABELS[preset],
        "rho": rho,
        "native_support": support.status,
        "native_runtime_mapping": support.runtime_mapping,
        "support_reason": support.reason,
        "offered": overall["offered"],
        "completed": overall["completed"],
        "sim_slo_attainment_pct": sim_slo,
        "native_slo_attainment_pct": native_slo,
        "native_minus_sim_slo_pp": native_slo - sim_slo,
        "sim_mean_ms": sim_latency["mean_ms"],
        "native_mean_ms": native_latency["mean_ms"],
        "sim_p50_ms": sim_latency["p50_ms"],
        "native_p50_ms": native_latency["p50_ms"],
        "sim_p95_ms": sim_latency["p95_ms"],
        "native_p95_ms": native_latency["p95_ms"],
        "sim_p99_ms": sim_latency["p99_ms"],
        "native_p99_ms": native_latency["p99_ms"],
        "native_batches": native_batches["offered"],
        "native_batch_service_mean_ms": native_service["mean_ms"],
        "native_batch_service_p95_ms": native_service["p95_ms"],
        "native_batch_service_p99_ms": native_service["p99_ms"],
        "identity_validation_passed": validation_passed,
    }


def _hil_rows(root: Path, rho: float) -> list[dict[str, object]]:
    replay_root = root / f"hil_rho_{rho:.3f}".replace(".", "p")
    return [
        _hil_row(
            preset,
            rho,
            _json(
                (
                    replay_root
                    / preset
                    / "native_replay_metrics.json"
                ).resolve(strict=True)
            ),
        )
        for preset in HIL_ORDER
    ]


def _plot(rows: Sequence[Mapping[str, object]], output: Path) -> tuple[Path, Path]:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), sharey=True)
    styles = (
        ("#0072B2", "o", "-"),
        ("#D55E00", "s", "--"),
        ("#009E73", "^", "-."),
        ("#6A3D9A", "D", ":"),
    )
    for axis, order, title in (
        (axes[0], MAIN_ORDER, "(a) Cooperative baselines"),
        (axes[1], ABLATION_ORDER, "(b) 2x2 ablation"),
    ):
        for preset, (color, marker, linestyle) in zip(order, styles, strict=True):
            selected = sorted(
                (row for row in rows if row["preset"] == preset),
                key=lambda row: float(row["rho"]),
            )
            axis.plot(
                [float(row["rho"]) for row in selected],
                [float(row["slo_attainment_pct"]) for row in selected],
                label=LABELS[preset],
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1.6,
                markersize=4.3,
            )
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("Normalized offered load $\\rho$")
        axis.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
        axis.legend(frameon=False, fontsize=7.2)
    axes[0].set_ylabel("DDL attainment (%)")
    figure.tight_layout(pad=0.7, w_pad=1.1)
    pdf = output.with_suffix(".pdf")
    png = output.with_suffix(".png")
    pdf.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(pdf, bbox_inches="tight")
    figure.savefig(png, dpi=240, bbox_inches="tight")
    plt.close(figure)
    return pdf, png


def report(result_root: Path, output_root: Path) -> tuple[Path, ...]:
    root = result_root.expanduser().resolve(strict=True)
    manifest = _json((root / "suite_manifest.json").resolve(strict=True))
    if manifest.get("kind") != "costm_edge_baseline_2x2_suite":
        raise EdgeReportError("suite manifest identity differs")
    tiers = tuple(_number(value, "tier") for value in manifest["tiers"])
    rows = []
    summaries: dict[tuple[str, float], Mapping[str, object]] = {}
    for preset in set(MAIN_ORDER) | set(ABLATION_ORDER):
        for rho in tiers:
            summary = _json(
                (root / preset / f"rho_{rho:.3f}".replace(".", "p") / "summary.json").resolve(
                    strict=True
                )
            )
            summaries[(preset, rho)] = summary
            rows.append(_summary_row(preset, rho, summary))
    offered_by_tier = {
        rho: {int(row["offered"]) for row in rows if row["rho"] == rho}
        for rho in tiers
    }
    if any(len(values) != 1 for values in offered_by_tier.values()):
        raise EdgeReportError(f"offered counts differ across methods: {offered_by_tier}")
    output = output_root.expanduser().resolve(strict=False)
    main_path = output / "cooperative_baselines.csv"
    ablation_path = output / "ablation_2x2.csv"
    effect_path = output / "ablation_effects.csv"
    mechanism_path = output / "all_mechanism_metrics.csv"
    _write_csv(main_path, SUMMARY_FIELDS, [row for row in rows if row["preset"] in MAIN_ORDER])
    _write_csv(
        ablation_path,
        SUMMARY_FIELDS,
        [row for row in rows if row["preset"] in ABLATION_ORDER],
    )
    effects = _effect_rows(rows, tiers)
    _write_csv(
        effect_path,
        (
            "rho",
            "metric",
            "y00",
            "y10",
            "y01",
            "y11",
            "local_main_effect",
            "cooperative_main_effect",
            "interaction",
        ),
        effects,
    )
    _write_csv(mechanism_path, SUMMARY_FIELDS, rows)
    high = max(tiers)
    model_rows = []
    for preset in MAIN_ORDER:
        per_model = summaries[(preset, high)]["per_model"]
        for model_id, model in sorted(per_model.items()):
            latency = model["latency"]
            model_rows.append(
                {
                    "preset": preset,
                    "label": LABELS[preset],
                    "rho": high,
                    "model_id": model_id,
                    "offered": model["offered"],
                    "slo_attainment_pct": 100.0 * model["offered_slo_attainment"],
                    "mean_ms": latency["mean_ms"],
                    "p95_ms": latency["p95_ms"],
                    "p99_ms": latency["p99_ms"],
                }
            )
    per_model_path = output / "high_load_per_model.csv"
    _write_csv(
        per_model_path,
        (
            "preset",
            "label",
            "rho",
            "model_id",
            "offered",
            "slo_attainment_pct",
            "mean_ms",
            "p95_ms",
            "p99_ms",
        ),
        model_rows,
    )
    pdf, png = _plot(rows, output / "edge_baselines_2x2")
    outputs = [
        main_path,
        ablation_path,
        effect_path,
        mechanism_path,
        per_model_path,
        pdf,
        png,
    ]
    hil_root = root / f"hil_rho_{HIL_RHO:.3f}".replace(".", "p")
    if hil_root.is_dir():
        hil_rows = _hil_rows(root, HIL_RHO)
        diagnostic_path = output / "native_service_replay_rho_0p800.csv"
        supported_path = output / "native_hil_supported_rho_0p800.csv"
        _write_csv(diagnostic_path, HIL_FIELDS, hil_rows)
        _write_csv(
            supported_path,
            HIL_FIELDS,
            [
                row
                for row in hil_rows
                if row["native_support"] == "supported"
            ],
        )
        outputs.extend((diagnostic_path, supported_path))
    return tuple(outputs)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        for path in report(args.result_root, args.output_root):
            print(os.fspath(path))
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
