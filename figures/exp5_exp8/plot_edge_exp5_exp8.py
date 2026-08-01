#!/usr/bin/env python3
"""Render direct-native edge EXP5-EXP8 preview figures in the EXP1-EXP4 style."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Mapping, Sequence


_CACHE = Path("/tmp/costm-edge-exp5-exp8-matplotlib")
_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", os.fspath(_CACHE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402


ALGORITHMS = ("costm", "Jellyfish", "InSS-MEC", "JSAS-MEC")
DISPLAY_LABELS = {
    "costm": "CoSTM",
    "Jellyfish": "Jellyfish",
    "InSS-MEC": "InSS",
    "JSAS-MEC": "JSAS",
}
COLORS = {
    "costm": "#F7AA58",
    "Jellyfish": "#5184B2",
    "InSS-MEC": "#44935B",
    "JSAS-MEC": "#D18CB8",
}
MARKERS = {"costm": "o", "Jellyfish": "s", "InSS-MEC": "^", "JSAS-MEC": "D"}
HATCHES = {"costm": "", "Jellyfish": "", "InSS-MEC": "", "JSAS-MEC": ""}
ABLATION_ORDER = ("Neither", "GPU sharing only", "Interference only", "costm")
ABLATION_TICK_LABELS = ("Neither", "Sharing\nonly", "Scheduling\nonly", "CoSTM")

# =============================================================================
# USER-EDITABLE PER-FIGURE STYLES
# =============================================================================

@dataclass(frozen=True)
class FigureStyle:
    figure_size: tuple[float, float]
    base_font_size: float
    axis_label_font_size: float
    tick_label_font_size: float
    panel_title_font_size: float
    legend_font_size: float
    output_dpi: int
    panel_title_y: float
    panel_title_y_without_xlabel: float
    output_padding_inches: float
    subplot_left: float
    subplot_right: float
    subplot_bottom: float
    subplot_top: float
    subplot_wspace: float
    legend_y: float
    legend_columns: int
    legend_column_spacing: float
    x_label_padding: float
    y_label_padding: float
    category_tick_font_size: float
    category_tick_rotation: float
    grouped_bar_width: float
    grouped_bar_gap: float
    box_width: float
    box_gap: float
    line_width: float
    marker_size: float


# Each figure has a complete, independent style block. Edit one block without
# affecting the layout, fonts, spacing, legend, or output resolution of others.
EXP5_STYLE = FigureStyle(
    figure_size=(8, 4.6),
    base_font_size=11,
    axis_label_font_size=12,
    tick_label_font_size=12,
    panel_title_font_size=13,
    legend_font_size=11,
    output_dpi=450,
    panel_title_y=-0.2,
    panel_title_y_without_xlabel=-0.18,
    output_padding_inches=0.08,
    subplot_left=0.075,
    subplot_right=0.98,
    subplot_bottom=0.28,
    subplot_top=0.80,
    subplot_wspace=0.18,
    legend_y=0.885,
    legend_columns=4,
    legend_column_spacing=1.3,
    x_label_padding=1,
    y_label_padding=2,
    category_tick_font_size=12,
    category_tick_rotation=0,
    grouped_bar_width=0.18,
    grouped_bar_gap=0.012,
    box_width=0.2,
    box_gap=0.012,
    line_width=1.8,
    marker_size=5.5,
)

EXP6_STYLE = FigureStyle(
    figure_size=(9, 3.5),
    base_font_size=11,
    axis_label_font_size=12,
    tick_label_font_size=12,
    panel_title_font_size=12,
    legend_font_size=10,
    output_dpi=450,
    panel_title_y=-0.2,
    panel_title_y_without_xlabel=-0.18,
    output_padding_inches=0.08,
    subplot_left=0.075,
    subplot_right=0.94,
    subplot_bottom=0.26,
    subplot_top=0.97,
    subplot_wspace=0.52,
    legend_y=0.995,
    legend_columns=4,
    legend_column_spacing=1.0,
    x_label_padding=1,
    y_label_padding=-2,
    category_tick_font_size=10,
    category_tick_rotation=0,
    grouped_bar_width=0.32,
    grouped_bar_gap=0.08,
    box_width=0.16,
    box_gap=0.012,
    line_width=1.8,
    marker_size=5.5,
)

EXP7_STYLE = FigureStyle(
    figure_size=(8, 4.6),
    base_font_size=11,
    axis_label_font_size=12,
    tick_label_font_size=12,
    panel_title_font_size=13,
    legend_font_size=11,
    output_dpi=450,
    panel_title_y=-0.19,
    panel_title_y_without_xlabel=-0.18,
    output_padding_inches=0.08,
    subplot_left=0.075,
    subplot_right=0.985,
    subplot_bottom=0.28,
    subplot_top=0.80,
    subplot_wspace=0.18,
    legend_y=0.885,
    legend_columns=4,
    legend_column_spacing=1.3,
    x_label_padding=1,
    y_label_padding=2,
    category_tick_font_size=12,
    category_tick_rotation=0,
    grouped_bar_width=0.18,
    grouped_bar_gap=0.012,
    box_width=0.16,
    box_gap=0.012,
    line_width=1.8,
    marker_size=5.5,
)

EXP8_STYLE = FigureStyle(
    figure_size=(8.5, 3.8),
    base_font_size=11,
    axis_label_font_size=12,
    tick_label_font_size=12,
    panel_title_font_size=13,
    legend_font_size=10,
    output_dpi=450,
    panel_title_y=-0.15,
    panel_title_y_without_xlabel=-0.115,
    output_padding_inches=0.08,
    subplot_left=0.075,
    subplot_right=0.985,
    subplot_bottom=0.25,
    subplot_top=0.97,
    subplot_wspace=0.2,
    legend_y=0.995,
    legend_columns=2,
    legend_column_spacing=1.0,
    x_label_padding=1,
    y_label_padding=1,
    category_tick_font_size=12,
    category_tick_rotation=10,
    grouped_bar_width=0.32,
    grouped_bar_gap=0.08,
    box_width=0.16,
    box_gap=0.012,
    line_width=1.8,
    marker_size=5.5,
)

HERE = Path(__file__).resolve().parent
DEFAULT_PLOT_DATA = HERE.parent / "exp1_exp8_metrics.json"


class PlotDataError(RuntimeError):
    """Raised when processed data violates the figure contract."""


def _coordinates(rows: Sequence[Mapping[str, object]], field: str) -> tuple[float, ...]:
    return tuple(sorted({float(row[field]) for row in rows}))


def _load_plot_data(path: Path) -> dict[str, object]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise PlotDataError(f"cannot read integrated plot data {path}: {error}") from error
    if not isinstance(data, dict):
        raise PlotDataError("integrated plot data must contain an object")
    validate_plot_data(data)
    return data


def validate_plot_data(data: Mapping[str, object]) -> None:
    experiments = data.get("experiments")
    if data.get("schema_version") != 1 or not isinstance(experiments, dict):
        raise PlotDataError("unsupported unified plotting-data schema")
    for name in ("exp5", "exp6", "exp7", "exp8"):
        if not isinstance(experiments.get(name), dict):
            raise PlotDataError(f"unified plotting data is missing {name.upper()}")
    exp5 = experiments["exp5"]
    if exp5.get("algorithm_order") != list(ALGORITHMS):
        raise PlotDataError("edge algorithm order differs")
    expected_lengths = (
        (exp5.get("slo_attainment"), 6, "EXP5 SLO"),
        (exp5.get("latency_box_stats"), 24, "EXP5 boxes"),
        (experiments["exp6"].get("offload_and_control"), 6, "EXP6 overhead"),
        (experiments["exp6"].get("ablation_rho_0_6"), 4, "EXP6 ablation"),
        (experiments["exp7"].get("network_sensitivity"), 5, "EXP7 network"),
        (experiments["exp7"].get("arrival_imbalance"), 5, "EXP7 imbalance"),
        (experiments["exp8"].get("gpu_sm_activity"), 4, "EXP8 utilization"),
        (experiments["exp8"].get("profile_tail_risk"), 4, "EXP8 risk"),
    )
    for rows, count, label in expected_lengths:
        if not isinstance(rows, list) or len(rows) != count:
            raise PlotDataError(f"{label} requires exactly {count} rows")


def _experiment(data: Mapping[str, object], name: str) -> Mapping[str, object]:
    return data["experiments"][name]  # type: ignore[index,return-value]


def _wide_to_long(
    rows: Sequence[Mapping[str, object]], coordinate: str, metric: str
) -> list[dict[str, object]]:
    return [
        {coordinate: row[coordinate], "algorithm": algorithm, metric: row[algorithm]}
        for row in rows
        for algorithm in ALGORITHMS
    ]


def _configure_style(style: FigureStyle) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": style.base_font_size,
            "axes.labelsize": style.axis_label_font_size,
            "xtick.labelsize": style.tick_label_font_size,
            "ytick.labelsize": style.tick_label_font_size,
            "legend.fontsize": style.legend_font_size,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "hatch.linewidth": 0.7,
        }
    )


def _style_axis(axis) -> None:
    axis.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.5)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)


def _panel_title(
    axis,
    value: str,
    style: FigureStyle,
    *,
    y: float | None = None,
) -> None:
    axis.text(
        0.5,
        style.panel_title_y if y is None else y,
        value,
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=style.panel_title_font_size,
    )


def _algorithm_handles() -> tuple[Patch, ...]:
    return tuple(
        Patch(
            facecolor=COLORS[name],
            edgecolor="black",
            linewidth=0.7,
            hatch=HATCHES[name],
            label=DISPLAY_LABELS[name],
        )
        for name in ALGORITHMS
    )


def _top_legend(figure, style: FigureStyle) -> None:
    legend = figure.legend(
        handles=_algorithm_handles(), loc="upper center", bbox_to_anchor=(0.5, style.legend_y),
        ncol=style.legend_columns, frameon=True, fancybox=False, framealpha=1.0,
        columnspacing=style.legend_column_spacing,
        handlelength=1.55, borderpad=0.35,
        fontsize=style.legend_font_size,
    )
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_linewidth(0.8)


def _finish(figure, style: FigureStyle) -> None:
    figure.subplots_adjust(
        left=style.subplot_left,
        right=style.subplot_right,
        bottom=style.subplot_bottom,
        top=style.subplot_top,
        wspace=style.subplot_wspace,
    )


def _save(
    figure,
    output: Path,
    style: FigureStyle,
    dpi_override: int | None,
) -> tuple[Path, Path]:
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf = output.with_suffix(".pdf")
    png = output.with_suffix(".png")
    figure.savefig(pdf, bbox_inches="tight", pad_inches=style.output_padding_inches)
    figure.savefig(
        png,
        dpi=style.output_dpi if dpi_override is None else dpi_override,
        bbox_inches="tight",
        pad_inches=style.output_padding_inches,
    )
    plt.close(figure)
    return pdf, png


def _grouped_bars(
    axis,
    rows,
    coordinate: str,
    value: str,
    style: FigureStyle,
    *,
    ylabel: str,
) -> tuple[float, ...]:
    coordinates = _coordinates(rows, coordinate)
    centers = np.arange(len(coordinates), dtype=float)
    width = style.grouped_bar_width
    step = width + style.grouped_bar_gap
    for index, algorithm in enumerate(ALGORITHMS):
        selected = {float(row[coordinate]): float(row[value]) for row in rows if row["algorithm"] == algorithm}
        if tuple(sorted(selected)) != coordinates:
            raise PlotDataError(f"coordinates differ for {algorithm}/{coordinate}")
        axis.bar(
            centers + (index - 1.5) * step,
            [selected[item] for item in coordinates],
            width=width,
            color=COLORS[algorithm],
            edgecolor="black",
            linewidth=0.7,
            hatch=HATCHES[algorithm],
        )
    axis.set_xticks(centers, tuple(f"{value:g}" for value in coordinates))
    axis.set_ylabel(ylabel, labelpad=style.y_label_padding)
    _style_axis(axis)
    return coordinates


def plot_exp5(
    data: Mapping[str, object], output: Path, dpi_override: int | None
) -> tuple[Path, Path]:
    style = EXP5_STYLE
    _configure_style(style)
    exp5 = _experiment(data, "exp5")
    metrics = _wide_to_long(exp5["slo_attainment"], "rho", "ddl_attainment_pct")
    boxes = exp5["latency_box_stats"]
    figure, axes = plt.subplots(1, 2, figsize=style.figure_size)
    loads = _grouped_bars(
        axes[0],
        metrics,
        "rho",
        "ddl_attainment_pct",
        style,
        ylabel="SLO attainment (%)",
    )
    axes[0].set_xlabel(
        "Normalized arival rate $\\rho$", labelpad=style.x_label_padding
    )

    centers = np.arange(len(loads), dtype=float)
    width = style.box_width
    step = width + style.box_gap
    for index, algorithm in enumerate(ALGORITHMS):
        selected = {float(row["rho"]): row for row in boxes if row["algorithm"] == algorithm}
        stats = [
            {
                "med": float(selected[rho]["median_ms"]),
                "q1": float(selected[rho]["q1_ms"]),
                "q3": float(selected[rho]["q3_ms"]),
                "whislo": float(selected[rho]["min_ms"]),
                "whishi": float(selected[rho]["max_ms"]),
                "fliers": [],
            }
            for rho in loads
        ]
        artists = axes[1].bxp(
            stats,
            positions=centers + (index - 1.5) * step,
            widths=width * 0.9,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
        )
        for patch in artists["boxes"]:
            patch.set(facecolor=COLORS[algorithm], edgecolor="black", linewidth=0.7, hatch=HATCHES[algorithm])
        for key in ("whiskers", "caps", "medians"):
            for artist in artists[key]:
                artist.set(color="black", linewidth=0.8)
    axes[1].set_xticks(centers, tuple(f"{value:g}" for value in loads))
    axes[1].set_xlabel(
        "Normalized arival rate $\\rho$", labelpad=style.x_label_padding
    )
    axes[1].set_ylabel("E2E latency (ms)", labelpad=style.y_label_padding)
    _style_axis(axes[1])
    _panel_title(axes[0], "(a) SLO attainment under increasing load", style)
    _panel_title(axes[1], "(b) Complete E2E latency distribution", style)
    _top_legend(figure, style)
    _finish(figure, style)
    return _save(figure, output / "exp5_load_slo_latency", style, dpi_override)


def plot_exp6(
    data: Mapping[str, object], output: Path, dpi_override: int | None
) -> tuple[Path, Path]:
    style = EXP6_STYLE
    _configure_style(style)
    exp6 = _experiment(data, "exp6")
    offload_rows = exp6["offload_and_control"]
    offload = _wide_to_long(offload_rows, "rho", "offload_pct")
    ablation = exp6["ablation_rho_0_6"]
    figure, axes = plt.subplots(1, 2, figsize=style.figure_size)
    loads = _grouped_bars(
        axes[0],
        offload,
        "rho",
        "offload_pct",
        style,
        ylabel="Offloaded requests (%)",
    )
    axes[0].set_xlabel("Normalized arrival rate $\\rho$", labelpad=style.x_label_padding)
    control_axis = axes[0].twinx()
    control = [float(row["costm_control_us"]) for row in offload_rows]
    control_line = control_axis.plot(
        np.arange(len(loads), dtype=float),
        control,
        color="#333333",
        marker="o",
        linewidth=style.line_width,
        markersize=style.marker_size,
        zorder=5,
    )[0]
    control_axis.set_ylabel("Control ($\\mu$s/request)", labelpad=1)
    control_axis.set_ylim(0, max(control) * 1.25)
    control_axis.grid(False)
    legend = axes[0].legend(
        handles=(*_algorithm_handles(), control_line),
        labels=(*[DISPLAY_LABELS[name] for name in ALGORITHMS], "CoSTM control"),
        loc="upper left",
        ncol=2,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        fontsize=style.legend_font_size,
    )
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_linewidth(0.8)

    selected = {row["configuration"]: row for row in ablation}
    if set(selected) != set(ABLATION_ORDER):
        raise PlotDataError("rho=0.6 ablation configurations differ")
    centers = np.arange(len(ABLATION_ORDER), dtype=float)
    width = style.grouped_bar_width
    gap = style.grouped_bar_gap
    offset = (width + gap) / 2.0
    slo = [float(selected[name]["ddl_attainment_pct"]) for name in ABLATION_ORDER]
    latency = [float(selected[name]["mean_ms"]) for name in ABLATION_ORDER]
    slo_bars = axes[1].bar(
        centers - offset,
        slo,
        width=width,
        color=COLORS["costm"],
        edgecolor="black",
        linewidth=0.75,
        label="SLO attainment",
        zorder=3,
    )
    latency_axis = axes[1].twinx()
    latency_bars = latency_axis.bar(
        centers + offset,
        latency,
        width=width,
        color=COLORS["Jellyfish"],
        edgecolor="black",
        linewidth=0.75,
        label="Mean E2E latency",
        zorder=3,
    )
    axes[1].set_xticks(centers, ABLATION_TICK_LABELS)
    axes[1].tick_params(axis="x", labelsize=style.category_tick_font_size)
    axes[1].set_ylabel("SLO attainment (%)", labelpad=1)
    latency_axis.set_ylabel("Mean E2E latency (ms)", labelpad=style.y_label_padding)
    axes[1].set_ylim(0.0, 100)
    latency_axis.set_ylim(0.0, max(latency) * 1.35)
    _style_axis(axes[1])
    latency_axis.grid(False)
    for spine in latency_axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
    exp6_legend = axes[1].legend(
        handles=(slo_bars[0], latency_bars[0]),
        labels=("SLO attainment", "Mean E2E latency"),
        loc="upper right",
        ncol=1,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        fontsize=style.legend_font_size,
    )
    exp6_legend.get_frame().set_edgecolor("black")
    exp6_legend.get_frame().set_linewidth(0.8)
    _panel_title(axes[0], "(a) Offloading and control overhead", style)
    _panel_title(axes[1], "(b) Ablation experiment at $\\rho=0.6$", style)
    _finish(figure, style)
    return _save(figure, output / "exp6_offload_ablation", style, dpi_override)


def plot_exp7(
    data: Mapping[str, object], output: Path, dpi_override: int | None
) -> tuple[Path, Path]:
    style = EXP7_STYLE
    _configure_style(style)
    exp7 = _experiment(data, "exp7")
    network = _wide_to_long(
        exp7["network_sensitivity"], "network_total_ms", "ddl_attainment_pct"
    )
    imbalance = _wide_to_long(
        exp7["arrival_imbalance"], "target_ingress_cv", "ddl_attainment_pct"
    )
    figure, axes = plt.subplots(1, 2, figsize=style.figure_size)
    _grouped_bars(
        axes[0], network, "network_total_ms", "ddl_attainment_pct", style,
        ylabel="SLO attainment (%)",
    )
    _grouped_bars(
        axes[1], imbalance, "target_ingress_cv", "ddl_attainment_pct", style,
        ylabel="SLO attainment (%)",
    )
    axes[0].set_xlabel(
        "Network delay (ms)", labelpad=style.x_label_padding
    )
    axes[1].set_xlabel("Load imbalance factor CV", labelpad=style.x_label_padding)
    _panel_title(axes[0], "(a) Network-delay sensitivity", style)
    _panel_title(axes[1], "(b) Arrival-imbalance sensitivity", style)
    _top_legend(figure, style)
    _finish(figure, style)
    return _save(figure, output / "exp7_network_imbalance", style, dpi_override)


def plot_exp8(
    data: Mapping[str, object], output: Path, dpi_override: int | None
) -> tuple[Path, Path]:
    style = EXP8_STYLE
    _configure_style(style)
    exp8 = _experiment(data, "exp8")
    utilization = exp8["gpu_sm_activity"]
    risk = exp8["profile_tail_risk"]
    figure, axes = plt.subplots(1, 2, figsize=style.figure_size)
    centers = np.arange(len(ALGORITHMS), dtype=float)
    selected = {row["algorithm"]: row for row in utilization}
    values = np.asarray([float(selected[name]["mean_pct"]) for name in ALGORITHMS])
    lower = np.asarray([float(selected[name]["p25_pct"]) for name in ALGORITHMS])
    upper = np.asarray([float(selected[name]["p75_pct"]) for name in ALGORITHMS])
    axes[0].bar(
        centers,
        values,
        width=0.62,
        color=[COLORS[name] for name in ALGORITHMS],
        edgecolor="black",
        linewidth=0.75,
        hatch=[HATCHES[name] for name in ALGORITHMS],
        yerr=np.vstack((np.maximum(0, values - lower), np.maximum(0, upper - values))),
        capsize=3.0,
        error_kw={"elinewidth": 0.9, "capthick": 0.9},
        zorder=3,
    )
    axes[0].set_xticks(
        centers,
        ("CoSTM", "Jellyfish", "InSS", "JSAS"),
        # rotation=style.category_tick_rotation,
    )
    axes[0].tick_params(axis="x", labelsize=style.category_tick_font_size)
    axes[0].set_ylabel("GPU SM activity (%)", labelpad=style.y_label_padding)
    _style_axis(axes[0])

    risk_by_algorithm = {row["algorithm"]: row for row in risk}
    violation = np.asarray(
        [
            float(risk_by_algorithm[name]["models_above_p95_pct"])
            for name in ALGORITHMS
        ]
    )
    worst_excess = np.asarray(
        [
            float(risk_by_algorithm[name]["worst_p95_excess_pct"])
            for name in ALGORITHMS
        ]
    )
    width = style.grouped_bar_width
    offset = (width + style.grouped_bar_gap) / 2.0
    violation_bars = axes[1].bar(
        centers - offset,
        violation,
        width=width,
        color=COLORS["costm"],
        edgecolor="black",
        linewidth=0.75,
        label="Models above profile P95",
        zorder=3,
    )
    excess_axis = axes[1].twinx()
    excess_bars = excess_axis.bar(
        centers + offset,
        worst_excess,
        width=width,
        color=COLORS["Jellyfish"],
        edgecolor="black",
        linewidth=0.75,
        label="Worst P95 excess",
        zorder=3,
    )
    axes[1].set_xticks(
        centers,
        ("CoSTM", "Jellyfish", "InSS", "JSAS"),
        # rotation=style.category_tick_rotation,
    )
    axes[1].tick_params(axis="x", labelsize=style.category_tick_font_size)
    axes[1].set_ylabel("Models above profile P95 (%)", labelpad=style.y_label_padding)
    excess_axis.set_ylabel("Worst P95 excess (%)", labelpad=style.y_label_padding)
    axes[1].set_ylim(0.0, max(100.0, float(violation.max()) * 1.12))
    excess_axis.set_ylim(0.0, max(16.0, float(worst_excess.max()) * 1.12))
    _style_axis(axes[1])
    excess_axis.grid(False)
    for spine in excess_axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
    risk_legend = axes[1].legend(
        handles=(violation_bars[0], excess_bars[0]),
        labels=("Models above profile P95", "Worst P95 excess"),
        loc="upper left",
        ncol=1,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        fontsize=style.legend_font_size,
    )
    risk_legend.get_frame().set_edgecolor("black")
    risk_legend.get_frame().set_linewidth(0.8)
    _panel_title(
        axes[0],
        "(a) Measured GPU SM activity",
        style,
        y=style.panel_title_y_without_xlabel,
    )
    _panel_title(
        axes[1],
        "(b) Profile-tail interference risk",
        style,
        y=style.panel_title_y_without_xlabel,
    )
    _finish(figure, style)
    return _save(
        figure,
        output / "exp8_gpu_utilization_degradation",
        style,
        dpi_override,
    )


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_PLOT_DATA,
        help="unified EXP1-EXP8 aggregate JSON",
    )
    parser.add_argument("--output-root", type=Path, default=HERE)
    parser.add_argument(
        "--dpi",
        type=int,
        default=None,
        help="optional DPI override; otherwise each figure uses its own style block",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    try:
        if args.dpi is not None and args.dpi <= 0:
            raise PlotDataError("--dpi must be positive")
        plot_data_path = args.data.expanduser().resolve(strict=True)
        data = _load_plot_data(plot_data_path)
        output_root = args.output_root.expanduser().resolve(strict=False)
        outputs = (
            *plot_exp5(data, output_root, args.dpi),
            *plot_exp6(data, output_root, args.dpi),
            *plot_exp7(data, output_root, args.dpi),
            *plot_exp8(data, output_root, args.dpi),
        )
        print(f"plot data: {plot_data_path}")
        for path in outputs:
            print(path)
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
