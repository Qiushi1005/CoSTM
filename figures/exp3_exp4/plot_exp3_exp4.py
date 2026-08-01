#!/usr/bin/env python3
"""Render EXP3 and EXP4 from the unified aggregate plotting data."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Mapping, Sequence


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "exp1_exp8_metrics.json"
EXP3_PREFIX = HERE / "EXP3_v100_batch_scaling"
EXP4_PREFIX = HERE / "EXP4_hp_speedup_mean_p95"

BATCHES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64)
BATCH_TICKS = (1, 4, 8, 16, 32, 48, 64)
MODEL_LABELS = ("MV2", "R101", "BERT", "D121", "R50")

# =============================================================================
# USER-EDITABLE FIGURE STYLE
# =============================================================================

FONT_FAMILY = "sans-serif"
FONT_SANS_SERIF = ("DejaVu Sans",)
BASE_FONT_SIZE = 11
AXIS_LABEL_FONT_SIZE = 12
TICK_LABEL_FONT_SIZE = 12
PANEL_TITLE_FONT_SIZE = 13
LEGEND_FONT_SIZE = 11
HEATMAP_VALUE_FONT_SIZE = 12

FIGURE_SIZE = (8.5, 3.5)
# EXP3(b) line rendering: "fit" for regressions, "connect" for measured points.
BATCH_LINE_MODE = "fit"
# EXP3(b) legend: "split" separates measured points and fitted curves;
# "combined" preserves one line+marker entry per metric.
BATCH_LEGEND_MODE = "split"
PANEL_TITLE_Y = -0.17
OUTPUT_EDGE_PADDING_INCHES = 0.08
SUBPLOT_LEFT = 0.075
SUBPLOT_RIGHT = 0.94
SUBPLOT_BOTTOM = 0.20
SUBPLOT_TOP = 0.97
SUBPLOT_WSPACE = 0.22

# Distance between axis labels and their axes, in points.
X_LABEL_PADDING = 1
Y_LABEL_PADDING = 2

# EXP3(a) bar geometry, in x-axis units. BAR_INNER_GAP controls the
# adjustable gap between the two bars; 0 makes them touch.
BAR_GROUP_WIDTH = 0.72
BAR_INNER_GAP = 0.08
MEASURED_COLOR = "#F7AA58"
PREDICTED_COLOR = "#5184B2"
LATENCY_COLOR = "#F7AA58"
THROUGHPUT_COLOR = "#5184B2"
BATCH_LATENCY_LEGEND_LABEL = "latency"
BATCH_THROUGHPUT_LEGEND_LABEL = "throughput"
BATCH_MEASURED_LEGEND_SUFFIX = "Measured"
BATCH_FITTED_LEGEND_SUFFIX = "Fitted"
BATCH_LATENCY_MARKER = "o"
BATCH_THROUGHPUT_MARKER = "d"
BATCH_MARKER_SIZE = 31
HEATMAP_CMAP = "RdYlGn"


class PlotDataError(ValueError):
    """Raised when experiment evidence violates the plotting contract."""


def _read_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise PlotDataError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise PlotDataError(f"JSON must contain an object: {path}")
    return value


def validate_plot_data(data: Mapping[str, object]) -> None:
    if data.get("schema_version") != 1:
        raise PlotDataError("unsupported unified plotting-data schema")
    experiments = data.get("experiments")
    exp3 = experiments.get("exp3") if isinstance(experiments, dict) else None
    exp4 = experiments.get("exp4") if isinstance(experiments, dict) else None
    if not isinstance(exp3, dict) or not isinstance(exp4, dict):
        raise PlotDataError("aggregate data is missing EXP3 or EXP4")
    rows = exp3.get("batch_scaling")
    if not isinstance(rows, list) or [row.get("batch") for row in rows] != list(BATCHES):
        raise PlotDataError("EXP3 batch order is invalid")


def _figure_data(data: Mapping[str, object]) -> dict[str, object]:
    experiments = data["experiments"]  # type: ignore[index]
    exp3 = experiments["exp3"]
    exp4 = experiments["exp4"]
    return {
        "exp3": {
            "panel_a": {"rows": exp3["r50_prediction"]},
            "panel_b": {"rows": exp3["batch_scaling"]},
        },
        "exp4": exp4,
    }


def _configure_matplotlib() -> tuple[object, object, object]:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/costm-exp3-exp4-matplotlib")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.sans-serif": list(FONT_SANS_SERIF),
            "font.size": BASE_FONT_SIZE,
            "axes.labelsize": AXIS_LABEL_FONT_SIZE,
            "xtick.labelsize": TICK_LABEL_FONT_SIZE,
            "ytick.labelsize": TICK_LABEL_FONT_SIZE,
            "legend.fontsize": LEGEND_FONT_SIZE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return matplotlib, plt, np


def _panel_title(axis: object, text: str) -> None:
    axis.text(
        0.5,
        PANEL_TITLE_Y,
        text,
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=PANEL_TITLE_FONT_SIZE,
    )


def _save(figure: object, prefix: Path, dpi: int) -> list[Path]:
    outputs = [prefix.with_suffix(".pdf"), prefix.with_suffix(".png")]
    figure.savefig(outputs[0], bbox_inches="tight", pad_inches=OUTPUT_EDGE_PADDING_INCHES)
    figure.savefig(
        outputs[1],
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=OUTPUT_EDGE_PADDING_INCHES,
    )
    return outputs


def plot_exp3(
    data: Mapping[str, object],
    dpi: int,
    batch_line_mode: str,
    batch_legend_mode: str,
    output_prefix: Path = EXP3_PREFIX,
) -> list[Path]:
    _, plt, np = _configure_matplotlib()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    exp3 = data["exp3"]
    r50_rows = exp3["panel_a"]["rows"]
    batch_rows = exp3["panel_b"]["rows"]
    figure, (axis_a, axis_b) = plt.subplots(
        1,
        2,
        figsize=FIGURE_SIZE,
        gridspec_kw={"width_ratios": (1.02, 1.0)},
    )

    x = np.arange(len(r50_rows), dtype=float)
    if not 0.0 <= BAR_INNER_GAP < BAR_GROUP_WIDTH:
        raise PlotDataError(
            "BAR_INNER_GAP must be non-negative and smaller than BAR_GROUP_WIDTH"
        )
    bar_width = (BAR_GROUP_WIDTH - BAR_INNER_GAP) / 2.0
    bar_offset = (bar_width + BAR_INNER_GAP) / 2.0
    measured = [float(row["measured_mean_ms"]) for row in r50_rows]
    predicted = [float(row["predicted_ms"]) for row in r50_rows]
    axis_a.bar(
        x - bar_offset,
        measured,
        width=bar_width,
        color=MEASURED_COLOR,
        edgecolor="black",
        linewidth=0.75,
        zorder=3,
    )
    axis_a.bar(
        x + bar_offset,
        predicted,
        width=bar_width,
        color=PREDICTED_COLOR,
        edgecolor="black",
        linewidth=0.75,
        zorder=3,
    )
    axis_a.set_xticks(x, [str(row["tick_label"]) for row in r50_rows])
    axis_a.set_xlabel("SMs allocated to R50", labelpad=X_LABEL_PADDING)
    axis_a.set_ylabel("R50 mean latency (ms)", labelpad=Y_LABEL_PADDING)
    axis_a.set_ylim(0, max((*measured, *predicted)) * 1.1)
    axis_a.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.5, zorder=0)
    axis_a.set_axisbelow(True)
    legend_a = axis_a.legend(
        handles=(
            Patch(facecolor=MEASURED_COLOR, edgecolor="black", label="Measured Mean"),
            Patch(facecolor=PREDICTED_COLOR, edgecolor="black", label="CoSTM Prediction"),
        ),
        loc="upper right",
        ncol=1,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        handlelength=1.7,
        labelspacing=0.45,
        borderpad=0.45,
    )
    legend_a.get_frame().set_edgecolor("black")
    legend_a.get_frame().set_linewidth(0.8)
    _panel_title(axis_a, "(a) Latency prediction accuracy")

    batches = np.asarray([float(row["batch"]) for row in batch_rows])
    latency = np.asarray([float(row["mean_service_ms"]) for row in batch_rows])
    throughput = np.asarray([float(row["sample_throughput_s"]) for row in batch_rows])
    if batch_line_mode == "fit":
        from scipy.optimize import curve_fit

        line_batches = np.linspace(float(batches[0]), float(batches[-1]), 800)
        latency_coefficients = np.polyfit(batches, latency, deg=2)
        line_latency = np.polyval(latency_coefficients, line_batches)

        def hill_saturation(
            values: object, asymptote: float, half_saturation: float, shape: float
        ) -> object:
            powered = values**shape
            return asymptote * powered / (half_saturation**shape + powered)

        throughput_parameters, _ = curve_fit(
            hill_saturation,
            batches,
            throughput,
            p0=(400.0, 2.0, 1.5),
            bounds=((300.0, 0.01, 0.1), (600.0, 100.0, 5.0)),
            maxfev=20_000,
        )
        line_throughput = hill_saturation(line_batches, *throughput_parameters)
    elif batch_line_mode == "connect":
        line_batches = batches
        line_latency = latency
        line_throughput = throughput
    else:
        raise PlotDataError(f"unsupported batch line mode: {batch_line_mode}")

    latency_line = axis_b.plot(
        line_batches,
        line_latency,
        color=LATENCY_COLOR,
        linewidth=2.0,
        zorder=2,
    )[0]
    axis_b.scatter(
        batches,
        latency,
        color=LATENCY_COLOR,
        marker=BATCH_LATENCY_MARKER,
        s=BATCH_MARKER_SIZE,
        edgecolor="#333333",
        linewidth=0.6,
        zorder=3,
    )
    throughput_axis = axis_b.twinx()
    throughput_line = throughput_axis.plot(
        line_batches,
        line_throughput,
        color=THROUGHPUT_COLOR,
        linewidth=2.0,
        zorder=2,
    )[0]
    throughput_axis.scatter(
        batches,
        throughput,
        color=THROUGHPUT_COLOR,
        marker=BATCH_THROUGHPUT_MARKER,
        s=BATCH_MARKER_SIZE,
        edgecolor="#333333",
        linewidth=0.6,
        zorder=3,
    )
    axis_b.set_xlim(0.0, 67.0)
    axis_b.set_xticks(BATCH_TICKS, [str(value) for value in BATCH_TICKS])
    axis_b.set_xlabel("Batch size", labelpad=X_LABEL_PADDING)
    axis_b.set_ylabel(
        "Mean latency (ms)",
        color="black",
        labelpad=Y_LABEL_PADDING,
    )
    throughput_axis.set_ylabel(
        "Throughput (samples/s)",
        color="black",
        labelpad=Y_LABEL_PADDING,
    )
    axis_b.set_ylim(0.0, 180.0)
    throughput_axis.set_ylim(100.0, 400.0)
    axis_b.tick_params(axis="y", colors="black")
    throughput_axis.tick_params(axis="y", colors="black")
    axis_b.grid(axis="both", linestyle="--", linewidth=0.7, alpha=0.45, zorder=0)
    axis_b.set_axisbelow(True)
    if batch_legend_mode == "split" and batch_line_mode == "fit":
        legend_handles = (
            Line2D(
                (0,),
                (0,),
                linestyle="None",
                marker=BATCH_LATENCY_MARKER,
                markersize=math.sqrt(BATCH_MARKER_SIZE),
                markerfacecolor=LATENCY_COLOR,
                markeredgecolor="#333333",
                markeredgewidth=0.6,
                label=(f"{BATCH_MEASURED_LEGEND_SUFFIX} "
                    f"{BATCH_LATENCY_LEGEND_LABEL}"
                ),
            ),
            Line2D(
                (0,),
                (0,),
                color=latency_line.get_color(),
                linewidth=latency_line.get_linewidth(),
                label=(f"{BATCH_FITTED_LEGEND_SUFFIX} "
                    f"{BATCH_LATENCY_LEGEND_LABEL}"
                ),
            ),
            Line2D(
                (0,),
                (0,),
                linestyle="None",
                marker=BATCH_THROUGHPUT_MARKER,
                markersize=math.sqrt(BATCH_MARKER_SIZE),
                markerfacecolor=THROUGHPUT_COLOR,
                markeredgecolor="#333333",
                markeredgewidth=0.6,
                label=(f"{BATCH_MEASURED_LEGEND_SUFFIX} "
                    f"{BATCH_THROUGHPUT_LEGEND_LABEL}"
                ),
            ),
            Line2D(
                (0,),
                (0,),
                color=throughput_line.get_color(),
                linewidth=throughput_line.get_linewidth(),
                label=(f"{BATCH_FITTED_LEGEND_SUFFIX} "
                    f"{BATCH_THROUGHPUT_LEGEND_LABEL}"
                ),
            ),
        )
        legend_columns = 1
        legend_font_size = LEGEND_FONT_SIZE - 1
    elif batch_legend_mode in {"split", "combined"}:
        legend_handles = (
            Line2D(
                (0,),
                (0,),
                color=latency_line.get_color(),
                linewidth=latency_line.get_linewidth(),
                marker=BATCH_LATENCY_MARKER,
                markersize=math.sqrt(BATCH_MARKER_SIZE),
                markerfacecolor=LATENCY_COLOR,
                markeredgecolor="#333333",
                markeredgewidth=0.6,
                label=BATCH_LATENCY_LEGEND_LABEL,
            ),
            Line2D(
                (0,),
                (0,),
                color=throughput_line.get_color(),
                linewidth=throughput_line.get_linewidth(),
                marker=BATCH_THROUGHPUT_MARKER,
                markersize=math.sqrt(BATCH_MARKER_SIZE),
                markerfacecolor=THROUGHPUT_COLOR,
                markeredgecolor="#333333",
                markeredgewidth=0.6,
                label=BATCH_THROUGHPUT_LEGEND_LABEL,
            ),
        )
        legend_columns = 1
        legend_font_size = LEGEND_FONT_SIZE
    else:
        raise PlotDataError(f"unsupported batch legend mode: {batch_legend_mode}")
    legend_b = axis_b.legend(
        handles=legend_handles,
        loc="lower right",
        ncol=legend_columns,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        fontsize=legend_font_size,
        borderpad=0.4,
        labelspacing=0.35,
        columnspacing=0.8,
        handlelength=1.6,
    )
    legend_b.get_frame().set_edgecolor("black")
    legend_b.get_frame().set_linewidth(0.8)
    _panel_title(axis_b, "(b) Latency and throughput under batchsize")

    figure.subplots_adjust(
        left=SUBPLOT_LEFT,
        right=SUBPLOT_RIGHT,
        bottom=SUBPLOT_BOTTOM,
        top=SUBPLOT_TOP,
        wspace=SUBPLOT_WSPACE,
    )
    outputs = _save(figure, output_prefix, dpi)
    plt.close(figure)
    return outputs


def _draw_heatmap(
    *,
    axis: object,
    matrix: object,
    labels: Sequence[str],
    norm: object,
    matplotlib: object,
    np: object,
) -> object:
    image = axis.imshow(
        matrix,
        cmap=HEATMAP_CMAP,
        norm=norm,
        interpolation="nearest",
        aspect="auto",
    )
    axis.set_xticks(np.arange(len(labels)), labels)
    axis.set_yticks(np.arange(len(labels)), labels)
    axis.set_xlabel("Selected High-priority Model")
    axis.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    axis.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    axis.tick_params(which="minor", bottom=False, left=False)
    colormap = matplotlib.colormaps[HEATMAP_CMAP]
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = float(matrix[row_index, column_index])
            red, green, blue, _ = colormap(norm(value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            axis.text(
                column_index,
                row_index,
                f"{value:.2f}x",
                ha="center",
                va="center",
                color="black" if luminance > 0.52 else "white",
                fontsize=HEATMAP_VALUE_FONT_SIZE,
            )
    return image


def plot_exp4(
    data: Mapping[str, object],
    dpi: int,
    output_prefix: Path = EXP4_PREFIX,
) -> list[Path]:
    matplotlib, plt, np = _configure_matplotlib()
    from matplotlib.colors import TwoSlopeNorm

    exp4 = data["exp4"]
    labels = tuple(str(value) for value in exp4["model_labels"])
    mean_speedup = np.asarray(exp4["mean_speedup"], dtype=float)
    p95_speedup = np.asarray(exp4["p95_speedup"], dtype=float)
    matrix_min = min(float(mean_speedup.min()), float(p95_speedup.min()), 1.0)
    matrix_max = max(float(mean_speedup.max()), float(p95_speedup.max()), 1.0)
    norm = TwoSlopeNorm(vmin=matrix_min, vcenter=1.0, vmax=matrix_max)

    figure, (axis_a, axis_b) = plt.subplots(1, 2, figsize=FIGURE_SIZE)
    image = _draw_heatmap(
        axis=axis_a,
        matrix=mean_speedup,
        labels=labels,
        norm=norm,
        matplotlib=matplotlib,
        np=np,
    )
    _draw_heatmap(
        axis=axis_b,
        matrix=p95_speedup,
        labels=labels,
        norm=norm,
        matplotlib=matplotlib,
        np=np,
    )
    axis_a.set_ylabel("Observed Model", labelpad=Y_LABEL_PADDING)
    _panel_title(axis_a, "(a) Mean latency speedup")
    _panel_title(axis_b, "(b) P95 latency speedup")

    figure.subplots_adjust(
        left=0.075,
        right=0.88,
        bottom=SUBPLOT_BOTTOM,
        top=SUBPLOT_TOP,
        wspace=0.22,
    )
    colorbar_axis = figure.add_axes((0.905, 0.25, 0.022, 0.68))
    colorbar = figure.colorbar(image, cax=colorbar_axis)
    colorbar.set_label(
        "Interference Speedup (x)",
        fontsize=AXIS_LABEL_FONT_SIZE,
        labelpad=Y_LABEL_PADDING,
    )
    colorbar.ax.tick_params(labelsize=TICK_LABEL_FONT_SIZE)
    outputs = _save(figure, output_prefix, dpi)
    plt.close(figure)
    return outputs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="unified EXP1-EXP8 aggregate JSON",
    )
    parser.add_argument("--dpi", type=int, default=450)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=HERE,
        help="directory for generated EXP3/EXP4 PDF and PNG files",
    )
    parser.add_argument(
        "--batch-line-mode",
        choices=("fit", "connect"),
        default=BATCH_LINE_MODE,
        help="render EXP3(b) with regression fits or connected measurements",
    )
    parser.add_argument(
        "--batch-legend-mode",
        choices=("split", "combined"),
        default=BATCH_LEGEND_MODE,
        help="split fitted lines from measured points or combine each metric",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dpi <= 0:
        raise PlotDataError("--dpi must be positive")
    data_path = args.data.expanduser().resolve(strict=True)
    unified_data = _read_json(data_path)
    validate_plot_data(unified_data)
    data = _figure_data(unified_data)
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    outputs = [
        *plot_exp3(
            data,
            args.dpi,
            args.batch_line_mode,
            args.batch_legend_mode,
            output_root / EXP3_PREFIX.name,
        ),
        *plot_exp4(data, args.dpi, output_root / EXP4_PREFIX.name),
    ]
    print(f"batch line mode: {args.batch_line_mode}")
    print(f"batch legend mode: {args.batch_legend_mode}")
    print(f"data: {data_path}")
    print("\n".join(f"figure: {path.resolve()}" for path in outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
