#!/usr/bin/env python3
"""Plot the five-mechanism N=3/N=5/N=7 aggregate latency comparison."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Mapping, Sequence


HERE = Path(__file__).resolve().parent
COSTM_ROOT = HERE.parents[1]
DEFAULT_DATA = HERE.parent / "exp1_exp8_metrics.json"
DEFAULT_OUTPUT_PREFIX = HERE / "EXP1_five_baseline_latency"

MECHANISMS = (
    "CoSTM",
    "BLESS",
    "iGniter",
    "Orion",
    "MPS-limited",
)
MECHANISM_ALIASES = {
    "BLESS-inspired": "BLESS",
    "iGniter-inspired": "iGniter",
}
MECHANISM_LABELS = {
    "CoSTM": "CoSTM",
    "BLESS": "BLESS",
    "iGniter": "iGniter",
    "Orion": "Orion",
    "MPS-limited": "MPS",
}
COLORS = {
    "CoSTM": "#F7AA58",
    "BLESS": "#44935B",
    "iGniter": "#D18CB8",
    "Orion": "#5184B2",
    "MPS-limited": "#B72230",
}
HATCHES = {
    "CoSTM": "",
    "BLESS": "",
    "iGniter": "",
    "Orion": "",
    "MPS-limited": "",
}
MODEL_LABELS = {
    "resnet50": "R50",
    "resnet101": "R101",
    "mobilenet_v2": "MV2",
    "bert_base_qa": "BERT",
    "densenet121": "D121",
    "vgg16": "VGG16",
    "yolov5s": "YOLOv5s",
}
N3_MODEL_ORDER = ("resnet50", "resnet101", "mobilenet_v2")

# =============================================================================
# USER-EDITABLE FIGURE STYLE
# Edit the values in this block to tune fonts and layout without touching the
# plotting logic below.
# =============================================================================

# (2) FONT: increase/decrease these point values to resize figure text.
# draw.ipynb does not override Matplotlib's default typeface, so use DejaVu Sans.
FONT_FAMILY = "sans-serif"
FONT_SANS_SERIF = ("DejaVu Sans",)
BASE_FONT_SIZE = 14
AXIS_LABEL_FONT_SIZE = 15
TICK_LABEL_FONT_SIZE = 14
PANEL_TITLE_FONT_SIZE = 15
# Bottom (a)/(b) panel title weight: "normal", "semibold", or "bold".
PANEL_TITLE_FONT_WEIGHT = "normal"
LEGEND_FONT_SIZE = 14

# Figure geometry and grouped-element widths. Keep the full canvas at 10 x 5.
FIGURE_SIZE = (11, 5)
GROUP_WIDTH = 0.85
BAR_WIDTH_RATIO = 0.8
# (3) BOX WIDTH: keep below 1.0 to prevent overlap. 0.90 is wide but safe.
BOX_WIDTH_RATIO = 0.8

# (1) PANEL TITLES:
# - More negative PANEL_TITLE_Y moves titles farther below the x-axis labels.
# - OUTPUT_EDGE_PADDING_INCHES controls title-to-PDF/PNG-bottom whitespace.
PANEL_TITLE_Y = -0.18
OUTPUT_EDGE_PADDING_INCHES = 0.08

# (4) LEGEND: lower LEGEND_Y to move the framed legend closer to the axes.
# The legend frame is rectangular because fig.legend uses fancybox=False below.
LEGEND_Y = 0.99
LEGEND_FRAME_LINEWIDTH = 0.8

# (5) PANEL GAP: lower SUBPLOT_WSPACE to reduce horizontal panel spacing.
# SUBPLOT_BOTTOM reserves space for the panel titles placed below the axes.
# PANEL WIDTH: increase PANEL_HORIZONTAL_INSET to narrow both panels while
# keeping FIGURE_SIZE unchanged. Suggested: 0.00 original, 0.03 light, 0.05 strong.
PANEL_HORIZONTAL_INSET = 0.07
SUBPLOT_LEFT = 0.03 + PANEL_HORIZONTAL_INSET
SUBPLOT_RIGHT = 0.995 - PANEL_HORIZONTAL_INSET
SUBPLOT_BOTTOM = 0.25
SUBPLOT_TOP = 0.88
SUBPLOT_WSPACE = 0.2


class PlotDataError(ValueError):
    """Raised when aggregate plot data violates the contract."""


def _canonical_mechanism(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise PlotDataError("cached mechanism name is invalid")
    return MECHANISM_ALIASES.get(value, value)


def _ensure_plot_runtime() -> None:
    """Re-exec with the repository venv when the caller lacks Matplotlib."""

    try:
        import matplotlib  # noqa: F401
    except ModuleNotFoundError as error:
        candidate = COSTM_ROOT.parent / "venvs/costm/bin/python"
        if (
            error.name == "matplotlib"
            and candidate.is_file()
            and candidate.resolve() != Path(sys.executable).resolve()
            and os.environ.get("COSTM_PLOT_REEXEC") != "1"
        ):
            environment = dict(os.environ)
            environment["COSTM_PLOT_REEXEC"] = "1"
            os.execve(
                os.fspath(candidate),
                (os.fspath(candidate), os.fspath(Path(__file__).resolve()), *sys.argv[1:]),
                environment,
            )
        raise PlotDataError(
            "Matplotlib is unavailable; run with the CoSTM experiment environment"
        ) from error


def _load_object(path: Path, label: str) -> tuple[Path, dict[str, object]]:
    try:
        selected = path.expanduser().resolve(strict=True)
        document = json.loads(selected.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise PlotDataError(f"cannot read {label} {path}: {error}") from error
    if not isinstance(document, dict):
        raise PlotDataError(f"{label} must be a JSON object: {selected}")
    return selected, document


def _validate_cached_data(data: Mapping[str, object]) -> None:
    if data.get("schema_version") != 1:
        raise PlotDataError("unsupported unified plotting-data schema")
    experiments = data.get("experiments")
    exp1 = experiments.get("exp1") if isinstance(experiments, dict) else None
    if not isinstance(exp1, dict):
        raise PlotDataError("unified plotting data is missing EXP1")
    raw_order = exp1.get("mechanism_order")
    if not isinstance(raw_order, list) or tuple(raw_order) != MECHANISMS:
        raise PlotDataError("EXP1 mechanism order differs from the plotting contract")
    bars = exp1.get("model_latency_n3")
    boxes = exp1.get("latency_box_stats")
    if not isinstance(bars, list) or len(bars) != 15:
        raise PlotDataError("EXP1 requires 15 N=3 model summaries")
    if not isinstance(boxes, list) or len(boxes) != 15:
        raise PlotDataError("EXP1 requires 15 latency box summaries")


def _exp1(data: Mapping[str, object]) -> Mapping[str, object]:
    return data["experiments"]["exp1"]  # type: ignore[index,return-value]


def _bar_lookup(data: Mapping[str, object]) -> dict[tuple[str, str], Mapping[str, object]]:
    selected: dict[tuple[str, str], Mapping[str, object]] = {}
    for row in _exp1(data)["model_latency_n3"]:  # type: ignore[index]
        key = (str(row["model"]), _canonical_mechanism(row["mechanism"]))
        selected[key] = row
    expected = {(model, mechanism) for model in N3_MODEL_ORDER for mechanism in MECHANISMS}
    if set(selected) != expected:
        raise PlotDataError("cached data does not contain all N=3 model bars")
    return selected


def _box_lookup(data: Mapping[str, object]) -> dict[tuple[int, str], Mapping[str, object]]:
    selected = {}
    for row in _exp1(data)["latency_box_stats"]:  # type: ignore[index]
        key = (int(row["n"]), _canonical_mechanism(row["mechanism"]))
        if key in selected:
            raise PlotDataError(f"duplicate EXP1 box summary: {key}")
        selected[key] = row
    expected = {(n, mechanism) for n in (3, 5, 7) for mechanism in MECHANISMS}
    if set(selected) != expected:
        raise PlotDataError("EXP1 box summaries are incomplete")
    return selected


def plot(data: Mapping[str, object], output_prefix: Path, dpi: int) -> list[Path]:
    cache_dir = Path("/tmp/costm-five-baseline-matplotlib")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", os.fspath(cache_dir))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    _validate_cached_data(data)
    bars = _bar_lookup(data)
    boxes = _box_lookup(data)

    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.sans-serif": list(FONT_SANS_SERIF),
            "font.size": BASE_FONT_SIZE,
            "axes.labelsize": AXIS_LABEL_FONT_SIZE,
            "xtick.labelsize": TICK_LABEL_FONT_SIZE,
            "ytick.labelsize": TICK_LABEL_FONT_SIZE,
            "hatch.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, (axis_a, axis_b) = plt.subplots(
        1,
        2,
        figsize=FIGURE_SIZE,
        gridspec_kw={"width_ratios": (1.04, 1.0)},
    )
    bar_width = GROUP_WIDTH / len(MECHANISMS)

    model_x = np.arange(len(N3_MODEL_ORDER), dtype=float)
    for mechanism_index, mechanism in enumerate(MECHANISMS):
        centers = model_x + (
            mechanism_index - (len(MECHANISMS) - 1) / 2
        ) * bar_width
        rows = [bars[(model, mechanism)] for model in N3_MODEL_ORDER]
        values = [float(row["center_ms"]) for row in rows]
        errors = np.asarray(
            [
                [value - float(row["lower_ms"]) for value, row in zip(values, rows)],
                [float(row["upper_ms"]) - value for value, row in zip(values, rows)],
            ]
        )
        axis_a.bar(
            centers,
            values,
            width=bar_width * BAR_WIDTH_RATIO,
            color=COLORS[mechanism],
            edgecolor="black",
            linewidth=0.75,
            hatch=HATCHES[mechanism],
            yerr=errors,
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "capthick": 0.9, "ecolor": "black"},
            zorder=3,
        )
    axis_a.set_xticks(model_x, [MODEL_LABELS[model] for model in N3_MODEL_ORDER])
    axis_a.set_xlabel("Model")
    axis_a.set_ylabel("Latency (ms)")
    axis_a.text(
        0.5,
        PANEL_TITLE_Y,
        "(a) Per-model latency at N=3",
        transform=axis_a.transAxes,
        ha="center",
        va="top",
        fontsize=PANEL_TITLE_FONT_SIZE,
        fontweight=PANEL_TITLE_FONT_WEIGHT,
    )
    axis_a.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.5, zorder=0)
    axis_a.set_axisbelow(True)
    axis_a.set_xlim(-0.55, len(N3_MODEL_ORDER) - 0.45)
    axis_a.set_ylim(bottom=0)

    n_x = np.arange(3, dtype=float)
    box_width = bar_width * BOX_WIDTH_RATIO
    for mechanism_index, mechanism in enumerate(MECHANISMS):
        positions = n_x + (
            mechanism_index - (len(MECHANISMS) - 1) / 2
        ) * bar_width
        stats = [
            {
                "med": float(boxes[(n, mechanism)]["median_ms"]),
                "q1": float(boxes[(n, mechanism)]["q1_ms"]),
                "q3": float(boxes[(n, mechanism)]["q3_ms"]),
                "whislo": float(boxes[(n, mechanism)]["min_ms"]),
                "whishi": float(boxes[(n, mechanism)]["max_ms"]),
                "fliers": [],
            }
            for n in (3, 5, 7)
        ]
        result = axis_b.bxp(
            stats,
            positions=positions,
            widths=box_width,
            patch_artist=True,
            manage_ticks=False,
            boxprops={"linewidth": 0.75, "edgecolor": "black"},
            whiskerprops={"linewidth": 0.8, "color": "black"},
            capprops={"linewidth": 0.8, "color": "black"},
            medianprops={"linewidth": 1.1, "color": "black"},
            zorder=3,
        )
        for box in result["boxes"]:
            box.set_facecolor(COLORS[mechanism])
            box.set_hatch(HATCHES[mechanism])
    axis_b.set_xticks(n_x, ("3", "5", "7"))
    axis_b.set_xlabel("Number of Co-located Models(N)")
    axis_b.set_ylabel("Latency (ms)")
    axis_b.text(
        0.5,
        PANEL_TITLE_Y,
        "(b) Request latency distribution",
        transform=axis_b.transAxes,
        ha="center",
        va="top",
        fontsize=PANEL_TITLE_FONT_SIZE,
        fontweight=PANEL_TITLE_FONT_WEIGHT,
    )
    axis_b.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.5, zorder=0)
    axis_b.set_axisbelow(True)
    axis_b.set_xlim(-0.55, 2.55)
    axis_b.set_ylim(bottom=0)

    legend_handles = [
        Patch(
            facecolor=COLORS[mechanism],
            edgecolor="black",
            linewidth=0.75,
            hatch=HATCHES[mechanism],
            label=MECHANISM_LABELS[mechanism],
        )
        for mechanism in MECHANISMS
    ]
    legend = fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, LEGEND_Y),
        ncol=5,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        fontsize=LEGEND_FONT_SIZE,
        columnspacing=1.7,
        handlelength=1.7,
        borderpad=0.45,
    )
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_linewidth(LEGEND_FRAME_LINEWIDTH)
    fig.subplots_adjust(
        left=SUBPLOT_LEFT,
        right=SUBPLOT_RIGHT,
        bottom=SUBPLOT_BOTTOM,
        top=SUBPLOT_TOP,
        wspace=SUBPLOT_WSPACE,
    )

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = [output_prefix.with_suffix(".pdf"), output_prefix.with_suffix(".png")]
    fig.savefig(
        outputs[0],
        bbox_inches="tight",
        pad_inches=OUTPUT_EDGE_PADDING_INCHES,
    )
    fig.savefig(
        outputs[1],
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=OUTPUT_EDGE_PADDING_INCHES,
    )
    plt.close(fig)
    return outputs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="unified EXP1-EXP8 aggregate JSON",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=DEFAULT_OUTPUT_PREFIX,
        help="output path without extension",
    )
    parser.add_argument("--dpi", type=int, default=450, help="PNG resolution")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_plot_runtime()
    args = parse_args(argv)
    if args.dpi <= 0:
        raise PlotDataError("--dpi must be positive")
    _, data = _load_object(args.data, "unified plot data")
    print(f"using aggregate data: {args.data.resolve()}")
    for output in plot(data, args.output_prefix, args.dpi):
        print(f"wrote figure: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
