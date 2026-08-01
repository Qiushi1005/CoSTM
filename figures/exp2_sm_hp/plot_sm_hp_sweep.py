#!/usr/bin/env python3
"""Plot EXP2 reconfiguration overhead and SLO attainment."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Mapping, Sequence


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "exp1_exp8_metrics.json"
DEFAULT_OUTPUT_PREFIX = HERE / "EXP2_reconfiguration_ddl_attainment"

SYSTEM_ORDER = ("CoSTM", "BLESS", "iGniter", "Orion", "MPS")
SYSTEM_COLORS = {
    "CoSTM": "#F7AA58",
    "BLESS": "#44935B",
    "iGniter": "#D18CB8",
    "Orion": "#5184B2",
    "MPS": "#B72230",
}
SYSTEM_MARKERS = {
    "CoSTM": "o",
    "BLESS": "s",
    "iGniter": "D",
    "Orion": "^",
    "MPS": "X",
}

FONT_FAMILY = "sans-serif"
FONT_SANS_SERIF = ("DejaVu Sans",)
BASE_FONT_SIZE = 11
AXIS_LABEL_FONT_SIZE = 12
TICK_LABEL_FONT_SIZE = 12
PANEL_TITLE_FONT_SIZE = 13
LEGEND_FONT_SIZE = 12
FIGURE_SIZE = (9, 4.5)
PANEL_TITLE_Y = -0.19
OUTPUT_EDGE_PADDING_INCHES = 0.08
SUBPLOT_LEFT = 0.09
SUBPLOT_RIGHT = 0.98
SUBPLOT_BOTTOM = 0.28
SUBPLOT_TOP = 0.90
SUBPLOT_WSPACE = 0.20


class PlotDataError(ValueError):
    """Raised when aggregate plotting data violates the EXP2 contract."""


def _finite(value: object, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise PlotDataError(f"{field} must be numeric") from error
    if not math.isfinite(number):
        raise PlotDataError(f"{field} must be finite")
    return number


def load_exp2(path: Path) -> tuple[Path, Mapping[str, object]]:
    try:
        selected = path.expanduser().resolve(strict=True)
        document = json.loads(selected.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise PlotDataError(f"cannot read unified plot data {path}: {error}") from error
    experiments = document.get("experiments") if isinstance(document, dict) else None
    exp2 = experiments.get("exp2") if isinstance(experiments, dict) else None
    if document.get("schema_version") != 1 or not isinstance(exp2, dict):
        raise PlotDataError("unified plotting data is missing EXP2")
    if exp2.get("system_order") != list(SYSTEM_ORDER):
        raise PlotDataError("EXP2 system order differs from the plotting contract")
    activation = exp2.get("activation_latency_us")
    attainment = exp2.get("slo_attainment_pct")
    loads = exp2.get("loads_rps")
    if not isinstance(activation, dict) or set(activation) != set(SYSTEM_ORDER):
        raise PlotDataError("EXP2 activation values are incomplete")
    if not isinstance(attainment, dict) or set(attainment) != set(SYSTEM_ORDER):
        raise PlotDataError("EXP2 SLO values are incomplete")
    if not isinstance(loads, list) or len(loads) != 5:
        raise PlotDataError("EXP2 requires five request-arrival rates")
    load_values = [_finite(value, "EXP2 load") for value in loads]
    if load_values != sorted(load_values) or len(set(load_values)) != len(load_values):
        raise PlotDataError("EXP2 loads must be strictly increasing")
    for system in SYSTEM_ORDER:
        if _finite(activation[system], f"{system} activation") <= 0:
            raise PlotDataError(f"{system} activation must be positive")
        values = attainment[system]
        if not isinstance(values, list) or len(values) != len(load_values):
            raise PlotDataError(f"{system} requires one SLO value per load")
        if any(not 0 <= _finite(value, f"{system} SLO") <= 100 for value in values):
            raise PlotDataError(f"{system} SLO values must be percentages")
    return selected, exp2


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


def plot(data: Mapping[str, object], output_prefix: Path, dpi: int) -> list[Path]:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/costm-exp2-matplotlib")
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

    activation = data["activation_latency_us"]
    loads = [float(value) for value in data["loads_rps"]]
    attainment = data["slo_attainment_pct"]
    figure, (axis_a, axis_b) = plt.subplots(1, 2, figsize=FIGURE_SIZE)

    x_values = np.arange(len(SYSTEM_ORDER), dtype=float)
    heights = [float(activation[system]) for system in SYSTEM_ORDER]
    bars = axis_a.bar(
        x_values,
        heights,
        width=0.68,
        color=[SYSTEM_COLORS[system] for system in SYSTEM_ORDER],
        edgecolor="#333333",
        linewidth=0.8,
        zorder=2,
    )
    for bar, height in zip(bars, heights, strict=True):
        label = f"{height / 1000.0:.0f} ms" if height >= 1000 else f"{height:.1f} $\\mu$s"
        axis_a.annotate(
            label,
            (bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axis_a.set_yscale("log")
    axis_a.set_ylim(10, 3.5e6)
    axis_a.set_xticks(x_values, SYSTEM_ORDER)
    axis_a.set_ylabel(r"Activation latency ($\mu$s, log scale)")
    axis_a.grid(axis="y", which="major", linestyle=":", linewidth=0.7, alpha=0.55)
    axis_a.set_axisbelow(True)
    _panel_title(axis_a, "(a) Resource-reallocation activation latency")

    for system in SYSTEM_ORDER:
        axis_b.plot(
            loads,
            [float(value) for value in attainment[system]],
            color=SYSTEM_COLORS[system],
            marker=SYSTEM_MARKERS[system],
            linewidth=2.0,
            markersize=6.0,
            markeredgecolor="#333333",
            markeredgewidth=0.6,
            label=system,
            zorder=3,
        )
    axis_b.set_xlim(loads[0] - 0.5, loads[-1] + 0.5)
    axis_b.set_ylim(20, 102)
    axis_b.set_xticks(loads, [f"{value:g}" for value in loads])
    axis_b.set_yticks(tuple(range(20, 101, 10)))
    axis_b.set_xlabel("Request arrival rate (RPS)")
    axis_b.set_ylabel("SLO attainment rate (%)")
    axis_b.grid(axis="both", linestyle="--", linewidth=0.7, alpha=0.45, zorder=0)
    axis_b.set_axisbelow(True)
    legend = axis_b.legend(
        loc="lower left",
        ncol=2,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        fontsize=LEGEND_FONT_SIZE - 1,
    )
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_linewidth(0.8)
    _panel_title(axis_b, "(b) SLO attainment across loads")

    figure.subplots_adjust(
        left=SUBPLOT_LEFT,
        right=SUBPLOT_RIGHT,
        bottom=SUBPLOT_BOTTOM,
        top=SUBPLOT_TOP,
        wspace=SUBPLOT_WSPACE,
    )
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = [output_prefix.with_suffix(".pdf"), output_prefix.with_suffix(".png")]
    figure.savefig(outputs[0], bbox_inches="tight", pad_inches=OUTPUT_EDGE_PADDING_INCHES)
    figure.savefig(
        outputs[1],
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=OUTPUT_EDGE_PADDING_INCHES,
    )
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
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--dpi", type=int, default=450)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dpi <= 0:
        raise PlotDataError("--dpi must be positive")
    data_path, data = load_exp2(args.data)
    for output in plot(data, args.output_prefix, args.dpi):
        print(f"wrote figure: {output.resolve()}")
    print(f"data: {data_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
