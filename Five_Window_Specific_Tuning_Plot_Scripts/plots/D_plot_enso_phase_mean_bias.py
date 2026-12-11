"""Lead-dependent prediction minus observation bias by observed ENSO phase."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from A_basic_sources import FORECAST_MONTHS, SELECTED_WINDOWS, get_dl_sources, load_forecasts
from B_plot_lead_correlation import average_monthly_forecasts
from lib.analysis_output import save_figure
from lib.comparison_axes import axis_ticks, expanded_limits
from lib.enso_categories import PHASE_THRESHOLD_C
from lib.plot_style import (
    add_compact_figure_legend, compact_source_legend_label, configure_publication_style, dataset_color,
    mm_to_inches, style_light_grid, style_open_axes,
)


# =============================================================================
# User configuration
# =============================================================================
LEADS = list(range(1, FORECAST_MONTHS + 1))
WINDOWS = SELECTED_WINDOWS
WINDOW_TITLE_SIZE = 9.5
WINDOW_DATE_POSITION = (.98, .98)  # Inside the upper right of the upper data axes.
MIN_PHASE_MONTHS = 1
Y_LIMITS = (-1.8, 1.8)
Y_LIMIT_STEP = 0.2
Y_TICK_STEP = 0.6
D_ENSO_PHASE_STYLE = {
    "axis_label_size": 8.8,
    "tick_label_size": 8.0,
    "panel_label_size": 8.8,
    "legend_size": 8.2,
    "line_width": 1.25,
    "legend_line_width": 1.45,
    "marker_size": 3.0,
    "zero_line_width": 0.65,
    "grid_line_width": 0.55,
    "tick_length": 2.4,
    "tick_width": 0.6,
    "figure_width_mm": 183,
    "figure_height_mm": 132,
}
LEGEND_COLUMNS = 5


def calculate_phase_bias(monthly):
    """Select phase from observations, keeping each forecast lead separate."""
    identities = ["source_id", "label", "window_id", "window_start", "window_end"]
    rows = []
    for identity, source_window in monthly.groupby(identities, sort=False):
        for phase in ("El Niño", "La Niña"):
            for lead in LEADS:
                selected = source_window.loc[source_window["lead"] == lead]
                phase_mask = selected["real"] >= PHASE_THRESHOLD_C if phase == "El Niño" else selected["real"] <= -PHASE_THRESHOLD_C
                paired = selected.loc[phase_mask]
                bias = paired["pred"] - paired["real"]
                enough_months = len(paired) >= MIN_PHASE_MONTHS
                rows.append({**dict(zip(identities, identity)), "phase": phase, "lead": lead,
                             "phase_threshold_C": PHASE_THRESHOLD_C,
                             "mean_bias_C": float(bias.mean()) if enough_months else np.nan,
                             "n_phase_months": len(paired), "n_total_months": len(selected),
                             "status": "ok" if enough_months else "insufficient_phase_months"})
    return pd.DataFrame(rows)


def make_figure(metrics, y_limits):
    configure_publication_style()
    figure, axes = plt.subplots(2, 1, sharex=True, sharey=True,
                                figsize=(mm_to_inches(D_ENSO_PHASE_STYLE["figure_width_mm"]),
                                         mm_to_inches(D_ENSO_PHASE_STYLE["figure_height_mm"])))
    for panel, (axis, phase) in enumerate(zip(axes, ("El Niño", "La Niña"))):
        for source in get_dl_sources():
            group = metrics.loc[(metrics["source_id"] == source["id"]) & (metrics["phase"] == phase)].sort_values("lead")
            axis.plot(group["lead"], group["mean_bias_C"], color=dataset_color(source["id"]),
                      label=source["label"], linewidth=D_ENSO_PHASE_STYLE["line_width"],
                      marker="o" if panel == 0 else "s", markersize=D_ENSO_PHASE_STYLE["marker_size"])
        axis.axhline(0, color="0.45", linewidth=D_ENSO_PHASE_STYLE["zero_line_width"], linestyle="--", zorder=0)
        axis.set_title(f"$\\mathbf{{({chr(97 + panel)})}}$ {phase}", loc="left",
                       fontsize=D_ENSO_PHASE_STYLE["panel_label_size"], pad=4)
        axis.set_ylim(*y_limits)
        axis.set_yticks(axis_ticks(y_limits, Y_TICK_STEP))
        axis.set_xlim(min(LEADS) - 0.5, max(LEADS) + 0.5)
        axis.set_xticks(LEADS)
        style_light_grid(axis, axis="y", linewidth=D_ENSO_PHASE_STYLE["grid_line_width"])
        axis.grid(False, axis="x")
        style_open_axes(axis)
        axis.tick_params(labelsize=D_ENSO_PHASE_STYLE["tick_label_size"], length=D_ENSO_PHASE_STYLE["tick_length"],
                         width=D_ENSO_PHASE_STYLE["tick_width"], pad=2.0)
    figure.supylabel("Niño 3.4 mean bias (°C)", fontsize=D_ENSO_PHASE_STYLE["axis_label_size"], x=0.045)
    axes[0].tick_params(axis="x", labelbottom=False)
    axes[-1].set_xlabel("Forecast lead (months)", fontsize=D_ENSO_PHASE_STYLE["axis_label_size"])
    handles = [Line2D([0], [0], color=dataset_color(source["id"]),
                      linewidth=D_ENSO_PHASE_STYLE["legend_line_width"], label=compact_source_legend_label(source["label"]))
               for source in get_dl_sources()]
    add_compact_figure_legend(figure, handles=handles, ncol=LEGEND_COLUMNS, bbox_to_anchor=(0.5, 0.995),
                             fontsize=D_ENSO_PHASE_STYLE["legend_size"], handlelength=1.20,
                             columnspacing=0.35, labelspacing=0.20)
    figure.subplots_adjust(top=0.86, left=0.105, right=0.985, bottom=0.105, hspace=0.18)
    return figure, list(axes)


def main():
    monthly = average_monthly_forecasts(load_forecasts(windows=SELECTED_WINDOWS, leads=LEADS, common_months=True))
    all_metrics = calculate_phase_bias(monthly)
    y_limits = expanded_limits(all_metrics.mean_bias_C, Y_LIMITS, Y_LIMIT_STEP, symmetric=True)
    for start, end in WINDOWS:
        metrics = all_metrics.loc[all_metrics.window_id == f"{start}_{end}"]
        figure, axes = make_figure(metrics, y_limits)
        axes[0].text(*WINDOW_DATE_POSITION, f"{start}–{end}", transform=axes[0].transAxes,
                     ha="right", va="top", fontsize=WINDOW_TITLE_SIZE,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
        stem = f"D_{start}_{end}_phase_bias_lead1-{FORECAST_MONTHS}"
        save_figure(figure, stem, metrics=metrics, axes=axes)
        plt.close(figure)


if __name__ == "__main__":
    main()
