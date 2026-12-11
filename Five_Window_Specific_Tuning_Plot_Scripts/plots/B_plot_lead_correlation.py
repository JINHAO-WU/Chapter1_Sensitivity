"""Lead-dependent forecast skill, plotted separately for each selected window.

Each correlation uses unique target months at one lead. Parameters were selected
for this window; the figure does not establish an independent untouched test.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from A_basic_sources import FORECAST_MONTHS, SELECTED_WINDOWS, get_dl_sources, load_forecasts
from lib.analysis_output import save_figure
from lib.comparison_axes import CORRELATION_TICK_STEP, axis_ticks, correlation_limits
from lib.plot_style import add_compact_figure_legend, compact_source_legend_label, configure_publication_style, dataset_color, style_open_axes


# =============================================================================
# User configuration: edit constants and run this script directly.
# =============================================================================
LEADS = list(range(1, FORECAST_MONTHS + 1))
WINDOWS = SELECTED_WINDOWS
WINDOW_TITLE_SIZE = 9.5
WINDOW_DATE_POSITION = (.98, .98)  # Inside the upper right of the data axes.
LEAD_CURVE_STYLE = {"linewidth": 0.95, "markersize": 2.1}
MIN_SAMPLES = 3
REFERENCE_R = 0.5  # Descriptive reference, not a significance threshold.
B_LEAD_CORRELATION_STYLE = {
    "axis_label_size": 8.5,
    "tick_label_size": 8.0,
    "legend_size": 8.2,
    "line_width": 1.25,
    "lead_marker_size": 3.0,
    "zero_line_width": 0.6,
    "reference_line_width": 0.8,
}
FIGURE_WIDTH_INCH = 7.2
FIGURE_HEIGHT_INCH = 4.0
LEGEND_COLUMNS = 5


def average_monthly_forecasts(forecasts):
    """Average duplicates only within the same source, test window and lead."""
    group_columns = [
        "source_id", "label", "window_id", "window_start", "window_end",
        "target_date", "lead",
    ]
    metadata = [
        "abs_month", "target_month", "leading", "input_len", "pickle_year",
        "year", "month", "input_start_month", "first_forecast_month",
    ]
    aggregation = {"pred": "mean", "real": "mean"}
    aggregation.update({name: "first" for name in metadata if name in forecasts.columns})
    values = forecasts.replace([np.inf, -np.inf], np.nan)
    monthly = values.groupby(group_columns, as_index=False, sort=True).agg(aggregation)
    return monthly.dropna(subset=["pred", "real"]).reset_index(drop=True)


def calculate_lead_metrics(monthly, leads=None):
    """Score paired monthly predictions separately for every window and lead."""
    selected_leads = LEADS if leads is None else list(leads)
    identities = ["source_id", "label", "window_id", "window_start", "window_end"]
    rows = []
    for identity, source_window in monthly.groupby(identities, sort=False):
        for lead in selected_leads:
            paired = source_window.loc[source_window["lead"] == lead, ["pred", "real"]]
            predicted = paired["pred"].to_numpy(dtype=float)
            observed = paired["real"].to_numpy(dtype=float)
            status = "ok"
            if len(paired) < MIN_SAMPLES:
                correlation, status = np.nan, "insufficient_months"
            elif np.ptp(predicted) == 0 or np.ptp(observed) == 0:
                correlation, status = np.nan, "constant_series"
            else:
                correlation = float(np.corrcoef(predicted, observed)[0, 1])
            rows.append({
                **dict(zip(identities, identity)), "lead": lead, "r": correlation,
                "mse": float(np.mean((predicted - observed) ** 2)) if len(paired) else np.nan,
                "n_samples": len(paired), "status": status,
            })
    return pd.DataFrame(rows)


def make_figure(metrics, y_limits):
    """Use the established source colours for one window's curves."""
    configure_publication_style()
    figure, axis = plt.subplots(figsize=(FIGURE_WIDTH_INCH, FIGURE_HEIGHT_INCH))
    for source in get_dl_sources():
        group = metrics.loc[metrics["source_id"] == source["id"]].sort_values("lead")
        axis.plot(group["lead"], group["r"], color=dataset_color(source["id"]),
                  label=source["label"], marker="o", **LEAD_CURVE_STYLE)
    axis.axhline(0, color="0.75", linewidth=B_LEAD_CORRELATION_STYLE["zero_line_width"], zorder=0)
    axis.axhline(REFERENCE_R, color="0.45", linewidth=B_LEAD_CORRELATION_STYLE["reference_line_width"], linestyle="--", zorder=0)
    axis.set(xlim=(min(LEADS) - 0.5, max(LEADS) + 0.5), ylim=y_limits,
             xticks=LEADS, yticks=axis_ticks(y_limits, CORRELATION_TICK_STEP))
    axis.set_xlabel("Forecast lead (months)", fontsize=B_LEAD_CORRELATION_STYLE["axis_label_size"])
    axis.set_ylabel("Pearson correlation coefficient", fontsize=B_LEAD_CORRELATION_STYLE["axis_label_size"])
    axis.tick_params(labelsize=B_LEAD_CORRELATION_STYLE["tick_label_size"])
    style_open_axes(axis)
    axis.grid(False, axis="x")
    handles, labels = axis.get_legend_handles_labels()
    labels = [compact_source_legend_label(label) for label in labels]
    add_compact_figure_legend(figure, handles=handles, labels=labels, loc="upper center", ncol=LEGEND_COLUMNS,
                             bbox_to_anchor=(0.5, 0.980), fontsize=B_LEAD_CORRELATION_STYLE["legend_size"],
                             handlelength=1.0, columnspacing=0.45, labelspacing=0.22)
    figure.subplots_adjust(left=0.12, right=0.98, bottom=0.14, top=0.83)
    return figure, [axis]


def main():
    monthly = average_monthly_forecasts(load_forecasts(windows=SELECTED_WINDOWS, leads=LEADS, common_months=True))
    all_metrics = calculate_lead_metrics(monthly)
    y_limits = correlation_limits(all_metrics)
    for start, end in WINDOWS:
        metrics = all_metrics.loc[all_metrics.window_id == f"{start}_{end}"]
        figure, axes = make_figure(metrics, y_limits)
        axes[0].text(*WINDOW_DATE_POSITION, f"{start}–{end}", transform=axes[0].transAxes,
                     ha="right", va="top", fontsize=WINDOW_TITLE_SIZE,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
        stem = f"B_{start}_{end}_lead1-{FORECAST_MONTHS}_correlation"
        save_figure(figure, stem, metrics=metrics, axes=axes)
        plt.close(figure)


if __name__ == "__main__":
    main()
