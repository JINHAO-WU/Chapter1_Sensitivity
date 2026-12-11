"""Seasonal Niño3.4 spread, plotted separately for each selected window.

The default is sample standard deviation (ddof=1), not variance. Forecast
curves start in the first forecast month and follow leads 1 through 12.
"""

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
from lib.plot_style import (
    add_shared_axis_labels, configure_publication_style, mm_to_inches,
    source_panel_grid_5x2, style_open_axes, style_source_panel_axes_5x2,
)


# =============================================================================
# User configuration
# =============================================================================
LEADS = list(range(1, 13))
WINDOWS = SELECTED_WINDOWS
WINDOW_TITLE_SIZE = 9.5
WINDOW_DATE_TITLE_PAD = 7  # Right edge of the first-row right panel's title line.
SPREAD_METRIC = "standard_deviation"  # Or "variance"; units change accordingly.
MIN_SAMPLES = 3
SPREAD_DDOF = 1
H_VARIANCE_SEASONALITY_STYLE = {
    "axis_label_size": 10.5,
    "tick_label_size": 7.0,
    "panel_label_size": 9.2,
    "legend_size": 7.2,
    "marker_legend_size": 6.8,
    "forecast_line_width": 1.15,
    "observation_line_width": 1.15,
    "forecast_marker_size": 2.4,
    "observation_marker_size": 2.2,
    "marker_edge_width": 0.60,
    "forecast_alpha": 0.82,
    "tick_length": 2.0,
    "tick_width": 0.55,
    "tick_pad": 1.4,
    "figure_width_mm": 183,
    "figure_height_mm": 200,
}
OBSERVATION_COLOR = "#1A1A1A"
Y_LIMITS = (0.0, 1.4)
Y_TICK_STEP = 0.2
SEASON_COLORS = {"DJF": "#0072B2", "MAM": "#009E73", "JJA": "#E69F00", "SON": "#CC79A7"}
MONTH_TO_SEASON = {
    1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA",
    7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON", 12: "DJF",
}
MONTH_POSITION_MARKERS = {1: "o", 2: "s", 3: "^"}


def calculate_spread(values):
    """Return sample variance or standard deviation with explicit sample support."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) < max(MIN_SAMPLES, SPREAD_DDOF + 1):
        return np.nan
    variance = float(np.var(finite, ddof=SPREAD_DDOF))
    if SPREAD_METRIC == "variance":
        return variance
    if SPREAD_METRIC == "standard_deviation":
        return float(np.sqrt(variance))
    raise ValueError('SPREAD_METRIC must be "variance" or "standard_deviation"')


def calculate_seasonal_spread(monthly):
    """Export both plotted observations and paired forecast-group observations."""
    if LEADS != list(range(1, max(LEADS) + 1)) or max(LEADS) > min(12, FORECAST_MONTHS):
        raise ValueError("For this seasonal figure, use contiguous leads starting at 1 and ending no later than 12")
    identities = ["source_id", "label", "window_id", "window_start", "window_end"]
    rows = []
    for identity, source_window in monthly.groupby(identities, sort=False):
        metadata = {**dict(zip(identities, identity)), "spread_metric": SPREAD_METRIC, "ddof": SPREAD_DDOF}
        # The observation baseline counts each target date once, across leads.
        observation_once = source_window.groupby("target_date", as_index=False).agg(real=("real", "mean"), month=("month", "first"))
        for target_month in range(1, 13):
            observed = observation_once.loc[observation_once["month"] == target_month, "real"]
            rows.append({**metadata, "row_type": "observation_month", "target_month": target_month,
                         "first_forecast_month": np.nan, "lead": np.nan, "spread": calculate_spread(observed),
                         "matched_observed_spread": np.nan, "n_samples": len(observed)})
        for first_month in range(1, 13):
            for lead in LEADS:
                selected = source_window.loc[(source_window["first_forecast_month"] == first_month) & (source_window["lead"] == lead)]
                rows.append({**metadata, "row_type": "forecast_group",
                             "target_month": (first_month + lead - 2) % 12 + 1,
                             "first_forecast_month": first_month, "lead": lead,
                             "spread": calculate_spread(selected["pred"]),
                             "matched_observed_spread": calculate_spread(selected["real"]),
                             "n_samples": len(selected)})
    metrics = pd.DataFrame(rows)
    metrics["status"] = np.where(metrics["spread"].notna(), "ok", "insufficient_months")
    return metrics


def spread_axis_label():
    return "Niño 3.4 standard deviation (°C)" if SPREAD_METRIC == "standard_deviation" else "Niño 3.4 variance (°C²)"


def add_compact_top_legend(figure):
    style = H_VARIANCE_SEASONALITY_STYLE
    observed_handle = Line2D([0], [0], color=OBSERVATION_COLOR, linewidth=style["observation_line_width"] + 0.8,
                             marker="o", markerfacecolor=OBSERVATION_COLOR, markeredgecolor=OBSERVATION_COLOR,
                             markersize=style["observation_marker_size"], label="Observed")
    season_handles = [Line2D([0], [0], color=color, linewidth=style["forecast_line_width"] + 0.4, label=f"{season} start")
                      for season, color in SEASON_COLORS.items()]
    marker_handles = [Line2D([0], [0], color="0.35", marker=marker, markerfacecolor="white",
                             markeredgewidth=style["marker_edge_width"], linewidth=0,
                             markersize=style["forecast_marker_size"] + 0.4, label=label)
                      for marker, label in [("^", "1st month in season"), ("o", "2nd month in season"), ("s", "3rd month in season")]]
    first_legend = figure.legend(handles=[observed_handle] + season_handles, loc="upper center",
                                  bbox_to_anchor=(0.5, 0.994), frameon=False, fontsize=style["legend_size"], ncol=5,
                                  handlelength=1.8, columnspacing=0.65, handletextpad=0.5, labelspacing=0.35)
    figure.legend(handles=marker_handles, loc="upper center", bbox_to_anchor=(0.5, 0.970), frameon=False,
                   fontsize=style["marker_legend_size"], ncol=3, handlelength=1.6, columnspacing=0.70,
                   handletextpad=0.5, labelspacing=0.30)


def make_figure(metrics, y_limits):
    configure_publication_style()
    style = H_VARIANCE_SEASONALITY_STYLE
    figure = plt.figure(figsize=(mm_to_inches(style["figure_width_mm"]), mm_to_inches(style["figure_height_mm"])))
    axes = source_panel_grid_5x2(figure, left=0.10, right=0.98, bottom=0.085, top=0.905, wspace=0.12, hspace=0.40)
    for panel, (axis, source) in enumerate(zip(axes, get_dl_sources())):
        selected = metrics.loc[metrics["source_id"] == source["id"]]
        forecast = selected.loc[selected["row_type"] == "forecast_group"]
        for first_month in [3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 12]:
            group = forecast.loc[forecast["first_forecast_month"] == first_month].sort_values("lead")
            positions = first_month + group["lead"].to_numpy() - 1
            axis.plot(positions, group["spread"], color=SEASON_COLORS[MONTH_TO_SEASON[first_month]],
                      linewidth=style["forecast_line_width"], alpha=style["forecast_alpha"],
                      marker=MONTH_POSITION_MARKERS[(first_month - 1) % 3 + 1],
                      markersize=style["forecast_marker_size"], markerfacecolor="white",
                      markeredgecolor=SEASON_COLORS[MONTH_TO_SEASON[first_month]], markeredgewidth=style["marker_edge_width"], zorder=2)
        baseline = selected.loc[selected["row_type"] == "observation_month"].set_index("target_month")["spread"].reindex(range(1, 13))
        positions = np.arange(1, 24)
        repeated = np.concatenate([baseline.to_numpy(), baseline.iloc[:11].to_numpy()])
        axis.plot(positions, repeated, color=OBSERVATION_COLOR, linewidth=style["observation_line_width"], marker="o",
                  markersize=style["observation_marker_size"], markerfacecolor=OBSERVATION_COLOR,
                  markeredgecolor=OBSERVATION_COLOR, zorder=5)
        axis.set_title(f"$\\mathbf{{({chr(97 + panel)})}}$ {source['label']}", loc="left", color="black",
                       fontsize=style["panel_label_size"], pad=WINDOW_DATE_TITLE_PAD)
        axis.set(xlim=(1, 23), xticks=[1, 4, 7, 10, 13, 16, 19, 22],
                 xticklabels=["Jan", "Apr", "Jul", "Oct", "Jan", "Apr", "Jul", "Oct"])
        axis.tick_params(labelsize=style["tick_label_size"], length=style["tick_length"],
                         width=style["tick_width"], pad=style["tick_pad"])
        axis.tick_params(axis="x", pad=4.2)
        style_open_axes(axis)
    for axis in axes:
        axis.set_ylim(y_limits)
        axis.set_yticks(axis_ticks(y_limits, Y_TICK_STEP))
    add_compact_top_legend(figure)
    style_source_panel_axes_5x2(axes, n_visible=len(get_dl_sources()))
    add_shared_axis_labels(figure, xlabel="Forecast verification month", ylabel=spread_axis_label(),
                           xlabel_y=0.025, ylabel_x=0.032, fontsize=style["axis_label_size"])
    return figure, axes


def main():
    monthly = average_monthly_forecasts(load_forecasts(windows=SELECTED_WINDOWS, leads=LEADS, common_months=True))
    all_metrics = calculate_seasonal_spread(monthly)
    y_limits = expanded_limits(all_metrics.spread, Y_LIMITS, Y_TICK_STEP)
    for start, end in WINDOWS:
        metrics = all_metrics.loc[all_metrics.window_id == f"{start}_{end}"]
        figure, axes = make_figure(metrics, y_limits)
        axes[1].set_title(f"{start}–{end}", loc="right", fontsize=WINDOW_TITLE_SIZE,
                          pad=WINDOW_DATE_TITLE_PAD)
        stem = f"E_{start}_{end}_{SPREAD_METRIC}_seasonality_lead1-{max(LEADS)}"
        save_figure(figure, stem, metrics=metrics, axes=axes)
        plt.close(figure)


if __name__ == "__main__":
    main()
