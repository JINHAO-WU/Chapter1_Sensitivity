"""Compare lead-dependent forecast skill in all five selected test windows.

Every panel keeps its own window-specific parameters and paired target months.
The panels are descriptive comparisons, not five independent replications.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from A_basic_sources import FORECAST_MONTHS, MAIN_WINDOW, SELECTED_WINDOWS, get_dl_sources, load_forecasts
from B_plot_lead_correlation import LEAD_CURVE_STYLE, average_monthly_forecasts, calculate_lead_metrics
from lib.analysis_output import save_figure
from lib.comparison_axes import CORRELATION_TICK_STEP, axis_ticks, correlation_limits
from lib.plot_style import add_compact_figure_legend, compact_source_legend_label, configure_publication_style, dataset_color, style_open_axes


# =============================================================================
# User configuration
# =============================================================================
LEADS = list(range(1, FORECAST_MONTHS + 1))
EXPORT_FIVE_WINDOW_FIGURE = True
EXPORT_FOUR_WINDOW_FIGURE = True
FOUR_PANEL_WINDOWS = tuple(window for window in SELECTED_WINDOWS if window != MAIN_WINDOW)
FOUR_PANEL_HEIGHT_INCH = 5.8
REFERENCE_R = 0.5
FIGURE_WIDTH_INCH = 7.2
FIGURE_HEIGHT_INCH = 8.4
LEGEND_COLUMNS = 5
LEGEND_PANEL_GAP_PT = 4.0
B_WINDOW_COMPARISON_STYLE = {
    "axis_label_size": 8.5,
    "tick_label_size": 8.0,
    "title_size": 9.0,
    "legend_size": 8.2,
}


def make_figure(metrics):
    configure_publication_style()
    figure, grid = plt.subplots(3, 2, sharex=True, sharey=True,
                               figsize=(FIGURE_WIDTH_INCH, FIGURE_HEIGHT_INCH))
    data_axes = list(grid.ravel()[:5])
    y_limits = correlation_limits(metrics)
    for panel, (axis, window) in enumerate(zip(data_axes, SELECTED_WINDOWS)):
        selected = metrics.loc[(metrics["window_start"] == window[0]) & (metrics["window_end"] == window[1])]
        for source in get_dl_sources():
            group = selected.loc[selected["source_id"] == source["id"]].sort_values("lead")
            axis.plot(group["lead"], group["r"], color=dataset_color(source["id"]),
                      label=source["label"], marker="o", **LEAD_CURVE_STYLE)
        axis.axhline(0, color="0.8", linewidth=0.5, zorder=0)
        axis.axhline(REFERENCE_R, color="0.45", linestyle="--", linewidth=0.7, zorder=0)
        axis.set(xlim=(min(LEADS) - 0.5, max(LEADS) + 0.5), ylim=y_limits,
                 xticks=LEADS, yticks=axis_ticks(y_limits, CORRELATION_TICK_STEP))
        axis.set_title(f"{window[0]}–{window[1]}", fontsize=B_WINDOW_COMPARISON_STYLE["title_size"], pad=9)
        axis.annotate(f"({chr(97 + panel)})", xy=(0, 1), xycoords="axes fraction", xytext=(0, 9),
                      textcoords="offset points", fontsize=B_WINDOW_COMPARISON_STYLE["title_size"],
                      fontweight="bold", ha="left", va="bottom")
        axis.tick_params(labelsize=B_WINDOW_COMPARISON_STYLE["tick_label_size"])
        style_open_axes(axis)
        if panel % 2 == 0:
            axis.set_ylabel("Pearson correlation coefficient", fontsize=B_WINDOW_COMPARISON_STYLE["axis_label_size"])
        if panel in (3, 4):
            axis.set_xlabel("Forecast lead (months)", fontsize=B_WINDOW_COMPARISON_STYLE["axis_label_size"])
    grid.ravel()[5].set_axis_off()
    handles, labels = data_axes[0].get_legend_handles_labels()
    labels = [compact_source_legend_label(label) for label in labels]
    legend = add_compact_figure_legend(figure, handles=handles, labels=labels, loc="upper center",
                                      bbox_to_anchor=(0.5, 0.98), ncol=LEGEND_COLUMNS,
                                      fontsize=B_WINDOW_COMPARISON_STYLE["legend_size"], handlelength=1.0,
                                      columnspacing=0.45, labelspacing=0.22)
    # The final data panel occupies only the left column; label row 2 on the right.
    grid[1, 1].tick_params(labelbottom=True)
    figure.subplots_adjust(left=0.10, right=0.98, bottom=0.075, top=0.86, hspace=0.36, wspace=0.14)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    legend_bottom = legend.get_window_extent(renderer).y0
    panel_top = max(axis.get_tightbbox(renderer).y1 for axis in data_axes)
    gap_pixels = LEGEND_PANEL_GAP_PT * figure.dpi / 72
    top_adjustment = (legend_bottom - panel_top - gap_pixels) / figure.bbox.height
    figure.subplots_adjust(top=0.86 + top_adjustment)
    return figure, data_axes


def make_four_window_figure(metrics):
    """Compare the four historical windows accompanying the main-window figure."""
    if len(FOUR_PANEL_WINDOWS) != 4 or MAIN_WINDOW in FOUR_PANEL_WINDOWS:
        raise ValueError("The paper comparison requires four windows excluding MAIN_WINDOW.")
    configure_publication_style()
    figure, grid = plt.subplots(2, 2, sharex=True, sharey=True,
                               figsize=(FIGURE_WIDTH_INCH, FOUR_PANEL_HEIGHT_INCH))
    axes = list(grid.ravel())
    y_limits = correlation_limits(metrics)  # Keep the scale defined by all five windows.
    for panel, (axis, window) in enumerate(zip(axes, FOUR_PANEL_WINDOWS)):
        selected = metrics.loc[(metrics.window_start == window[0]) & (metrics.window_end == window[1])]
        for source in get_dl_sources():
            group = selected.loc[selected.source_id == source["id"]].sort_values("lead")
            label = source["label"]
            axis.plot(group.lead, group.r, color=dataset_color(source["id"]), label=label,
                      marker="o", **LEAD_CURVE_STYLE)
        axis.axhline(0, color="0.8", linewidth=.5, zorder=0)
        axis.axhline(REFERENCE_R, color="0.45", linestyle="--", linewidth=.7, zorder=0)
        axis.set(xlim=(min(LEADS) - .5, max(LEADS) + .5), ylim=y_limits,
                 xticks=LEADS, yticks=axis_ticks(y_limits, CORRELATION_TICK_STEP))
        axis.set_title(f"{window[0]}–{window[1]}", fontsize=9, pad=8)
        axis.annotate(f"({chr(97 + panel)})", (0, 1), xycoords="axes fraction",
                      xytext=(0, 8), textcoords="offset points", fontsize=9,
                      fontweight="bold", ha="left", va="bottom")
        axis.tick_params(labelsize=8)
        style_open_axes(axis)
        if panel % 2 == 0:
            axis.set_ylabel("Pearson correlation coefficient", fontsize=8.5)
        if panel >= 2:
            axis.set_xlabel("Forecast lead (months)", fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    labels = [compact_source_legend_label(label) for label in labels]
    add_compact_figure_legend(figure, handles=handles, labels=labels, loc="upper center",
                             bbox_to_anchor=(.5, .99), ncol=LEGEND_COLUMNS,
                             fontsize=B_WINDOW_COMPARISON_STYLE["legend_size"],
                             handlelength=1.0, columnspacing=.45, labelspacing=.22)
    figure.subplots_adjust(left=.10, right=.98, bottom=.09, top=.82, hspace=.33, wspace=.14)
    figure.canvas.draw()
    return figure, axes


def main():
    monthly = average_monthly_forecasts(load_forecasts(windows=SELECTED_WINDOWS, leads=LEADS, common_months=True))
    metrics = calculate_lead_metrics(monthly, leads=LEADS)
    if EXPORT_FIVE_WINDOW_FIGURE:
        figure, axes = make_figure(metrics)
        save_figure(figure, f"F_five_windows_lead1-{FORECAST_MONTHS}_correlation", metrics=metrics, axes=axes)
    if EXPORT_FOUR_WINDOW_FIGURE:
        figure, axes = make_four_window_figure(metrics)
        selected = metrics.loc[metrics.window_id.isin([f"{start}_{end}" for start, end in FOUR_PANEL_WINDOWS])]
        save_figure(figure, f"F_four_windows_lead1-{FORECAST_MONTHS}_correlation", metrics=selected, axes=axes)
    print(metrics.groupby(["window_id", "source_id"])["n_samples"].agg(["min", "max"]))


if __name__ == "__main__":
    main()
