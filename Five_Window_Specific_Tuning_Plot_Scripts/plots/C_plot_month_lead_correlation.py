"""Month-by-lead skill for each selected window and differences from NOAA.

The month axis is explicit: the first input month, first forecast month, and
target month are three distinct calendar conventions.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.colors as colors
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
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
    add_shared_axis_labels, configure_publication_style, disable_axis_grid, mm_to_inches,
    source_panel_grid_5x2, style_boxed_axes, style_colorbar, style_source_panel_axes_5x2,
)


# =============================================================================
# User configuration
# =============================================================================
LEADS = list(range(1, FORECAST_MONTHS + 1))
WINDOWS = SELECTED_WINDOWS
WINDOW_TITLE_SIZE = 9.5
WINDOW_DATE_TITLE_PAD = 3  # Right edge of the first-row right panel's title line.
MONTH_MODE = "first_forecast_month"  # Or "input_start_month" or "month".
MIN_SAMPLES = 3
REFERENCE_SOURCE_ID = "source_1"
FIGURE_WIDTH_MM = 183
FIGURE_HEIGHT_MM = 180
ANNOTATE_CELLS = False
C_TARGET_HEATMAP_STYLE = {
    "axis_label_size": 8.5,
    "title_size": 8.4,
    "tick_label_size": 6.6,
    "colorbar_label_size": 7.0,
    "colorbar_tick_size": 6.3,
    "cell_label_size": 5.4,
    "tick_length": 1.8,
    "tick_width": 0.5,
    "tick_pad": 1.4,
}
REFERENCE_VMIN = -0.4
REFERENCE_THRESHOLD = 0.5
SKILL_HATCH_STYLE = {
    "hatch": "//",
    "hatch_linewidth": 0.45,
    "linewidth": 0,
}
LIGHT_HATCH_COLOR = (1.0, 1.0, 1.0, 0.8)
DARK_HATCH_COLOR = (0.16, 0.14, 0.24, 0.62)
REFERENCE_VMAX = 1.0
REFERENCE_BIN_WIDTH = 0.1
REFERENCE_COLORBAR_WIDTH = 0.015
DELTA_LIMIT = 0.8
DELTA_BIN_WIDTH = 0.10
DELTA_NEGATIVE_COLORS = ("#15528D", "#EDF5FC")
DELTA_POSITIVE_COLORS = ("#FFFAEB", "#D6A416")
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_AXIS_LABELS = {
    "input_start_month": "First input month",
    "first_forecast_month": "First forecast month",
    "month": "Target month",
}


def calculate_month_lead_metrics(monthly, *, month_mode=None, leads=None):
    """Calculate correlations from the same paired months used across sources."""
    month_mode = MONTH_MODE if month_mode is None else month_mode
    leads = LEADS if leads is None else leads
    if month_mode not in MONTH_AXIS_LABELS:
        raise ValueError(f"MONTH_MODE must be one of {tuple(MONTH_AXIS_LABELS)}")
    identities = ["source_id", "label", "window_id", "window_start", "window_end"]
    rows = []
    for identity, source_window in monthly.groupby(identities, sort=False):
        for calendar_month in range(1, 13):
            for lead in leads:
                paired = source_window.loc[(source_window[month_mode] == calendar_month) & (source_window["lead"] == lead)]
                predicted, observed = paired["pred"].to_numpy(), paired["real"].to_numpy()
                status = "ok"
                if len(paired) < MIN_SAMPLES:
                    correlation, status = np.nan, "insufficient_months"
                elif np.ptp(predicted) == 0 or np.ptp(observed) == 0:
                    correlation, status = np.nan, "constant_series"
                else:
                    correlation = float(np.corrcoef(predicted, observed)[0, 1])
                rows.append({**dict(zip(identities, identity)), "month_mode": month_mode,
                             "calendar_month": calendar_month, "lead": lead, "r": correlation,
                             "n_samples": len(paired), "status": status})
    metrics = pd.DataFrame(rows)
    reference = metrics.loc[metrics["source_id"] == REFERENCE_SOURCE_ID,
                            ["window_id", "calendar_month", "lead", "r"]].rename(columns={"r": "reference_r"})
    if reference.empty:
        raise ValueError(f"Reference source {REFERENCE_SOURCE_ID} is unavailable")
    metrics = metrics.merge(reference, on=["window_id", "calendar_month", "lead"], how="left", validate="many_to_one")
    metrics["delta_r"] = metrics["r"] - metrics["reference_r"]
    return metrics


def reference_color_scale(limits):
    """Use blue, light red, and stronger red for the three correlation ranges."""
    edges = axis_ticks(limits, REFERENCE_BIN_WIDTH)
    lower_edges = edges[:-1]
    negative_count = np.count_nonzero(lower_edges < 0)
    light_count = np.count_nonzero((lower_edges >= 0) & (lower_edges < REFERENCE_THRESHOLD))
    strong_count = np.count_nonzero(lower_edges >= REFERENCE_THRESHOLD)
    reds = plt.get_cmap("Reds")
    swatches = np.concatenate([
        plt.get_cmap("Blues")(np.linspace(.84, .33, negative_count)),
        reds(np.linspace(.16, .39, light_count)),
        reds(np.linspace(.55, .93, strong_count)),
    ])
    return colors.ListedColormap(swatches), colors.BoundaryNorm(edges, len(swatches), clip=True)


def delta_color_scale(limits):
    """Use blue for lower skill and yellow for higher skill relative to NOAA."""
    edges = axis_ticks(limits, DELTA_BIN_WIDTH)
    bins_per_side = (len(edges) - 1) // 2
    positions = np.linspace(0, 1, bins_per_side)
    negative = colors.LinearSegmentedColormap.from_list("delta_negative", DELTA_NEGATIVE_COLORS)
    positive = colors.LinearSegmentedColormap.from_list("delta_positive", DELTA_POSITIVE_COLORS)
    swatches = np.concatenate([negative(positions), positive(positions)])
    return colors.ListedColormap(swatches), colors.BoundaryNorm(edges, len(swatches), clip=True)


def comparison_color_limits(all_metrics):
    reference = all_metrics.loc[all_metrics.source_id == REFERENCE_SOURCE_ID, "r"]
    return (expanded_limits(reference, (REFERENCE_VMIN, REFERENCE_VMAX), REFERENCE_BIN_WIDTH),
            (-DELTA_LIMIT, DELTA_LIMIT))


def hatch_skill_cells(axis, correlations, image):
    """Mark the panel's own correlations, with hatch colors readable over the fill."""
    selected = np.isfinite(correlations) & (correlations > REFERENCE_THRESHOLD)
    background = image.to_rgba(image.get_array())
    for row, column in np.argwhere(selected):
        red, green, blue, opacity = background[row, column]
        brightness = .213 * red + .715 * green + .072 * blue
        hatch_color = DARK_HATCH_COLOR if opacity == 0 or brightness > .55 else LIGHT_HATCH_COLOR
        cell = Rectangle((column - .5, row - .5), 1, 1,
                         facecolor="none", edgecolor=hatch_color, rasterized=True, **SKILL_HATCH_STYLE)
        axis.add_patch(cell)


def make_figure(metrics, color_limits, *, leads=None, month_labels=None, ylabel=None,
                xlabel="Lead time (months)"):
    configure_publication_style()
    leads = LEADS if leads is None else leads
    month_labels = dict(enumerate(MONTH_LABELS, start=1)) if month_labels is None else month_labels
    ylabel = MONTH_AXIS_LABELS[MONTH_MODE] if ylabel is None else ylabel
    sources = get_dl_sources()
    sources = sorted(sources, key=lambda source: source["id"] != REFERENCE_SOURCE_ID)
    if len(sources) != 10:
        raise ValueError("This layout requires all ten model configurations")
    figure = plt.figure(figsize=(mm_to_inches(FIGURE_WIDTH_MM), mm_to_inches(FIGURE_HEIGHT_MM)))
    axes = source_panel_grid_5x2(figure, left=0.10, right=0.995, bottom=0.095, top=0.970,
                                wspace=0.06, hspace=0.20)
    reference_limits, delta_limits = color_limits
    reference_cmap, reference_norm = reference_color_scale(reference_limits)
    delta_cmap, delta_norm = delta_color_scale(delta_limits)
    reference_image, delta_image = None, None
    for panel, (axis, source) in enumerate(zip(axes, sources)):
        is_reference = source["id"] == REFERENCE_SOURCE_ID
        value_column = "r" if is_reference else "delta_r"
        selected = metrics.loc[metrics["source_id"] == source["id"]]
        cells = selected.pivot(index="calendar_month", columns="lead", values=["r", "delta_r"]).reindex(
            index=list(month_labels))
        matrix = cells[value_column].reindex(columns=leads)
        values = matrix.to_numpy()
        image = axis.imshow(values, origin="upper", aspect="auto", interpolation="nearest",
                            cmap=reference_cmap if is_reference else delta_cmap,
                            norm=reference_norm if is_reference else delta_norm)
        if is_reference:
            reference_image = image
            axis.annotate(f"Hatching: panel’s own $r > {REFERENCE_THRESHOLD:g}$", (1, 1),
                          xycoords="axes fraction", xytext=(0, 3), textcoords="offset points",
                          ha="right", va="bottom", fontsize=7)
        else:
            delta_image = image
        hatch_skill_cells(axis, cells["r"].reindex(columns=leads).to_numpy(), image)
        reference_label = next(item["label"] for item in sources if item["id"] == REFERENCE_SOURCE_ID)
        title = source["label"] if is_reference else f"{source['label']} - {reference_label}"
        axis.set_title(f"$\\mathbf{{({chr(97 + panel)})}}$ {title}", loc="left",
                       fontsize=C_TARGET_HEATMAP_STYLE["title_size"], pad=3)
        axis.set_xticks(range(len(leads)), leads)
        axis.set_yticks(range(len(month_labels)), list(month_labels.values()))
        axis.tick_params(labelsize=C_TARGET_HEATMAP_STYLE["tick_label_size"],
                         length=C_TARGET_HEATMAP_STYLE["tick_length"], width=C_TARGET_HEATMAP_STYLE["tick_width"],
                         pad=C_TARGET_HEATMAP_STYLE["tick_pad"])
        disable_axis_grid(axis)
        style_boxed_axes(axis)
        if ANNOTATE_CELLS:
            for row in range(len(month_labels)):
                for column in range(len(leads)):
                    value = matrix.iloc[row, column]
                    if np.isfinite(value):
                        axis.text(column, row, f"{value:.2f}", ha="center", va="center",
                                  fontsize=C_TARGET_HEATMAP_STYLE["cell_label_size"])
    style_source_panel_axes_5x2(axes, n_visible=len(sources))
    add_shared_axis_labels(figure, xlabel=xlabel, ylabel=ylabel,
                           xlabel_y=0.048, ylabel_x=0.035,
                           fontsize=C_TARGET_HEATMAP_STYLE["axis_label_size"])
    reference_position = axes[0].get_position()
    reference_bar_axis = figure.add_axes([reference_position.x0 - 0.060, reference_position.y0,
                                          REFERENCE_COLORBAR_WIDTH, reference_position.height])
    reference_bar = figure.colorbar(reference_image, cax=reference_bar_axis, spacing="proportional")
    reference_bar.set_ticks(sorted(set([reference_limits[0], 0, REFERENCE_THRESHOLD, reference_limits[1]])))
    style_colorbar(reference_bar, label="Pearson r", fontsize=C_TARGET_HEATMAP_STYLE["colorbar_label_size"],
                   tick_labelsize=C_TARGET_HEATMAP_STYLE["colorbar_tick_size"])
    reference_bar.ax.yaxis.set_ticks_position("left")
    reference_bar.ax.yaxis.set_label_position("left")
    reference_bar.ax.axhline(REFERENCE_THRESHOLD, color="0.30", linewidth=0.4, linestyle=":")
    delta_bar_axis = figure.add_axes([axes[0].get_position().x0, 0.016,
                                     axes[-1].get_position().x1 - axes[0].get_position().x0, 0.018])
    delta_bar = figure.colorbar(delta_image, cax=delta_bar_axis, orientation="horizontal", spacing="proportional")
    delta_bar.set_ticks(delta_norm.boundaries)
    style_colorbar(delta_bar, label=f"Delta Pearson r vs {reference_label}",
                   fontsize=C_TARGET_HEATMAP_STYLE["colorbar_label_size"],
                   tick_labelsize=C_TARGET_HEATMAP_STYLE["colorbar_tick_size"])
    return figure, axes


def main():
    monthly = average_monthly_forecasts(load_forecasts(windows=SELECTED_WINDOWS, leads=LEADS, common_months=True))
    all_metrics = calculate_month_lead_metrics(monthly)
    color_limits = comparison_color_limits(all_metrics)
    for start, end in WINDOWS:
        metrics = all_metrics.loc[all_metrics.window_id == f"{start}_{end}"]
        figure, axes = make_figure(metrics, color_limits)
        axes[1].set_title(f"{start}–{end}", loc="right", fontsize=WINDOW_TITLE_SIZE,
                          pad=WINDOW_DATE_TITLE_PAD)
        stem = f"C_{start}_{end}_{MONTH_MODE}_lead1-{FORECAST_MONTHS}_correlation"
        save_figure(figure, stem, metrics=metrics, axes=axes)
        plt.close(figure)


if __name__ == "__main__":
    main()
