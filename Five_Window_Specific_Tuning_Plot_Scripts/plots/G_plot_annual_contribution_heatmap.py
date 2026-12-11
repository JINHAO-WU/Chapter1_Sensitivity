"""Per-window annual covariance heatmaps with source-specific observation terms."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from A_basic_sources import SELECTED_WINDOWS, get_dl_sources, load_forecasts
from lib.analysis_output import save_figure, save_table
from lib.annual_contributions import compute_all_contributions
from lib.comparison_axes import axis_ticks, expanded_limits, window_year_axis
from lib.enso_categories import load_observed_index, validate_observed_months
from lib.plot_style import configure_publication_style, dataset_color, mm_to_inches, style_open_axes


# =============================================================================
# User configuration
# =============================================================================
LEADS = [6]
WINDOWS = SELECTED_WINDOWS
DATA_SOURCES = get_dl_sources()
OBSERVATION_SOURCE_IDS = ("source_1", "source_2")
EXPORT_PER_WINDOW_THREE_PANEL = True
EXPORT_PAPER_COMPOSITE = True
EXPORT_SI_DIFFERENCE = True
EXPORT_ANNUAL_TABLES = True
OBSERVED_INDEX_Y_LIMITS = (-3.0, 3.0)
OBSERVED_INDEX_TICK_STEP = 1.0
PAPER_FIGURE_WIDTH_MM = 183
PAPER_FIGURE_HEIGHT_MM = 235
SI_FIGURE_HEIGHT_MM = 205
PAPER_FONT_SIZE = 7.3  # Remains above 5 pt at the AMS 0.82-textheight placement.
PAPER_SOURCE_LABEL_SIZE = 7.3
PAPER_LEFT_MARGIN, PAPER_RIGHT_MARGIN = .335, .855
G_HEATMAP_STYLE = {
    "axis_label_size": 8.6, "tick_label_size": 7.2, "panel_label_size": 7.6,
    "legend_size": 7.0, "line_width": 1.15, "reference_line_width": .55,
    "colorbar_label_size": 7.0, "colorbar_tick_size": 6.3, "colorbar_width": .010,
    "heatmap_figure_width_mm": 183, "heatmap_figure_height_mm": 150,
}
LEFT_MARGIN, RIGHT_MARGIN = .235, .875
BOTTOM_MARGIN, TOP_MARGIN = .090, .955
PANEL_HSPACE = .10
HEIGHT_RATIOS = (.9, 2.5, 2.5)
OBSERVATION_Y_LIMITS = (0, .12)
OBSERVATION_TICK_STEP = .04
CONTRIBUTION_COLOR_LIMITS = (-.10, .10)
COLOR_LIMIT_STEP = .05
REVERSE_HEATMAP_SOURCE_ORDER = True
COVARIANCE_CMAP = "RdBu_r"
DIFFERENCE_CMAP = "PuOr"


def _wrap_source_label(label, max_length=25):
    """Wrap long labels into at most two lines for ten compact heatmap rows."""
    parts = label.split("+")
    wrapped = parts[0]
    for part in parts[1:]:
        current = wrapped.split("\n")[-1]
        separator = "+\n" if len(current) + len(part) + 1 > max_length else "+"
        wrapped += separator + part
    return wrapped


def comparison_scales(annual):
    observation_limits = expanded_limits(annual.observation_variance_contribution,
                                         OBSERVATION_Y_LIMITS, OBSERVATION_TICK_STEP)
    contributions = annual[["prediction_observation_covariance_contribution",
                            "covariance_minus_observation_variance_contribution"]]
    color_limits = expanded_limits(contributions, CONTRIBUTION_COLOR_LIMITS,
                                    COLOR_LIMIT_STEP, symmetric=True)
    return observation_limits, color_limits


def plot_window_heatmaps(annual, window_id, lead, scales):
    selected = annual.loc[(annual.window_id == window_id) & (annual.lead == lead)]
    years, year_ticks = window_year_axis(window_id)
    sources = list(reversed(DATA_SOURCES)) if REVERSE_HEATMAP_SOURCE_ORDER else DATA_SOURCES
    covariances, differences = [], []
    for source in sources:
        series = selected.loc[selected.source_id == source["id"]].set_index("year").reindex(years)
        covariances.append(series.prediction_observation_covariance_contribution.to_numpy())
        # Each row uses its own source's verification observations.
        differences.append(series.covariance_minus_observation_variance_contribution.to_numpy())
    covariances, differences = np.asarray(covariances), np.asarray(differences)
    observation_limits, color_limits = scales
    style = G_HEATMAP_STYLE
    figure = plt.figure(figsize=(mm_to_inches(style["heatmap_figure_width_mm"]),
                                  mm_to_inches(style["heatmap_figure_height_mm"])))
    grid = figure.add_gridspec(3, 1, height_ratios=HEIGHT_RATIOS,
                              left=LEFT_MARGIN, right=RIGHT_MARGIN,
                              bottom=BOTTOM_MARGIN, top=TOP_MARGIN, hspace=PANEL_HSPACE)
    observation_axis = figure.add_subplot(grid[0])
    covariance_axis = figure.add_subplot(grid[1])
    difference_axis = figure.add_subplot(grid[2])
    for source in DATA_SOURCES:
        if source["id"] in OBSERVATION_SOURCE_IDS:
            values = selected.loc[selected.source_id == source["id"]].set_index("year").reindex(years)
            observation_axis.plot(years, values.observation_variance_contribution,
                                  color=dataset_color(source["id"]), linewidth=style["line_width"],
                                  linestyle="--" if source["id"] == "source_2" else "-",
                                  label="HadISST" if source["id"] == "source_2" else "NOAA SST")
    observation_axis.axhline(0, color=".65", linewidth=style["reference_line_width"], linestyle=":", zorder=0)
    observation_axis.set_ylabel("Annual obs var.\ncontribution", fontsize=style["axis_label_size"])
    observation_axis.legend(loc="upper right", bbox_to_anchor=(1, 1.24), ncol=2,
                             frameon=False, fontsize=style["legend_size"],
                             handlelength=1.2, borderpad=.1, borderaxespad=.2)
    style_open_axes(observation_axis)
    observation_axis.tick_params(labelsize=style["tick_label_size"], labelbottom=False)
    observation_axis.set_xlim(years[0] - .5, years[-1] + .5)
    observation_axis.set_xticks(year_ticks)
    observation_axis.set_ylim(observation_limits)
    observation_axis.set_yticks(axis_ticks(observation_limits, OBSERVATION_TICK_STEP))
    observation_axis.grid(False)
    labels = [_wrap_source_label(source["label"]) for source in sources]
    x_edges = np.r_[years - .5, years[-1] + .5]
    y_edges = np.arange(len(DATA_SOURCES) + 1)
    for axis, matrix, cmap, title, colorbar_title in [
        (covariance_axis, covariances, COVARIANCE_CMAP,
         "(b) cov(pred, obs)", "cov(pred, obs)"),
        (difference_axis, differences, DIFFERENCE_CMAP,
         "(c) cov(pred, obs) − var(obs)", "cov − var(obs)"),
    ]:
        image = axis.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(matrix),
                                cmap=cmap, vmin=color_limits[0], vmax=color_limits[1], shading="flat")
        axis.set_facecolor("#D9D9D9")
        axis.set_ylim(len(DATA_SOURCES), 0)
        axis.set_yticks(np.arange(len(DATA_SOURCES)) + .5, labels)
        axis.set_xticks(year_ticks)
        axis.set_xlim(years[0] - .5, years[-1] + .5)
        axis.tick_params(axis="both", direction="out", labelsize=style["tick_label_size"],
                         length=2.2, width=.55, pad=1.8)
        axis.set_title(title, fontsize=style["panel_label_size"], fontweight="bold", loc="left", pad=3)
        style_open_axes(axis)
        axis.grid(False)
        position = axis.get_position()
        colorbar_axis = figure.add_axes([RIGHT_MARGIN + .015, position.y0,
                                         style["colorbar_width"], position.height])
        colorbar = figure.colorbar(image, cax=colorbar_axis)
        colorbar.set_ticks(axis_ticks(color_limits, COLOR_LIMIT_STEP))
        colorbar.ax.tick_params(labelsize=style["colorbar_tick_size"], length=2, width=.55, pad=1.5)
        colorbar.set_label(colorbar_title, fontsize=style["colorbar_label_size"], labelpad=3)
        colorbar.ax.axhline(0, color=".30", linewidth=.4, linestyle=":")
    covariance_axis.tick_params(labelbottom=False)
    observation_axis.set_title("(a) Obs variance contribution", loc="left",
                                fontsize=style["panel_label_size"], fontweight="bold", pad=3)
    difference_axis.set_xlabel("Verification year", fontsize=style["axis_label_size"])
    figure.text(.5, .020, f"{window_id.replace('_', '–')}; lead {lead} months",
                ha="center", va="center", fontsize=style["legend_size"])
    save_figure(figure, f"G_covariance_heatmaps_{window_id}_lead{lead:02d}",
                axes=[covariance_axis, difference_axis],
                metrics={"lead": lead, "window": window_id,
                         "normalization": "window-specific evaluation means and total paired months",
                         "observation_reference": "each source row uses its own observed variance",
                         "contribution_color_limits": color_limits})
    plt.close(figure)


def prepare_monthly_observed_indices(windows, leads):
    """Retain all 360 context months and flag the actual evaluated target months."""
    forecasts = load_forecasts(windows=windows, leads=leads, sources=DATA_SOURCES, common_months=True)
    indices = {source["id"]: load_observed_index(source) for source in DATA_SOURCES}
    for source in DATA_SOURCES:
        validate_observed_months(forecasts.loc[forecasts.source_id == source["id"]], indices[source["id"]])
    rows = []
    for start, end in windows:
        months = pd.period_range(f"{start}-01", f"{end}-12", freq="M")
        for lead in leads:
            selected = forecasts.loc[(forecasts.window_id == f"{start}_{end}") & (forecasts.lead == lead)]
            for source_id in OBSERVATION_SOURCE_IDS:
                values = indices[source_id].reindex(months)
                if len(values) != 360 or not np.isfinite(values.to_numpy()).all():
                    raise ValueError("Each observed context panel requires 360 finite consecutive months.")
                source = next(source for source in DATA_SOURCES if source["id"] == source_id)
                targets = pd.DatetimeIndex(selected.loc[selected.source_id == source_id, "target_date"]).to_period("M")
                for paired_source in DATA_SOURCES:
                    if paired_source["observation"] == source["observation"]:
                        paired_targets = pd.DatetimeIndex(selected.loc[selected.source_id == paired_source["id"], "target_date"]).to_period("M")
                        if not paired_targets.equals(targets):
                            raise ValueError("Shared observed panels require identical evaluation dates.")
                evaluated = months.isin(targets)
                rows.extend({"window_id": f"{start}_{end}", "observation": source["observation"],
                             "source_id": source_id, "lead": lead, "month": str(month),
                             "month_offset": offset, "observed_nino34": float(value),
                             "is_evaluation_month": bool(is_evaluated)}
                            for offset, (month, value, is_evaluated) in enumerate(zip(months, values, evaluated)))
    return pd.DataFrame(rows)


def annual_matrix(annual, window, lead, column):
    """Keep every calendar year; absent evaluation years stay missing, not zero."""
    years, _ = window_year_axis(f"{window[0]}_{window[1]}")
    sources = list(reversed(DATA_SOURCES)) if REVERSE_HEATMAP_SOURCE_ORDER else DATA_SOURCES
    selected = annual.loc[(annual.window_id == f"{window[0]}_{window[1]}") & (annual.lead == lead)]
    matrix = np.asarray([selected.loc[selected.source_id == source["id"]].set_index("year").reindex(years)[column]
                         for source in sources], dtype=float)
    return matrix, sources


def evaluation_month_bounds(observed, window, lead):
    """Return real target-month edges, checking both observed products agree."""
    selected = observed.loc[(observed.window_id == f"{window[0]}_{window[1]}")
                            & (observed.lead == lead) & observed.is_evaluation_month]
    reference = None
    for source_id in OBSERVATION_SOURCE_IDS:
        offsets = selected.loc[selected.source_id == source_id, "month_offset"].sort_values().to_numpy()
        if not len(offsets) or not np.array_equal(offsets, np.arange(offsets[0], offsets[-1] + 1)):
            raise ValueError("The observed panel requires consecutive evaluated target months.")
        if reference is not None and not np.array_equal(offsets, reference):
            raise ValueError("NOAA and HadISST evaluation dates differ.")
        reference = offsets
    return float(reference[0]), float(reference[-1] + 1)


def draw_paper_heatmap(axis, annual, window, lead, column, color_limits, cmap, month_bounds):
    matrix, sources = annual_matrix(annual, window, lead, column)
    year_edges = np.arange(matrix.shape[1] + 1) * 12
    visible_columns = np.flatnonzero((year_edges[:-1] < month_bounds[1])
                                    & (year_edges[1:] > month_bounds[0]))
    visible_edges = np.clip(year_edges[visible_columns[0]:visible_columns[-1] + 2], *month_bounds)
    image = axis.pcolormesh(visible_edges, np.arange(len(sources) + 1),
                            np.ma.masked_invalid(matrix[:, visible_columns]), cmap=cmap,
                            vmin=color_limits[0], vmax=color_limits[1], shading="flat")
    # Keep the original annual sums and bin edges; crop only the displayed range.
    first_year = window[0] + int(month_bounds[0] // 12)
    last_year = window[0] + int((month_bounds[1] - 1) // 12)
    years = sorted(set([first_year, last_year] + list(range(window[0] + 5, last_year, 5))))
    tick_positions = [max(month_bounds[0], (year - window[0]) * 12)
                      + (min(month_bounds[1], (year - window[0] + 1) * 12)
                         - max(month_bounds[0], (year - window[0]) * 12)) / 2 for year in years]
    axis.set(xlim=month_bounds, ylim=(len(sources), 0),
             xticks=tick_positions, xticklabels=years,
             yticks=np.arange(len(sources)) + .5,
             # Keep the full shared names; baseline Pac avoids an unreadable
             # reduced subscript when this tall figure is placed in the paper.
             yticklabels=[source["label"].replace(r"$_{\mathrm{Pac}}$", " Pac") for source in sources])
    axis.set_facecolor("#D9D9D9")
    axis.tick_params(labelsize=PAPER_FONT_SIZE, length=2, width=.5, pad=1.5)
    axis.tick_params(axis="y", labelsize=PAPER_SOURCE_LABEL_SIZE)
    axis.grid(False)
    style_open_axes(axis)
    return image


def add_paper_colorbar(figure, image, color_limits, label):
    colorbar_axis = figure.add_axes([.885, .26, .012, .46])
    colorbar = figure.colorbar(image, cax=colorbar_axis)
    colorbar.set_ticks(axis_ticks(color_limits, COLOR_LIMIT_STEP))
    colorbar.ax.tick_params(labelsize=PAPER_FONT_SIZE, length=2, width=.5, pad=2)
    colorbar.set_label(label, fontsize=PAPER_FONT_SIZE + .5, labelpad=5)
    return colorbar_axis


def plot_five_window_covariance(annual, observed, lead, color_limits):
    """Align evaluated monthly observations above unchanged annual covariance terms."""
    figure = plt.figure(figsize=(mm_to_inches(PAPER_FIGURE_WIDTH_MM), mm_to_inches(PAPER_FIGURE_HEIGHT_MM)))
    outer = figure.add_gridspec(len(WINDOWS), 1, left=PAPER_LEFT_MARGIN, right=PAPER_RIGHT_MARGIN,
                                bottom=.050, top=.955, hspace=.13)
    evaluated_observed = observed.loc[observed.is_evaluation_month]
    index_limits = expanded_limits(evaluated_observed.observed_nino34, OBSERVED_INDEX_Y_LIMITS,
                                   OBSERVED_INDEX_TICK_STEP, symmetric=True)
    observation_axes, heatmap_axes = [], []
    legend_handles = []
    for panel, window in enumerate(WINDOWS):
        grid = outer[panel].subgridspec(2, 1, height_ratios=(.16, .84), hspace=.09)
        observation_axis = figure.add_subplot(grid[0])
        covariance_axis = figure.add_subplot(grid[1], sharex=observation_axis)
        selected = evaluated_observed.loc[(evaluated_observed.window_id == f"{window[0]}_{window[1]}")
                                          & (evaluated_observed.lead == lead)]
        month_bounds = evaluation_month_bounds(observed, window, lead)
        for source_id in OBSERVATION_SOURCE_IDS:
            values = selected.loc[selected.source_id == source_id].sort_values("month_offset")
            line, = observation_axis.plot(values.month_offset + .5, values.observed_nino34,
                                           color=dataset_color(source_id), linewidth=.8,
                                           linestyle="--" if source_id == "source_2" else "-",
                                           label="HadISST" if source_id == "source_2" else "NOAA")
            if panel == 0:
                legend_handles.append(line)
        observation_axis.axhline(0, color=".6", linewidth=.45, zorder=-1)
        observation_axis.set(xlim=month_bounds, ylim=index_limits, yticks=[index_limits[0], 0, index_limits[1]])
        observation_axis.set_ylabel("Niño3.4\n(°C)", fontsize=PAPER_FONT_SIZE, labelpad=2)
        position = observation_axis.get_position()
        figure.text(.020, position.y0 + position.height / 2,
                     f"({chr(97 + panel)})  {window[0]}–{window[1]}",
                     fontsize=PAPER_FONT_SIZE + 1.0, fontweight="bold", va="center")
        observation_axis.tick_params(labelsize=PAPER_FONT_SIZE, labelbottom=False, length=2, pad=1.5)
        style_open_axes(observation_axis)
        image = draw_paper_heatmap(covariance_axis, annual, window, lead,
                                  "prediction_observation_covariance_contribution", color_limits,
                                  COVARIANCE_CMAP, month_bounds)
        observation_axes.append(observation_axis)
        heatmap_axes.append(covariance_axis)
    figure.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(.635, .997),
                   ncol=2, frameon=False, fontsize=PAPER_FONT_SIZE + .2, handlelength=2, columnspacing=1.2)
    figure.text(.635, .018, "Verification year", ha="center", fontsize=PAPER_FONT_SIZE + .5)
    add_paper_colorbar(figure, image, color_limits, "Annual covariance contribution (°C²)")
    save_figure(figure, f"G_five_windows_observed_index_covariance_lead{lead:02d}",
                axes=observation_axes + heatmap_axes,
                comparable_groups={"column_groups": [[f"obs_{i}" for i in range(len(WINDOWS))],
                                                       [f"cov_{i}" for i in range(len(WINDOWS))]]})


def plot_five_window_differences(annual, observed, lead, color_limits):
    """Move source-specific covariance-minus-variance terms to one SI figure."""
    figure, axes = plt.subplots(len(WINDOWS), 1,
                                figsize=(mm_to_inches(PAPER_FIGURE_WIDTH_MM), mm_to_inches(SI_FIGURE_HEIGHT_MM)))
    figure.subplots_adjust(left=PAPER_LEFT_MARGIN, right=PAPER_RIGHT_MARGIN,
                            bottom=.065, top=.96, hspace=.43)
    for panel, (axis, window) in enumerate(zip(axes, WINDOWS)):
        image = draw_paper_heatmap(axis, annual, window, lead,
                                  "covariance_minus_observation_variance_contribution", color_limits,
                                  DIFFERENCE_CMAP, evaluation_month_bounds(observed, window, lead))
        axis.set_title(f"({chr(97 + panel)})  {window[0]}–{window[1]}", loc="left",
                       fontsize=PAPER_FONT_SIZE + 1.0, fontweight="bold", pad=4)
    figure.text(.635, .024, "Verification year", ha="center", fontsize=PAPER_FONT_SIZE + .5)
    add_paper_colorbar(figure, image, color_limits, "Annual covariance − observed variance (°C²)")
    save_figure(figure, f"G_five_windows_covariance_minus_observed_variance_lead{lead:02d}", axes=list(axes))


def main():
    configure_publication_style()
    annual, totals = compute_all_contributions(windows=SELECTED_WINDOWS, leads=LEADS, sources=DATA_SOURCES)
    scales = comparison_scales(annual)
    if EXPORT_ANNUAL_TABLES:
        save_table(annual, "G_annual_heatmap_values")
        save_table(totals, "G_window_totals")
    if EXPORT_PER_WINDOW_THREE_PANEL:
        for start, end in WINDOWS:
            for lead in LEADS:
                plot_window_heatmaps(annual, f"{start}_{end}", lead, scales)
    if EXPORT_PAPER_COMPOSITE or EXPORT_SI_DIFFERENCE:
        observed = prepare_monthly_observed_indices(SELECTED_WINDOWS, LEADS)
    if EXPORT_PAPER_COMPOSITE:
        for lead in LEADS:
            plot_five_window_covariance(annual, observed, lead, scales[1])
            save_table(observed.loc[observed.lead == lead], f"G_five_windows_observed_indices_lead{lead:02d}")
    if EXPORT_SI_DIFFERENCE:
        for lead in LEADS:
            plot_five_window_differences(annual, observed, lead, scales[1])


if __name__ == "__main__":
    main()
