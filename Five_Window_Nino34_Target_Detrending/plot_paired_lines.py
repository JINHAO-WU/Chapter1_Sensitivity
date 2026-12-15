"""Compare target-detrended against original-target Chapter 1 forecasts for the same configuration and window."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
for _path in (_HERE.parent, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from combined_config import FIGURES, INPUT_MONTHS, LEADS, STATUS, TABLES, WINDOWS
from compare_archive import write_csv
from Five_Window_Specific_Tuning_Plot_Scripts.lib.plot_style import (
    configure_publication_style, figure_output_paths, save_publication_figure, style_open_axes,
)


# Configuration
OUTPUT_FOLDER = "paired_line_comparison"
FIGURE_DPI = 600
FIGURE_SIZE_INCH = (8.6, 9.4)
LEAD_TICKS = (1, 3, 6, 9, 12, 15, 18)
BASELINE = ("chapter1", "Chapter 1 baseline", {"color": "#454545", "linestyle": "--", "linewidth": 1.15})
TARGET_DETRENDED = ("target_detrended_native", "Target-detrended", {"color": "#0072B2", "linestyle": "-", "linewidth": 1.45})
SCORE_COLUMNS = {"pearson_r": "Pearson correlation", "rmse_C": "RMSE (°C)"}
PAIR_KEYS = ["configuration", "start_year", "end_year", "lead"]
PAIRED_NOTE = "Retrospective tuning windows · Matched target months · Each experiment on its own target scale"
SOURCES = {
    "NOAA": "NOAA",
    "HadISST": "HadISST",
    "NOAA_PO": "NOAA Pacific",
    "NOAA_OHC": "NOAA + OHC300",
    "NOAA_10MIROC6": "NOAA + 10 MIROC6",
    "NOAA_10MIROC6_10CanESM5": "NOAA + 10 MIROC6 + 10 CanESM5",
    "10CMIP6": "10 CMIP6",
    "NOAA_10CMIP6": "NOAA + 10 CMIP6",
    "NOAA_10CMIP6_TL": "10 CMIP6 → NOAA (TL)",
    "NOAA_20CMIP6": "NOAA + 20 CMIP6",
}


def select_window(metrics, window):
    return metrics.loc[metrics.start_year.eq(window[0]) & metrics.end_year.eq(window[1])]


def save_figure(figure, name, scores, axes):
    destination = FIGURES / OUTPUT_FOLDER
    destination.mkdir(parents=True, exist_ok=True)
    save_publication_figure(figure, figure_output_paths(destination / name), dpi=FIGURE_DPI, bbox_inches=None)
    # Preserve the DT01 names consumed by the archived paired-figure tables.
    legacy = scores.rename(columns=lambda col: col.replace("target_detrended_", "DT01_"))
    write_csv(TABLES / "figure_data" / f"{name}.csv", legacy)
    plt.close(figure)


def source_data():
    metrics = pd.read_csv(TABLES / "lead_metrics.csv", float_precision="round_trip")
    score_columns = [f"{series}_{score}" for series, _, _ in (BASELINE, TARGET_DETRENDED) for score in SCORE_COLUMNS]
    if metrics.duplicated(PAIR_KEYS).any() or set(metrics.configuration) - SOURCES.keys():
        raise ValueError("Unexpected or duplicate configurations, windows, or leads in the paired table")
    if set(zip(metrics.start_year, metrics.end_year)) - set(WINDOWS):
        raise ValueError("The paired table contains an unexpected window")
    for group in metrics.groupby(PAIR_KEYS[:-1], sort=False)["lead"]:
        identity, leads = group
        if sorted(leads) != list(range(1, LEADS + 1)):
            raise ValueError(f"Incomplete lead pairing for {identity}")
    if not metrics.n_months.eq(30 * 12 - INPUT_MONTHS - LEADS).all():
        raise ValueError("Scores must use the same paired target-month count at every lead")
    changes = [f"target_detrended_change_{score}" for score in SCORE_COLUMNS]
    return metrics[["batch", *PAIR_KEYS, "observation", "n_months", *score_columns, *changes]]


def metric_limits(scores):
    series_r = scores[["chapter1_pearson_r", "target_detrended_native_pearson_r"]].to_numpy()
    finite_r = series_r[np.isfinite(series_r)]
    low_r = min(-0.05, np.floor(finite_r.min() * 20) / 20) if finite_r.size else -0.05
    series_rmse = scores[["chapter1_rmse_C", "target_detrended_native_rmse_C"]].to_numpy()
    return {
        "pearson_r": (max(-1, low_r), 1.025),
        "rmse_C": (max(0, np.floor(series_rmse.min() * 10) / 10), np.ceil(series_rmse.max() * 10) / 10),
    }


def draw_panel(axis, data, score, limits, show_lead_ticks):
    axis.set(xlim=(0.65, LEADS + 0.35), ylim=limits, xticks=LEAD_TICKS)
    axis.yaxis.set_major_locator(MultipleLocator(0.2))
    axis.grid(False, axis="x")
    axis.tick_params(labelsize=8, labelbottom=show_lead_ticks)
    style_open_axes(axis)
    if data.empty:
        axis.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        axis.patch.set_visible(False)
        axis.spines["left"].set_visible(False)
        axis.spines["bottom"].set_visible(False)
        axis.grid(False)
        return
    for series, _, line_style in (TARGET_DETRENDED, BASELINE):
        axis.plot(data.lead, data[f"{series}_{score}"], **line_style)


def draw_configuration(case, scores, limits):
    figure, grid = plt.subplots(len(WINDOWS), len(SCORE_COLUMNS), figsize=FIGURE_SIZE_INCH)
    figure.subplots_adjust(left=0.19, right=0.97, bottom=0.09, top=0.86, hspace=0.39, wspace=0.25)
    present = scores.start_year.nunique()
    title = SOURCES[case]
    figure.suptitle(f"{title}  ·  {present}/{len(WINDOWS)} windows", y=0.966, fontsize=13)
    figure.legend(handles=[Line2D([], [], label=label, **style) for _, label, style in (BASELINE, TARGET_DETRENDED)],
                  loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=2, frameon=False,
                  fontsize=9, handlelength=2.4, columnspacing=2.3)

    last_available = max(row for row, window in enumerate(WINDOWS) if not select_window(scores, window).empty)
    for row, window in enumerate(WINDOWS):
        data = select_window(scores, window).sort_values("lead")
        for col, (score, heading) in enumerate(SCORE_COLUMNS.items()):
            axis = grid[row, col]
            draw_panel(axis, data, score, limits[score], show_lead_ticks=(row == last_available))
            if row == 0:
                axis.set_title(heading, fontsize=10, pad=9)
        left, right = [axis.get_position() for axis in grid[row]]
        row_center = (left.y0 + left.y1) * 0.5
        figure.text(left.x0 - 0.072, row_center, f"{window[0]}–{window[1]}",
                    fontsize=9, ha="right", va="center", fontweight="bold")
        if data.empty:
            figure.add_artist(Rectangle((left.x0, left.y0), right.x1 - left.x0, left.height,
                                        transform=figure.transFigure, facecolor="#f3f3f3", linewidth=0, zorder=-1))
            figure.text((left.x0 + right.x1) * 0.5, row_center, "No verified result for detrended targets",
                        fontsize=8.5, ha="center", va="center", color="0.28")

    figure.supxlabel("Forecast lead (months)", y=0.047, fontsize=10)
    figure.text(0.5, 0.021, PAIRED_NOTE, ha="center", fontsize=8, color="0.3")
    save_figure(figure, f"DT01_vs_Chapter1_{case}", scores, list(grid.flat))


def main():
    configure_publication_style()
    scores = source_data()
    if scores.empty:
        raise ValueError("No verified target-detrended and original-target pairs are available")
    limits = metric_limits(scores)
    for case in SOURCES:
        data = scores.loc[scores.configuration.eq(case)].sort_values(["start_year", "lead"])
        if not data.empty:
            draw_configuration(case, data, limits)
    print(f"Plotted {scores.configuration.nunique()} configurations and {len(scores) // LEADS} paired windows.")


if __name__ == "__main__":
    main()
