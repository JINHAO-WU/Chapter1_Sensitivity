"""Plot paired Niño3.4 skill and spread by calendar target month."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from A_basic_sources import FIGURE_ROOT
from B_plot_lead_correlation import MIN_SAMPLES, REFERENCE_R
from I_2_plot_nino34_variant_time_series import (
    OBSERVATION_COLOR,
    OBSERVATION_LABEL,
    SOURCE_TITLES,
    STD_DDOF,
    WINDOWS,
    load_paired_forecasts,
    prediction_color,
    plt,
    source_groups_for_window,
)
from lib.analysis_output import check_output_paths, save_table, table_output_path
from lib.comparison_axes import axis_ticks, expanded_limits
from matplotlib.lines import Line2D
from lib.plot_style import (
    configure_publication_style,
    figure_output_paths,
    save_publication_figure,
    style_open_axes,
)


# =============================================================================
# Configuration
# =============================================================================
FIGURE_DIR = FIGURE_ROOT / "I_3_target_month_correlation_and_std"
LEAD = 12
TARGET_MONTHS = tuple(range(1, 13))
TARGET_MONTH_LABELS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
FIGURE_SIZE = (9.2, 4.55)


def calculate_monthly_metrics(monthly, plotted_sources):
    """Score paired forecasts for each target calendar month across years."""
    records = []
    for source_id in plotted_sources:
        source = monthly.loc[monthly.source_id.eq(source_id)]
        for month in TARGET_MONTHS:
            group = source.loc[source.target_month.eq(month)]
            observed_std = group.real.std(ddof=STD_DDOF)
            predicted_std = group.pred.std(ddof=STD_DDOF)
            r = np.nan
            if len(group) >= MIN_SAMPLES and observed_std > 0 and predicted_std > 0:
                r = group.pred.corr(group.real)
            records.append({
                "window_id": source.window_id.iloc[0],
                "lead": LEAD,
                "source_id": source_id,
                "variant": SOURCE_TITLES[source_id],
                "observation": source.observation.iloc[0],
                "target_month": month,
                "n_samples": len(group),
                "r": r,
                "prediction_std_C": predicted_std,
                "observation_std_C": observed_std,
                "std_ddof": STD_DDOF,
            })
    return pd.DataFrame.from_records(records)


def make_figure(metrics, window, source_groups):
    configure_publication_style()
    plotted_sources = tuple(source for group in source_groups for source in group)
    figure, axes = plt.subplots(
        len(source_groups), 2, figsize=FIGURE_SIZE, sharex=True, sharey="col", squeeze=False,
    )
    figure.subplots_adjust(left=.074, right=.981, bottom=.135, top=.79, wspace=.14, hspace=.29)
    figure.text(.074, .962, f"{window[0]}–{window[1]}  |  Lead {LEAD}", va="center", fontsize=12)
    figure.legend(
        handles=[
            Line2D([], [], color=prediction_color(source_id), label=f"SST ({SOURCE_TITLES[source_id]})")
            for sources in source_groups for source_id in sources
        ] + [Line2D([], [], color=OBSERVATION_COLOR, label=OBSERVATION_LABEL)],
        loc="center", bbox_to_anchor=(.5, .903), ncol=len(plotted_sources) + 1, frameon=False, borderaxespad=0,
        fontsize=8, handlelength=1.8, columnspacing=1.2,
    )
    axes[0, 0].set_title("Pearson correlation", pad=13, fontweight="bold")
    axes[0, 1].set_title("Standard deviation (°C)", pad=13, fontweight="bold")

    r_limits = expanded_limits(metrics.r, (0.0, 0.8), 0.2)
    std_limits = expanded_limits(
        metrics[["prediction_std_C", "observation_std_C"]], (0.0, 1.4), 0.2,
    )
    for row, sources in enumerate(source_groups):
        r_axis, std_axis = axes[row]
        baseline = sources[0]
        observation_metrics = metrics.loc[metrics.source_id.eq(baseline)]

        r_axis.axhline(REFERENCE_R, color=".65", linewidth=.8, zorder=1)
        r_axis.set(ylim=r_limits, yticks=axis_ticks(r_limits, .25))
        r_axis.text(1, 1.025, SOURCE_TITLES[baseline], transform=r_axis.transAxes,
                    ha="right", va="bottom", fontsize=9, fontweight="bold")

        std_axis.plot(observation_metrics.target_month, observation_metrics.observation_std_C,
                      color=OBSERVATION_COLOR, linewidth=1.1)
        std_axis.set(ylim=std_limits, yticks=axis_ticks(std_limits, .4))

        for source_id in sources:
            group = metrics.loc[metrics.source_id.eq(source_id)]
            color = prediction_color(source_id)
            r_axis.plot(group.target_month, group.r, color=color, marker="o",
                        markersize=2.8, linewidth=1.3, zorder=3)
            std_axis.plot(group.target_month, group.prediction_std_C, color=color,
                          linewidth=1.3)

        for col, axis in enumerate(axes[row]):
            style_open_axes(axis)
            axis.grid(axis="x", visible=False)
            axis.tick_params(labelsize=8)
            axis.text(0, 1.025, f"({chr(97 + 2 * row + col)})", transform=axis.transAxes,
                      va="bottom", fontweight="bold", fontsize=8)

    for axis in axes[-1]:
        axis.set_xlim(TARGET_MONTHS[0] - .4, TARGET_MONTHS[-1] + .4)
        axis.set_xticks(TARGET_MONTHS, TARGET_MONTH_LABELS)
        axis.set_xlabel("Target month", fontsize=10, labelpad=6)
    return figure


def plot_window(window):
    start, end = window
    window_id = f"{start}_{end}"
    source_groups = source_groups_for_window(window)
    plotted_sources = tuple(source for group in source_groups for source in group)
    stem = f"I_3_target_month_correlation_and_std_{window_id}_lead{LEAD:02d}"
    monthly = load_paired_forecasts(window, leads=(LEAD,))
    metrics = calculate_monthly_metrics(monthly.assign(target_month=monthly.target_date.dt.month), plotted_sources)
    paths = figure_output_paths(FIGURE_DIR / stem)
    check_output_paths([*paths, table_output_path(stem)])
    figure = make_figure(metrics, window, source_groups)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    save_publication_figure(figure, paths, bbox_inches=None)
    save_table(metrics, stem)
    plt.close(figure)
    print(f"Saved {stem}")


def main():
    for window in WINDOWS:
        plot_window(window)


if __name__ == "__main__":
    main()
