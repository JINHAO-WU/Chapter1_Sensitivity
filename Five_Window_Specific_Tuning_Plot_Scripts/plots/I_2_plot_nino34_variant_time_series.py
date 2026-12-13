"""Compare fixed-lead Niño3.4 time series with lead-dependent skill and spread."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from A_basic_sources import (
    FIGURE_ROOT, FORECAST_MONTHS, MAIN_WINDOW, PREDICTIONS_ROOT, SELECTED_WINDOWS,
    USE_DETRENDED_TARGETS, get_dl_sources, load_forecasts,
)
from B_plot_lead_correlation import REFERENCE_R, average_monthly_forecasts, calculate_lead_metrics
from I_1_plot_NOAA_HadISST_20CMIP6_skill_gain import get_comparison_source_pairs
from lib.analysis_output import check_output_paths, save_table, table_output_path
from lib.comparison_axes import correlation_limits, expanded_limits
from lib.plot_style import (
    configure_publication_style,
    dataset_color,
    figure_output_paths,
    save_publication_figure,
    style_open_axes,
)


# =============================================================================
# Configuration
# =============================================================================
FIGURE_DIR = FIGURE_ROOT / "I_2_nino34_variant_time_series"
WINDOWS = SELECTED_WINDOWS if USE_DETRENDED_TARGETS else (MAIN_WINDOW,)
TIME_SERIES_LEADS = (6, 12) if USE_DETRENDED_TARGETS else (6,)
LEADS = tuple(range(1, FORECAST_MONTHS + 1))
SOURCE_TITLES = {
    "source_1": "NOAA",
    "source_2": "HadISST",
    "source_10": "NOAA+20CMIP6",
    "HadI_20CMIP6": "HadISST+20CMIP6",
}
SOURCE_GROUPS = (("source_1", "source_10"), ("source_2", "HadI_20CMIP6"))
PLOTTED_SOURCES = tuple(source for group in SOURCE_GROUPS for source in group)
OBSERVATION_LABEL = "Detrended observation" if USE_DETRENDED_TARGETS else "Observation"
STD_DDOF = 1
FIGURE_SIZE = (12, 5.2)
OBSERVATION_COLOR = "#1A1A1A"
NOAA_PREDICTION_COLOR = "#0072B2"
HADISST_AUGMENTED_COLOR = "#009E73"
LEAD_REFERENCE_COLOR = "#888888"


def source_groups_for_window(window):
    """Include HadISST+20CMIP6 whenever its prediction pickle exists for this window."""
    hadisst_20 = PREDICTIONS_ROOT / "HadI_20CMIP6" / f"{window[0]}_{window[1]}.pickle"
    if hadisst_20.is_file():
        return (("source_1", "source_10"), ("source_2", "HadI_20CMIP6"))
    return (("source_1", "source_10"), ("source_2",))


def prediction_color(source_id):
    if source_id == "source_1":
        return NOAA_PREDICTION_COLOR
    if source_id == "HadI_20CMIP6":
        return HADISST_AUGMENTED_COLOR
    return dataset_color(source_id)


def calculate_correlation_and_std(monthly):
    """Compute overall skill and spread for the same paired months at each lead."""
    metrics = calculate_lead_metrics(monthly, leads=LEADS)
    keys = ["window_id", "source_id", "lead"]
    spread = (
        monthly.groupby(keys)[["pred", "real"]]
        .std(ddof=STD_DDOF)
        .rename(columns={"pred": "prediction_std_C", "real": "observation_std_C"})
        .reset_index()
    )
    metrics = metrics.merge(spread, on=keys, validate="one_to_one")
    metrics["std_ddof"] = STD_DDOF
    return metrics.drop(columns="mse").sort_values(keys)


def make_figure(paired, metrics, window, lead, source_groups):
    configure_publication_style()
    plotted_sources = tuple(source for group in source_groups for source in group)
    figure, axes = plt.subplots(
        len(source_groups), 3, figsize=FIGURE_SIZE, sharex="col", sharey="col",
        gridspec_kw={"width_ratios": (2.15, 1, 1)}, squeeze=False,
    )
    figure.subplots_adjust(left=.074, right=.981, bottom=.135, top=.845, wspace=.14, hspace=.29)
    figure.text(.074, .962, f"{window[0]}–{window[1]}", va="center", fontsize=12)
    figure.legend(
        handles=[
            Line2D([], [], color=prediction_color(source_id), label=f"SST ({SOURCE_TITLES[source_id]})")
            for sources in source_groups for source_id in sources
        ] + [Line2D([], [], color=OBSERVATION_COLOR, label=OBSERVATION_LABEL)],
        loc="center", bbox_to_anchor=(.60, .962), ncol=len(plotted_sources) + 1, frameon=False, borderaxespad=0,
        fontsize=8, handlelength=1.8, columnspacing=1.2,
    )
    axes[0, 0].set_title(f"Lead {lead} time series", pad=13, fontweight="bold")
    axes[0, 1].set_title("Pearson correlation", pad=13, fontweight="bold")
    axes[0, 2].set_title("Standard deviation (°C)", pad=13, fontweight="bold")

    time_limits = expanded_limits(paired[["pred", "real"]], (-1.0, 1.0), 1.0, symmetric=True)
    r_limits = correlation_limits(metrics)
    std_limits = expanded_limits(
        metrics[["prediction_std_C", "observation_std_C"]], (0.0, 0.25), 0.25
    )

    for row, sources in enumerate(source_groups):
        time_axis, r_axis, std_axis = axes[row]
        baseline = sources[0]
        observation = paired.loc[paired.source_id.eq(baseline)]
        observation_metrics = metrics.loc[metrics.source_id.eq(baseline)]

        time_axis.axhline(0, color=".70", linewidth=.6)
        time_axis.plot(observation.target_date, observation.real, color=OBSERVATION_COLOR,
                       linestyle="-", linewidth=1.05)
        time_axis.set_ylim(time_limits)
        time_axis.text(1, 1.025, SOURCE_TITLES[baseline], transform=time_axis.transAxes,
                       ha="right", va="bottom", fontsize=9, fontweight="bold")

        r_axis.axhline(0, color=".75", linewidth=.6, zorder=0)
        r_axis.axhline(REFERENCE_R, color=".65", linewidth=.8, zorder=0)
        r_axis.set_ylim(r_limits)
        std_axis.plot(observation_metrics.lead, observation_metrics.observation_std_C,
                      color=OBSERVATION_COLOR, linestyle="-", linewidth=1.1)
        std_axis.set_ylim(std_limits)

        for source_id in sources:
            color = prediction_color(source_id)
            forecast = paired.loc[paired.source_id.eq(source_id)]
            lead_metrics = metrics.loc[metrics.source_id.eq(source_id)]
            time_axis.plot(forecast.target_date, forecast.pred, color=color,
                           linewidth=1.3)
            r_axis.plot(lead_metrics.lead, lead_metrics.r, color=color,
                        linewidth=1.3, marker="o", markersize=2.8)
            std_axis.plot(lead_metrics.lead, lead_metrics.prediction_std_C, color=color,
                          linewidth=1.3)

        for col, axis in enumerate(axes[row]):
            style_open_axes(axis)
            axis.tick_params(labelsize=8)
            axis.grid(axis="x", visible=False)
            axis.text(0, 1.025, f"({chr(97 + 3 * row + col)})", transform=axis.transAxes,
                      va="bottom", fontweight="bold", fontsize=8)
        for axis in (r_axis, std_axis):
            axis.axvline(lead, color=LEAD_REFERENCE_COLOR, linewidth=.8, zorder=1)

    time_axis = axes[-1, 0]
    time_axis.set_xlim(paired.target_date.min(), paired.target_date.max())
    time_axis.xaxis.set_major_locator(mdates.YearLocator(5))
    time_axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    time_axis.set_xlabel("Target month", fontsize=10, labelpad=6)
    figure.supylabel("Niño3.4 (°C)", x=.022, fontsize=10)
    lead_ticks = [tick for tick in LEADS if tick in (min(LEADS), max(LEADS), lead) or tick % 3 == 0]
    for axis in axes[-1, 1:]:
        axis.set(xlim=(min(LEADS) - .5, max(LEADS) + .5), xticks=lead_ticks)
        axis.set_xlabel("Forecast lead (months)", fontsize=10, labelpad=6)
    return figure


def load_paired_forecasts(window, leads=LEADS):
    source_groups = source_groups_for_window(window)
    plotted_sources = tuple(source for group in source_groups for source in group)
    sources = [source for source in get_dl_sources() if source["id"] in plotted_sources]
    if "HadI_20CMIP6" in plotted_sources:
        hadisst_augmented = get_comparison_source_pairs()[-1][1]
        sources.append({**hadisst_augmented, "label": "SST (HadISST+20CMIP6)"})
    forecasts = load_forecasts(windows=(window,), leads=leads, sources=sources, common_months=True)
    monthly = average_monthly_forecasts(forecasts)
    monthly = monthly.loc[monthly.source_id.isin(plotted_sources)].copy()
    observations = {source["id"]: source["observation"] for source in sources}
    monthly["observation"] = monthly.source_id.map(observations)
    for baseline, *augmented_sources in source_groups:
        comparison_columns = ["lead", "target_date", "observation", "real"]
        baseline_observations = monthly.loc[
            monthly.source_id.eq(baseline), comparison_columns
        ].sort_values(["lead", "target_date"]).reset_index(drop=True)
        for source_id in augmented_sources:
            augmented_observations = monthly.loc[
                monthly.source_id.eq(source_id), comparison_columns
            ].sort_values(["lead", "target_date"]).reset_index(drop=True)
            if not baseline_observations.equals(augmented_observations):
                raise ValueError(f"{baseline} and {source_id} do not share the same paired observations.")
    if set(monthly.source_id) != set(plotted_sources):
        raise ValueError(f"Missing paired forecasts for {window}.")
    return monthly


def plot_window(window):
    source_groups = source_groups_for_window(window)
    plotted_sources = tuple(source for group in source_groups for source in group)
    monthly = load_paired_forecasts(window)
    metrics = calculate_correlation_and_std(monthly)
    observations = monthly.drop_duplicates("source_id").set_index("source_id").observation
    metrics["observation"] = metrics.source_id.map(observations)

    columns = ["window_id", "lead", "source_id", "label", "target_date", "pred", "real", "observation"]
    start, end = window
    for lead in TIME_SERIES_LEADS:
        paired = monthly.loc[monthly.lead.eq(lead), columns].sort_values(["source_id", "target_date"])
        if set(paired.source_id) != set(plotted_sources):
            raise ValueError(f"Missing paired months for {window} at lead {lead}.")
        stem = f"I_2_nino34_variant_time_series_{start}_{end}_lead{lead:02d}"
        paths = figure_output_paths(FIGURE_DIR / stem)
        check_output_paths([*paths, table_output_path(stem), table_output_path(f"{stem}_lead_metrics")])
        figure = make_figure(paired, metrics, window, lead, source_groups)
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        save_publication_figure(figure, paths, bbox_inches=None)
        save_table(paired, stem)
        save_table(metrics, f"{stem}_lead_metrics")
        plt.close(figure)
        print(f"Saved {stem}")


def main():
    if any(lead not in LEADS for lead in TIME_SERIES_LEADS):
        raise ValueError("Time-series leads must be in the diagnostic lead range.")
    for window in WINDOWS:
        plot_window(window)


if __name__ == "__main__":
    main()
