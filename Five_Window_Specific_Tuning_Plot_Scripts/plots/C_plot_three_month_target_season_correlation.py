"""Plot skill for rolling three-month target seasons from the same forecast."""

from pathlib import Path
import sys

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from A_basic_sources import FORECAST_MONTHS, MAIN_WINDOW, SELECTED_WINDOWS, USE_DETRENDED_TARGETS, load_forecasts
from C_plot_month_lead_correlation import (
    WINDOW_DATE_TITLE_PAD, WINDOW_TITLE_SIZE, calculate_month_lead_metrics,
    comparison_color_limits, make_figure,
)
from lib.analysis_output import save_figure


# User configuration
WINDOWS = SELECTED_WINDOWS if USE_DETRENDED_TARGETS else (MAIN_WINDOW,)
SEASON_MONTHS = 3
LEADS = list(range(1, FORECAST_MONTHS - SEASON_MONTHS + 2))
TARGET_SEASONS = {
    12: "DJF", 11: "NDJ", 10: "OND", 9: "SON", 8: "ASO", 7: "JAS",
    6: "JJA", 5: "MJJ", 4: "AMJ", 3: "MAM", 2: "FMA", 1: "JFM",
}


def average_target_seasons(forecasts):
    """Average complete consecutive target months within one forecast start."""
    forecast_start = forecasts.abs_month - forecasts.lead + 1
    keys = ["source_id", "window_id", "forecast_start"]
    ordered = forecasts.assign(forecast_start=forecast_start).sort_values([*keys, "lead"])
    same_forecast = ordered.groupby(keys, sort=False)
    value_columns = ["pred", "real"]
    values = ordered[value_columns].copy()
    complete = ordered.lead.isin(LEADS)
    for offset in range(1, SEASON_MONTHS):
        complete &= same_forecast.lead.shift(-offset).eq(ordered.lead + offset)
        values += same_forecast[value_columns].shift(-offset)
    seasons = ordered.loc[complete].copy()
    seasons[value_columns] = values.loc[complete] / SEASON_MONTHS
    return seasons


def plot_window(window):
    forecasts = load_forecasts(windows=(window,), common_months=True)
    seasons = average_target_seasons(forecasts)
    metrics = calculate_month_lead_metrics(seasons, month_mode="month", leads=LEADS)
    metrics["month_mode"] = "target_season_start_month"
    metrics.insert(metrics.columns.get_loc("lead"), "target_season", metrics.calendar_month.map(TARGET_SEASONS))
    metrics.loc[metrics.status == "insufficient_months", "status"] = "insufficient_seasons"
    figure, axes = make_figure(metrics, comparison_color_limits(metrics), leads=LEADS,
                               month_labels=TARGET_SEASONS, ylabel="Target season (3-month mean)",
                               xlabel="Lead to first month of target season (months)")
    start, end = window
    axes[1].set_title(f"{start}–{end}", loc="right", fontsize=WINDOW_TITLE_SIZE, pad=WINDOW_DATE_TITLE_PAD)
    stem = f"C_{start}_{end}_three_month_target_season_lead1-{max(LEADS)}_correlation"
    save_figure(figure, stem, metrics=metrics, axes=axes)


def main():
    for window in WINDOWS:
        plot_window(window)


if __name__ == "__main__":
    main()
