"""Compare target-detrended and independently tuned full-detrending hindcasts in the I2 layout."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

import experiment_config as cfg
from compare_with_target_detrended import lead_metrics, read_prediction
from shared_core.pipeline_utils import file_hash, read_json
from Five_Window_Specific_Tuning_Plot_Scripts.lib.plot_style import (
    configure_publication_style,
    save_publication_figure,
    style_open_axes,
)


# Configuration
SELECTED_LEADS = (6, 8, 11, 12)
PREDICTIONS = cfg.SST_ONLY_TUNED_DIR / "Predictions"
OUTPUT = cfg.SST_ONLY_TUNED_DIR / "figures" / "I_2_FullDetrend_vs_TargetDetrend"
LEAD_TICKS = (1, 3, 6, 9, 12, 15, 18)
DPI = 360
SERIES = {
    "observation": ("Observation", {"color": "#181818", "linewidth": 1.05}),
    "target_detrended": ("Target-detrended", {"color": "#656565", "linestyle": (0, (3, 2)), "linewidth": 1.05}),
    "full_detrended": ("Full-detrended (Optuna)", {"color": "#0072B2", "linewidth": 1.2}),
}


def read_paired_forecasts(product):
    old_path = cfg.target_detrended_paths(product)["prediction"]
    new_path, _, manifest_path = cfg.prediction_paths(product, PREDICTIONS)
    manifest = read_json(manifest_path)
    if (
        manifest["experiment"] != cfg.EXPERIMENT
        or manifest["product"] != product
        or manifest["window"] != list(cfg.WINDOW)
        or manifest["selection_method"] != f"{cfg.EXPERIMENT} Optuna TPE"
        or manifest["full_detrending_completed_trials"] != 1000
        or manifest["prediction_sha256"] != file_hash(new_path)
        or manifest["inputs"]["target_detrended_prediction"] != file_hash(old_path)
    ):
        raise ValueError(f"{product}: forecasts do not match the completed full-detrending Optuna manifest")
    old = read_prediction(old_path)
    new = read_prediction(new_path)
    dates = pd.DatetimeIndex(old["test_time_index"]).to_period("M")
    if not dates.equals(pd.DatetimeIndex(new["test_time_index"]).to_period("M")):
        raise ValueError(f"{product}: target-detrended and full-detrending target dates differ")
    np.testing.assert_array_equal(old["real_value"], new["real_value"])
    return dates, {
        "observation": np.asarray(old["real_value"], dtype=np.float64),
        "target_detrended": np.asarray(old["predict_value"], dtype=np.float64),
        "full_detrended": np.asarray(new["predict_value"], dtype=np.float64),
    }


def build_source_data():
    monthly_frames = []
    metric_rows = []
    for product in cfg.PRODUCTS:
        first_lead_months, values = read_paired_forecasts(product)
        for lead in range(1, cfg.LEADS + 1):
            series = {key: matrix[:, lead - 1] for key, matrix in values.items()}
            observed = series["observation"]
            month_data = {
                "product": product,
                "lead": lead,
                "target_month": (first_lead_months + lead - 1).to_timestamp(),
                **{f"{key}_C": value for key, value in series.items()},
            }
            if lead in SELECTED_LEADS:
                monthly_frames.append(pd.DataFrame(month_data))
            scores = {
                "product": product,
                "lead": lead,
                "samples": len(observed),
                "observation_sd_C": np.std(observed, ddof=1),
            }
            for method in ("target_detrended", "full_detrended"):
                stats = lead_metrics(observed, series[method])
                scores.update({f"{method}_{name}": value for name, value in stats.items()})
            metric_rows.append(scores)
    return pd.concat(monthly_frames, ignore_index=True), pd.DataFrame(metric_rows)


def plot_i2(selected_lead, months, scores, bound):
    figure, grid = plt.subplots(
        len(cfg.PRODUCTS), 3, figsize=(12, 5.1), squeeze=False,
        sharex="col", sharey="col", width_ratios=(2.2, 1, 1),
    )
    figure.subplots_adjust(left=0.083, right=0.978, bottom=0.17, top=0.765,
                           wspace=0.23, hspace=0.43)
    figure.text(0.083, 0.935, f"1996–2025  |  Lead {selected_lead}", fontsize=12, va="center")
    handles = [Line2D([], [], label=label, **style) for label, style in SERIES.values()]
    figure.legend(handles=handles, loc="center right", bbox_to_anchor=(0.978, 0.935),
                  frameon=False, ncol=3, handlelength=2.3, fontsize=9)
    figure.supylabel("Detrended Niño3.4 (°C)", x=0.019, fontsize=9.5)
    figure.text(0.5, 0.047, "Retrospective tuning window · 336 matched target months per lead",
                ha="center", fontsize=8, color="0.30")
    for axis, title in zip(grid[0], (f"Lead {selected_lead} time series", "Pearson correlation",
                                      "Standard deviation (°C)")):
        axis.set_title(title, fontsize=10, fontweight="bold", pad=19)

    for product, (time_axis, r_axis, sd_axis) in zip(cfg.PRODUCTS, grid):
        timeline = months[months["product"].eq(product) & months["lead"].eq(selected_lead)]
        profile = scores[scores["product"].eq(product)]
        time_axis.text(0.99, 1.045, f"{product}-only", transform=time_axis.transAxes,
                       ha="right", va="bottom", fontsize=8.5, fontweight="bold")
        for panel in (time_axis, r_axis, sd_axis):
            style_open_axes(panel)
            panel.grid(False, axis="x")
            panel.tick_params(labelsize=8)
        time_axis.axhline(0, color="0.70", linewidth=0.7, zorder=1)
        time_axis.set_ylim(-bound, bound)
        time_axis.yaxis.set_major_locator(MultipleLocator(1))
        for method in ("observation", "full_detrended", "target_detrended"):
            time_axis.plot(timeline["target_month"], timeline[f"{method}_C"], **SERIES[method][1])

        r_axis.axhline(0.5, color="0.64", linewidth=0.7, zorder=1)
        for panel in (r_axis, sd_axis):
            panel.axvline(selected_lead, color="0.64", linewidth=0.75, zorder=1)
        r_axis.set_ylim(0, 1.025)
        r_axis.yaxis.set_major_locator(MultipleLocator(0.25))
        sd_axis.set_ylim(0, 1.2)
        sd_axis.yaxis.set_major_locator(MultipleLocator(0.4))
        sd_axis.plot(profile["lead"], profile["observation_sd_C"], **SERIES["observation"][1])
        for method in ("full_detrended", "target_detrended"):
            r_axis.plot(profile["lead"], profile[f"{method}_pearson_r"], marker="o",
                        markersize=2.5, **SERIES[method][1])
            sd_axis.plot(profile["lead"], profile[f"{method}_prediction_sd_C"], **SERIES[method][1])

    # Use one target-date range and one vertical scale across the selected figures.
    time_axis = grid[-1, 0]
    time_axis.set_xlim(months["target_month"].min(), months["target_month"].max())
    time_axis.xaxis.set_major_locator(mdates.YearLocator(5))
    time_axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    time_axis.set_xlabel("Target month", fontsize=9.5)
    for axis in grid[-1, 1:]:
        axis.set(xlim=(0.65, cfg.LEADS + 0.35), xticks=LEAD_TICKS)
        axis.set_xlabel("Forecast lead (months)", fontsize=9.5)

    stem = f"I_2_{cfg.EXPERIMENT}_vs_Target_Detrended_{cfg.WINDOW_NAME}_lead{selected_lead:02d}"
    save_publication_figure(figure, [OUTPUT / f"{stem}.{ext}" for ext in ("png", "pdf")],
                            dpi=DPI, bbox_inches=None)
    plt.close(figure)


def main():
    configure_publication_style()
    months, scores = build_source_data()
    bound = int(np.ceil(months[[f"{method}_C" for method in SERIES]].abs().max().max() + 0.03))
    if scores[["target_detrended_pearson_r", "full_detrended_pearson_r"]].min().min() < 0:
        raise ValueError("Negative correlation requires changing the common plot scale")
    if scores[["observation_sd_C", "target_detrended_prediction_sd_C", "full_detrended_prediction_sd_C"]].max().max() > 1.2:
        raise ValueError("Standard deviation exceeds the common plot scale")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for lead in SELECTED_LEADS:
        plot_i2(lead, months, scores, bound)
    months.to_csv(OUTPUT / "I_2_paired_monthly.csv", index=False)
    scores.to_csv(OUTPUT / "I_2_lead_metrics.csv", index=False)
    print(OUTPUT)


if __name__ == "__main__":
    main()
