"""Compare the monthly NOAA and HadISST indices over the full record and five windows."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter, YearLocator
import pandas as pd

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from A_basic_sources import SELECTED_WINDOWS, USE_DETRENDED_TARGETS
from lib.analysis_output import save_figure
from lib.enso_categories import load_observed_index
from lib.plot_style import configure_publication_style, dataset_color, mm_to_inches, style_open_axes


# User configuration
WINDOWS = SELECTED_WINDOWS
OBSERVATION_LABEL = "Detrended Niño3.4 (°C)" if USE_DETRENDED_TARGETS else "Observed Niño3.4 (°C)"
FULL_PERIOD = (1871, 2025)
FIGURE_SIZE_MM = (183, 180)
FULL_PERIOD_FIGURE_SIZE_MM = (235, 68)
LEGEND_GAP_PT = 4
STEM = "A_2_NOAA_HadISST_nino34_five_windows"


def plot_period(ax, observations, start, end, tick_interval_years):
    months = pd.period_range(f"{start}-01", f"{end}-12", freq="M")
    selected = observations.reindex(months)
    if selected.isna().any().any():
        raise ValueError(f"Missing observed Niño3.4 values in {start}–{end}")
    selected = selected.set_axis(months.to_timestamp()).rename_axis("target_month").reset_index()
    selected["hadisst_minus_noaa_C"] = selected.hadisst_nino34_C - selected.noaa_nino34_C

    ax.axhline(0, color=".75", lw=.6, zorder=0)
    ax.plot(selected.target_month, selected.noaa_nino34_C, color=dataset_color("source_1"),
            lw=.8, label="NOAA")
    ax.plot(selected.target_month, selected.hadisst_nino34_C, color=dataset_color("source_2"),
            lw=.8, label="HadISST")
    ax.set_xlim(months[0].start_time, months[-1].end_time.normalize())
    ax.xaxis.set_major_locator(YearLocator(base=tick_interval_years))
    ax.xaxis.set_major_formatter(DateFormatter("%Y"))
    ax.tick_params(labelsize=8)
    style_open_axes(ax)
    return selected


def plot_five_windows(observations):
    fig, axes = plt.subplots(len(WINDOWS), 1, sharey=True,
                             figsize=tuple(mm_to_inches(size) for size in FIGURE_SIZE_MM))
    fig.subplots_adjust(left=.105, right=.985, top=.91, bottom=.07, hspace=.52)
    panels = list(axes.flat)
    tables = []
    for idx, (ax, (start, end)) in enumerate(zip(panels, WINDOWS)):
        selected = plot_period(ax, observations, start, end, tick_interval_years=5)
        selected.insert(0, "window_id", f"{start}_{end}")
        tables.append(selected)
        ax.set_title(f"({chr(97 + idx)}) {start}–{end}", loc="left", fontsize=9)
    fig.canvas.draw()
    title_top = panels[0].get_tightbbox(fig.canvas.get_renderer()).y1
    legend_bottom = (title_top + LEGEND_GAP_PT * fig.dpi / 72) / fig.bbox.height
    fig.legend(*panels[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, legend_bottom), borderaxespad=0, ncol=2, frameon=False)
    fig.supylabel(OBSERVATION_LABEL, x=.025, fontsize=9)
    save_figure(fig, STEM, metrics=pd.concat(tables, ignore_index=True), axes=panels)


def plot_full_period(observations):
    start, end = FULL_PERIOD
    fig, ax = plt.subplots(figsize=tuple(mm_to_inches(size) for size in FULL_PERIOD_FIGURE_SIZE_MM))
    fig.subplots_adjust(left=.075, right=.99, top=.84, bottom=.16)
    selected = plot_period(ax, observations, start, end, tick_interval_years=10)
    ax.set_title(f"{start}–{end}", loc="left", fontsize=9)
    ax.set_ylabel(OBSERVATION_LABEL, fontsize=9)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.02), ncol=2, frameon=False)
    save_figure(fig, f"A_2_NOAA_HadISST_nino34_{start}_{end}", metrics=selected, axes=[ax])


def main():
    observations = pd.concat({
        "noaa_nino34_C": load_observed_index("source_1"),
        "hadisst_nino34_C": load_observed_index("source_2"),
    }, axis=1)
    configure_publication_style()
    plot_five_windows(observations)
    plot_full_period(observations)


if __name__ == "__main__":
    main()
