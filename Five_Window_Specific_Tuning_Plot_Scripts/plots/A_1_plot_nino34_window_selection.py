"""Plot NOAA Nino3.4 variability and mark the five selected 30-year windows.

Run directly with the project PyTorch Python environment. All settings are below.
The index is observed monthly anomaly data, not a forecast or a skill metric.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from A_basic_sources import FIGURE_ROOT, OBSERVATION_PATHS, SELECTED_WINDOWS, USE_DETRENDED_TARGETS
from lib.analysis_output import check_output_paths, save_table, table_output_path
from lib.plot_style import configure_publication_style, figure_output_paths, mm_to_inches, save_publication_figure


# =============================================================================
# User configuration
# =============================================================================
OBS_INDEX_PATH = OBSERVATION_PATHS["NOAA"]
OBS_FIELD = "sst"
ANALYSIS_START_YEAR = 1871
ANALYSIS_END_YEAR = 2025
WINDOW_YEARS = 30
WINDOW_STEP_YEARS = 1
SELECTED_START_YEARS = tuple(start for start, _ in SELECTED_WINDOWS)
STD_DDOF = 1

OUTPUT_DIR = FIGURE_ROOT / "A_1_nino34_window_selection"
FIGURE_STEM = "A_1_NOAA_30yr_selected_windows"
OUTPUT_FORMATS = ("png", "pdf")
FIGURE_WIDTH_MM = 183
FIGURE_HEIGHT_MM = 110
FIGURE_DPI = 600
START_YEAR_LIMITS = (1865, 2005)
X_MAJOR_TICK_YEARS = 10
X_MINOR_TICK_YEARS = 5
Y_MAJOR_TICK_DEGC = 0.05
Y_MINOR_TICK_DEGC = 0.01
LABEL_OFFSET_POINTS = 5


def load_monthly_index():
    """Read a complete, finite monthly series without changing its anomalies."""
    with xr.open_dataset(OBS_INDEX_PATH) as dataset:
        index = dataset[OBS_FIELD].squeeze(drop=True).load()
    if index.dims != ("time",):
        raise ValueError(f"Expected a one-dimensional time series, got {index.dims}")
    months = pd.DatetimeIndex(index.time.values).to_period("M")
    if months.has_duplicates or not months.is_monotonic_increasing:
        raise ValueError("Index months must be unique and ordered")
    values = np.asarray(index.values, dtype=np.float64)
    selected = (months.year >= ANALYSIS_START_YEAR) & (months.year <= ANALYSIS_END_YEAR)
    months, values = months[selected], values[selected]
    expected = pd.period_range(f"{ANALYSIS_START_YEAR}-01", f"{ANALYSIS_END_YEAR}-12", freq="M")
    if not months.equals(expected) or not np.isfinite(values).all():
        raise ValueError("Selected index must contain every requested month with finite values")
    return pd.Series(values, index=months, name="nino34_degC")


def calculate_window_statistics(index):
    """Calculate the sample standard deviation of each complete window."""
    last_start = ANALYSIS_END_YEAR - WINDOW_YEARS + 1
    records = []
    for start in range(ANALYSIS_START_YEAR, last_start + 1, WINDOW_STEP_YEARS):
        end = start + WINDOW_YEARS - 1
        values = index.loc[f"{start}-01":f"{end}-12"].to_numpy()
        if len(values) != WINDOW_YEARS * 12:
            raise ValueError(f"Incomplete window: {start}-{end}")
        records.append(dict(start_year=start, end_year=end, n_months=len(values),
                            sigma_degC=float(values.std(ddof=STD_DDOF))))
    return pd.DataFrame(records)


def select_chronological_windows(windows):
    """Use the five windows configured for the chapter analysis."""
    selected = windows.set_index("start_year").loc[list(SELECTED_START_YEARS)].reset_index()
    selected.insert(0, "candidate_id", [f"N{i + 1}" for i in range(len(selected))])
    return selected


def check_window_results(index, windows, selected):
    """Check window coverage and independently verify the selected standard deviations."""
    expected_count = (ANALYSIS_END_YEAR - WINDOW_YEARS - ANALYSIS_START_YEAR + 1) // WINDOW_STEP_YEARS + 1
    if len(windows) != expected_count or not windows.n_months.eq(WINDOW_YEARS * 12).all():
        raise ValueError("Incorrect window count or month count")
    actual_windows = tuple(zip(selected.start_year, selected.end_year))
    if actual_windows != SELECTED_WINDOWS:
        raise ValueError("The selected windows differ from the chapter configuration")
    for row in selected.itertuples(index=False):
        sample = index.loc[f"{row.start_year}-01":f"{row.end_year}-12"]
        reference = np.sqrt(sample.var(ddof=STD_DDOF))
        np.testing.assert_allclose(row.sigma_degC, reference, rtol=1e-12, atol=1e-12)


def make_figure():
    fig, ax = plt.subplots(figsize=(mm_to_inches(FIGURE_WIDTH_MM), mm_to_inches(FIGURE_HEIGHT_MM)))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.18, top=0.86)
    ax.grid(False)
    ax.set_axisbelow(True)
    return fig, ax


def plot_selected_windows(windows, selected, title):
    """One reference line with selected points and uniform date labels."""
    fig, ax = make_figure()
    selected_positions = np.flatnonzero(windows["start_year"].isin(selected["start_year"]))
    ax.plot(windows["start_year"], windows["sigma_degC"], color="black",
            linewidth=1.15, marker="o", markevery=selected_positions,
            markersize=4, markerfacecolor="black", markeredgecolor="black")
    spread = windows["sigma_degC"].max() - windows["sigma_degC"].min()
    ax.set_ylim(windows["sigma_degC"].min() - 0.18 * spread,
                windows["sigma_degC"].max() + 0.25 * spread)
    ax.set_xlim(START_YEAR_LIMITS)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(X_MAJOR_TICK_YEARS))
    ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(X_MINOR_TICK_YEARS))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(Y_MAJOR_TICK_DEGC))
    ax.yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(Y_MINOR_TICK_DEGC))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax.tick_params(axis="x", labelsize=7.5)
    ax.tick_params(which="major", bottom=True, left=True, length=3, direction="out")
    ax.tick_params(which="minor", bottom=True, left=True, length=2, width=0.5, direction="out")
    ax.grid(which="major", color="black", linewidth=0.4, linestyle=":", alpha=0.18)
    ax.vlines(selected["start_year"], ax.get_ylim()[0], selected["sigma_degC"],
              color="black", linestyle="--", linewidth=0.5, alpha=0.4)
    for row in selected.itertuples(index=False):
        ax.annotate(f"{row.start_year}–{row.end_year}", (row.start_year, 1),
                    xycoords=ax.get_xaxis_transform(), xytext=(0, LABEL_OFFSET_POINTS),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8, color="black")
    ax.set_title(f"NOAA Niño3.4: {title}", pad=22)
    ax.set(xlabel="Start year of 30-year window",
           ylabel="30-year standard deviation (°C)")
    return fig


def main():
    index = load_monthly_index()
    windows = calculate_window_statistics(index)
    selected = select_chronological_windows(windows)
    check_window_results(index, windows, selected)
    tables = (
        (windows, "A_1_NOAA_30yr_all_windows"),
        (selected, "A_1_NOAA_30yr_candidates_selected"),
    )
    figure_paths = figure_output_paths(OUTPUT_DIR / FIGURE_STEM, formats=OUTPUT_FORMATS)
    table_paths = [table_output_path(stem) for _, stem in tables]
    check_output_paths([*figure_paths, *table_paths])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for table, stem in tables:
        save_table(table, stem)
    configure_publication_style()
    plt.rcParams.update({key: "black" for key in (
        "text.color", "axes.labelcolor", "axes.edgecolor", "xtick.color", "ytick.color")})
    title = "Selected 30-year windows (detrended)" if USE_DETRENDED_TARGETS else "Selected 30-year windows"
    fig = plot_selected_windows(windows, selected, title)
    save_publication_figure(fig, figure_paths, dpi=FIGURE_DPI, bbox_inches=None)
    plt.close(fig)
    print(selected.to_string(index=False))
    print(f"Saved the selected-window curve in {OUTPUT_FORMATS}: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
