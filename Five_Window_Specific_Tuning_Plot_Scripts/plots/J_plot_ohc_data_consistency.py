"""Create Supplementary Figure S1 and Table S1 statistics for the SODA–ORAS5 OHC300 splice.

The figure and table describe the Pacific OHC300 arithmetic mean in
60°S–60°N, 170–300°E using population standard deviation and variance (ddof=0).
SODA (1871–1957) and ORAS5 (1958–2025) do not overlap in time, so the
statistics are descriptive and are not a formal product-bias test.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import xarray as xr

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from A_basic_sources import FIGURE_ROOT, PROJECT_ROOT
from lib.analysis_output import check_output_paths, save_table, table_output_path

from lib.plot_style import (
    DEFAULT_FIGURE_DPI,
    configure_publication_style,
    figure_output_paths,
    save_publication_figure,
    style_light_grid,
    style_open_axes,
)


# =============================================================================
# User configuration
# =============================================================================

OHC_DATA_DIR = PROJECT_ROOT / "Data/Obs/OHC"
SODA_PATH = OHC_DATA_DIR / "ohc300_SODA_1871-1957_cut.nc"
ORAS5_PATH = OHC_DATA_DIR / "ohc300_ORAS5_1958-2025.nc"

VARIABLE_NAME = "ohc300"
LATITUDE_NAME = "lat"
LONGITUDE_NAME = "lon"
LATITUDE_RANGE = (-60.0, 60.0)
LONGITUDE_RANGE = (170.0, 300.0)
REGION_LABEL = "60\N{DEGREE SIGN}S\N{EN DASH}60\N{DEGREE SIGN}N, 170\N{EN DASH}300\N{DEGREE SIGN}E"
WEIGHTING_LABEL = "arithmetic mean"

SPLICE_TIME = pd.Timestamp("1958-01-01")

OUTPUT_DIR = FIGURE_ROOT / "J_ohc_data_consistency"
OUTPUT_BASE = OUTPUT_DIR / "J_ohc_data_consistency"
STATISTICS_STEM = "J_ohc_data_consistency_statistics"

FIGURE_WIDTH_MM = 183.0
FIGURE_HEIGHT_MM = 90.0
FIGURE_DPI = DEFAULT_FIGURE_DPI

SODA_COLOR = "#0072B2"
ORAS5_COLOR = "#D55E00"
SPLICE_COLOR = "#666666"

FIGURE_STYLE = {
    "monthly_line_width": 0.70,
    "monthly_alpha": 0.78,
    "splice_line_width": 0.8,
    "axis_label_size": 9.0,
    "tick_label_size": 8.0,
    "legend_size": 8.0,
    "annotation_size": 7.5,
}


DATASETS = (
    {
        "name": "SODA",
        "path": SODA_PATH,
        "expected_start": "1871-01",
        "expected_end": "1957-12",
        "expected_n": 1044,
        "color": SODA_COLOR,
    },
    {
        "name": "ORAS5",
        "path": ORAS5_PATH,
        "expected_start": "1958-01",
        "expected_end": "2025-12",
        "expected_n": 816,
        "color": ORAS5_COLOR,
    },
)


def _coordinate_slice(coordinate: xr.DataArray, start: float, end: float) -> slice:
    """Return a slice that follows an ascending or descending coordinate."""
    if float(coordinate[0]) <= float(coordinate[-1]):
        return slice(start, end)
    return slice(end, start)


def load_regional_mean(dataset_spec: dict) -> pd.Series:
    """Load one OHC300 product and return its monthly regional mean."""
    path = dataset_spec["path"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing input dataset: {path}")

    with xr.open_dataset(path) as dataset:
        if VARIABLE_NAME not in dataset:
            raise KeyError(f"{VARIABLE_NAME!r} is absent from {path}")
        field = dataset[VARIABLE_NAME]
        time_dimensions = [dimension for dimension in field.dims if dimension not in {LATITUDE_NAME, LONGITUDE_NAME}]
        if len(time_dimensions) != 1:
            raise ValueError(f"Expected one time dimension in {path}, found {time_dimensions}")
        time_name = time_dimensions[0]

        latitude_slice = _coordinate_slice(
            dataset[LATITUDE_NAME], LATITUDE_RANGE[0], LATITUDE_RANGE[1],
        )
        longitude_slice = _coordinate_slice(
            dataset[LONGITUDE_NAME], LONGITUDE_RANGE[0], LONGITUDE_RANGE[1],
        )
        region = field.sel(
            {
                LATITUDE_NAME: latitude_slice,
                LONGITUDE_NAME: longitude_slice,
            }
        )
        if region.sizes[LATITUDE_NAME] == 0 or region.sizes[LONGITUDE_NAME] == 0:
            raise ValueError(f"The configured region is empty for {path}")

        regional_mean = region.mean(
            dim=(LATITUDE_NAME, LONGITUDE_NAME), skipna=True,
        ).load()
        units = str(field.attrs.get("units", "")).replace(" ", "").lower()

    if units not in {"jm-2", "j/m2"}:
        raise ValueError(f"Unexpected OHC300 units in {path}: {units!r}")

    times = pd.to_datetime(regional_mean[time_name].values).to_period("M").to_timestamp()
    values = np.asarray(regional_mean.values, dtype=float)
    series = pd.Series(values, index=times, name=dataset_spec["name"]).dropna()
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ValueError(f"Time coordinate is not strictly increasing for {dataset_spec['name']}")

    start = series.index[0].strftime("%Y-%m")
    end = series.index[-1].strftime("%Y-%m")
    if start != dataset_spec["expected_start"] or end != dataset_spec["expected_end"]:
        raise ValueError(
            f"Unexpected coverage for {dataset_spec['name']}: {start} to {end}"
        )
    if len(series) != dataset_spec["expected_n"]:
        raise ValueError(
            f"Unexpected sample count for {dataset_spec['name']}: {len(series)}"
        )
    return series


def descriptive_statistics(
    dataset_spec: dict,
    series: pd.Series,
    analysis_period: str,
    start: str,
    end: str,
) -> dict:
    """Return one reproducible row of descriptive statistics."""
    selected = series.loc[start:end].dropna()
    return {
        "dataset": dataset_spec["name"],
        "analysis_period": analysis_period,
        "start": selected.index[0].strftime("%Y-%m"),
        "end": selected.index[-1].strftime("%Y-%m"),
        "n_months": int(len(selected)),
        "region": REGION_LABEL,
        "weighting": WEIGHTING_LABEL,
        "mean_J_m2": float(selected.mean()),
        "std_J_m2": float(selected.std(ddof=0)),
        "variance_J2_m4": float(selected.var(ddof=0)),
    }


def build_statistics_table(series_by_name: dict[str, pd.Series]) -> pd.DataFrame:
    """Build full-record descriptive statistics."""
    rows = []
    for dataset_spec in DATASETS:
        series = series_by_name[dataset_spec["name"]]
        rows.append(
            descriptive_statistics(
                dataset_spec,
                series,
                "full_record",
                dataset_spec["expected_start"],
                dataset_spec["expected_end"],
            )
        )
    return pd.DataFrame(rows)


def plot_supplementary_figure(series_by_name: dict[str, pd.Series]) -> plt.Figure:
    """Create the single-panel monthly OHC300 Supplementary Figure S1."""
    configure_publication_style()
    width_inch = FIGURE_WIDTH_MM / 25.4
    height_inch = FIGURE_HEIGHT_MM / 25.4
    figure, axis = plt.subplots(1, 1, figsize=(width_inch, height_inch))

    for dataset_spec in DATASETS:
        name = dataset_spec["name"]
        color = dataset_spec["color"]
        series = series_by_name[name]
        axis.plot(
            series.index,
            series.values / 1.0e10,
            color=color,
            linewidth=FIGURE_STYLE["monthly_line_width"],
            alpha=FIGURE_STYLE["monthly_alpha"],
            zorder=2,
        )

    axis.axvline(
        SPLICE_TIME,
        color=SPLICE_COLOR,
        linestyle="--",
        linewidth=FIGURE_STYLE["splice_line_width"],
        zorder=0,
    )
    axis.tick_params(axis="both", labelsize=FIGURE_STYLE["tick_label_size"])
    style_light_grid(axis, axis="y")
    style_open_axes(axis)
    axis.annotate(
        "SODA / ORAS5 splice",
        xy=(SPLICE_TIME, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(5, -5),
        textcoords="offset points",
        va="top",
        ha="left",
        fontsize=FIGURE_STYLE["annotation_size"],
        color=SPLICE_COLOR,
    )

    axis.set_ylabel(
        r"OHC300 ($10^{10}$ J m$^{-2}$)", fontsize=FIGURE_STYLE["axis_label_size"],
    )
    axis.set_xlabel("Year", fontsize=FIGURE_STYLE["axis_label_size"])
    axis.xaxis.set_major_locator(mdates.YearLocator(20))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axis.set_xlim(pd.Timestamp("1868-01-01"), pd.Timestamp("2028-12-31"))

    legend_handles = [
        Line2D([0], [0], color=SODA_COLOR, linewidth=1.8, label="SODA"),
        Line2D([0], [0], color=ORAS5_COLOR, linewidth=1.8, label="ORAS5"),
    ]
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=False,
        fontsize=FIGURE_STYLE["legend_size"],
        handlelength=2.2,
        columnspacing=1.4,
    )
    figure.subplots_adjust(left=0.10, right=0.985, bottom=0.16, top=0.86)
    return figure


def main() -> None:
    output_paths = figure_output_paths(OUTPUT_BASE, formats=("png", "pdf"))
    check_output_paths([*output_paths, table_output_path(STATISTICS_STEM)])
    series_by_name = {
        dataset_spec["name"]: load_regional_mean(dataset_spec)
        for dataset_spec in DATASETS
    }

    if series_by_name["SODA"].index[-1] >= series_by_name["ORAS5"].index[0]:
        raise ValueError("SODA and ORAS5 are expected to be non-overlapping")
    if series_by_name["SODA"].index[-1] != pd.Timestamp("1957-12-01"):
        raise ValueError("SODA must end in December 1957")
    if series_by_name["ORAS5"].index[0] != pd.Timestamp("1958-01-01"):
        raise ValueError("ORAS5 must begin in January 1958")

    statistics = build_statistics_table(series_by_name)
    statistics_path = save_table(statistics, STATISTICS_STEM, encoding="utf-8")

    figure = plot_supplementary_figure(series_by_name)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_publication_figure(
        figure,
        output_paths,
        dpi=FIGURE_DPI,
        bbox_inches=None,
        pad_inches=0.0,
    )
    plt.close(figure)

    print(statistics.to_string(index=False, float_format=lambda value: f"{value:.8e}"))
    if statistics_path is not None:
        print(f"Saved statistics: {statistics_path}")
    for output_path in output_paths:
        print(f"Saved figure: {output_path}")


if __name__ == "__main__":
    main()
