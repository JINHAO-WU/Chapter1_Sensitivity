"""Save figures and optional numeric CSVs using the original plotting defaults."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.transforms import Bbox

import A_basic_sources as settings
from .plot_style import DEFAULT_FIGURE_DPI, DEFAULT_OUTPUT_FORMATS, figure_output_paths, save_publication_figure

# =============================================================================
# User configuration
# =============================================================================
EXPORT_TABLES = True  # False: save pictures only; no numeric CSVs are required to plot.
OVERWRITE_OUTPUTS = True  # Re-running a plot refreshes its files.
FIGURE_DPI = DEFAULT_FIGURE_DPI
OUTPUT_FORMATS = DEFAULT_OUTPUT_FORMATS
FIGURE_SUBDIRECTORIES = {
    "A_2": "A_2_NOAA_HadISST_nino34",
    "B": "B_lead_correlation",
    "C": "C_month_lead_correlation",
    "D": "D_enso_phase_mean_bias",
    "E": "E_nino34_std_seasonality",
    "F": "F_window_comparison",
    "G": "G_annual_contribution_heatmap",
    "H": "H_enso_classification_metrics",
    "I_1": "I_1_NOAA_HadISST_20CMIP6_skill_gain",
    "Table_1": "Table_1_selected_hyperparameters",
}
# Fixed export rectangles preserve plot positions across windows. Order: left,
# right, bottom, top; B--E dates now occupy existing axes or panel title space.
EXPORT_MARGINS_INCH = {
    "A_2": (.10, .10, .10, .10),
    "B": (.10, .10, .10, .10), "C": (.25, .10, .30, .10),
    "D": (.10, .10, .10, .10), "E": (.10, .10, .10, .10),
    "F": (.10, .10, .10, .10), "G": (.10, .20, .10, .20),
    "I_1": (.10, .10, .10, .10),
    "H": (.10, .10, .10, .12), "Table_1": (0, 0, 0, 0),
}


def _validate_stem(stem):
    if Path(stem).name != stem or stem in (".", "..") or not stem:
        raise ValueError("Output stem must be a single filename.")


def figure_prefix(stem):
    for prefix in sorted(FIGURE_SUBDIRECTORIES, key=len, reverse=True):
        if stem.startswith(prefix + "_"):
            return prefix
    raise ValueError(f"No figure subdirectory configured for {stem}.")


def export_bounds(fig, prefix):
    """Do not crop individual images according to their tick-label contents."""
    left, right, bottom, top = EXPORT_MARGINS_INCH[prefix]
    width, height = fig.get_size_inches()
    return Bbox.from_extents(-left, -bottom, width + right, height + top)


def table_output_path(stem):
    """Return the CSV path when table export is enabled."""
    if not EXPORT_TABLES:
        return None
    _validate_stem(stem)
    _, directory = settings.output_directories()
    return directory / f"{stem}.csv"


def check_output_paths(paths):
    """Reject existing targets before any file in the export is written."""
    if OVERWRITE_OUTPUTS:
        return
    for path in paths:
        if path is not None and (path.exists() or path.is_symlink()):
            raise FileExistsError(f"Output already exists: {path}. Enable OVERWRITE_OUTPUTS to refresh it.")


def save_table(frame, stem, *, encoding="utf-8-sig"):
    """Export the numbers behind a plot."""
    path = table_output_path(stem)
    if path is None:
        return None
    check_output_paths((path,))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not hasattr(frame, "to_csv"):
        frame = pd.DataFrame([frame] if isinstance(frame, dict) else frame)
    frame.to_csv(path, index=False, encoding=encoding)
    return path


def save_figure(fig, stem, metrics=None, axes=None, comparable_groups=None, exemptions=None):
    """Use the original PNG/PDF export; do not generate QA reports or source copies."""
    _validate_stem(stem)
    figure_root, _ = settings.output_directories()
    prefix = figure_prefix(stem)
    figure_dir = figure_root / FIGURE_SUBDIRECTORIES[prefix]
    paths = figure_output_paths(figure_dir / stem, formats=OUTPUT_FORMATS)
    # Actual metric DataFrames are useful; one-row descriptive metadata need no extra file.
    table_path = table_output_path(stem) if hasattr(metrics, "to_csv") else None
    check_output_paths([*paths, table_path])
    figure_dir.mkdir(parents=True, exist_ok=True)
    save_publication_figure(fig, paths, dpi=FIGURE_DPI,
                            bbox_inches=export_bounds(fig, prefix), pad_inches=0)
    if table_path is not None:
        save_table(metrics, stem)
    plt.close(fig)
    print(f"Saved {stem}")
    return paths
