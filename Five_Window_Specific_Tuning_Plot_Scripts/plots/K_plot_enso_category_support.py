"""Plot monthly NOAA Niño 3.4 class counts across the five 30-year windows (Manuscript Fig. S3).

Uses symmetric inclusive thresholds (+/-0.5 and +/-1.5 °C) from lib/enso_categories.py.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from A_basic_sources import FIGURE_ROOT, SELECTED_WINDOWS
from lib.analysis_output import check_output_paths, save_table, table_output_path
from lib.enso_categories import classify_nino, load_observed_index
from lib.plot_style import configure_publication_style, figure_output_paths, mm_to_inches, save_publication_figure


# =============================================================================
# User configuration
# =============================================================================
OBSERVATION_SOURCE = "source_1"  # NOAA
WINDOW_YEARS = 30
OUTPUT_DIR = FIGURE_ROOT / "K_enso_category_support"
OUTPUT_STEM = "K_NOAA_30yr_class_month_counts"
FIGURE_WIDTH_MM = 240
FIGURE_HEIGHT_MM = 133.62
FIGURE_DPI = 600

# Use enso_categories.classify_nino (symmetric inclusive +/-0.5 and +/-1.5 C thresholds).
CLASS_KEY_MAP = (
    ("strong_el_nino", "Strong EN"),
    ("weak_el_nino", "Weak EN"),
    ("neutral", "N"),
    ("weak_la_nina", "Weak LN"),
    ("strong_la_nina", "Strong LN"),
)
PLOT_LABELS = {
    "strong_el_nino": "Strong\nEl Niño", "weak_el_nino": "Weak\nEl Niño", "neutral": "Neutral",
    "weak_la_nina": "Weak\nLa Niña", "strong_la_nina": "Strong\nLa Niña",
}


def count_window_months(index):
    records = []
    for start, end in SELECTED_WINDOWS:
        sample = index.loc[f"{start}-01":f"{end}-12"]
        if end - start + 1 != WINDOW_YEARS or len(sample) != WINDOW_YEARS * 12:
            raise ValueError(f"Incomplete {WINDOW_YEARS}-year window: {start}-{end}")
        classes = sample.map(lambda value: classify_nino(value, n_type=5))
        counts = classes.value_counts()
        records.append({
            "start_year": start,
            "end_year": end,
            **{col: int(counts.get(class_label, 0)) for col, class_label in CLASS_KEY_MAP},
        })
    return pd.DataFrame(records)


def plot_counts(table):
    """Show each window in a simple black-and-white bar panel, with exact counts."""
    fig, axes = plt.subplots(2, 3, sharey=True,
                             figsize=(mm_to_inches(FIGURE_WIDTH_MM), mm_to_inches(FIGURE_HEIGHT_MM)))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14107, top=0.93324,
                        wspace=0.20, hspace=0.65)
    columns = list(PLOT_LABELS)
    step = 50
    upper = np.ceil(table[columns].to_numpy().max() * 1.20 / step) * step
    positions = np.arange(len(columns))
    for ax, row in zip(axes.flat, table.to_dict("records")):
        counts = [row[column] for column in columns]
        ax.bar(positions, counts, width=0.65, facecolor="white", edgecolor="black", linewidth=0.8)
        for x, count in zip(positions, counts):
            ax.text(x, count + upper * 0.025, str(count), ha="center", va="bottom", fontsize=8.5)
        ax.set_title(f"{row['start_year']}–{row['end_year']}", fontsize=10, pad=8)
        ax.set_xticks(positions, list(PLOT_LABELS.values()), fontsize=7.5)
        ax.set_ylim(0, upper)
        ax.set_yticks(np.arange(0, upper + step, step))
        ax.tick_params(axis="y", labelsize=8, left=True)
        ax.tick_params(axis="x", bottom=False)
        ax.grid(visible=False)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Months", fontsize=10)
    axes[1, 0].set_ylabel("Months", fontsize=10)
    for ax in axes.flat[len(table):]:
        ax.set_visible(False)
    return fig


def main():
    index = load_observed_index(OBSERVATION_SOURCE)
    month_counts = count_window_months(index)
    paths = figure_output_paths(OUTPUT_DIR / OUTPUT_STEM)
    check_output_paths([*paths, table_output_path(OUTPUT_STEM)])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_publication_style()
    plt.rcParams.update({key: "black" for key in (
        "text.color", "axes.labelcolor", "axes.edgecolor", "xtick.color", "ytick.color")})
    fig = plot_counts(month_counts)
    save_publication_figure(fig, paths, dpi=FIGURE_DPI, bbox_inches=None)
    save_table(month_counts, OUTPUT_STEM)
    plt.close(fig)
    print(month_counts.to_string(index=False))
    print(f"Saved {OUTPUT_STEM}")


if __name__ == "__main__":
    main()
