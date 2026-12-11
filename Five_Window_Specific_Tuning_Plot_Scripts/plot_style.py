"""Shared publication plotting style for the Chapter 1 sensitivity figures."""

from __future__ import annotations

from itertools import cycle
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
import seaborn as sns

if TYPE_CHECKING:
    pass  # Axes, Colorbar, Figure imported above are used in signatures.


# Preferred sans-serif font fallback chain for publication figures.
FONT_SANS_SERIF = ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"]

# Shared font-size hierarchy in points.
TICK_LABEL_SIZE = 10
AXIS_LABEL_SIZE = 11
LEGEND_SIZE = 8
PANEL_LABEL_SIZE = 10
TITLE_SIZE = 9
COMPACT_TICK_LABEL_SIZE = 7.0
COLORBAR_TICK_SIZE = 6.5
VALUE_LABEL_SIZE = 5.8
ANNOTATION_SIZE = 7.5

# Shared axis and major-tick stroke settings in points.
AXES_LINEWIDTH = 0.65
TICK_LENGTH = 3
LIGHT_GRID_COLOR = "#D9D9D9"
LIGHT_GRID_LINEWIDTH = 0.55
LIGHT_GRID_ALPHA = 0.8

# Shared publication export and dimension defaults.
MM_PER_INCH = 25.4
DEFAULT_FIGURE_DPI = 600
DEFAULT_OUTPUT_FORMATS = ("png", "pdf")

# Wong (2011) palette — distinguishable, colourblind-friendly, B&W-printable.
DATASET_COLORS = {
    "source_1":  "#000000",
    "source_2":  "#E69F00",
    "source_3":  "#56B4E9",
    "source_4":  "#009E73",
    "source_5":  "#F0E442",
    "source_6":  "#0072B2",
    "source_7":  "#D55E00",
    "source_8":  "#CC79A7",
    "source_9":  "#8C564B",
    "source_10": "#6A3D9A",
}

NMME_COLORS = ("#56B4E9", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#0072B2", "#999999")
EVENT_COLORS = ("#CC6677", "#DDCC77", "#44AA99", "#88CCEE", "#AA4499", "#332288", "#999933")


def configure_publication_style() -> None:
    """Apply the shared Matplotlib defaults before creating figures."""
    sns.set_theme(
        context="paper",
        style="whitegrid",
        font="sans-serif",
        rc={
            "grid.color": "#E6E6E6",
            "grid.linewidth": 0.45,
            "axes.edgecolor": "#2F2F2F",
        },
    )
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": FONT_SANS_SERIF,
            "font.size": TICK_LABEL_SIZE,
            "axes.labelsize": AXIS_LABEL_SIZE,
            "axes.titlesize": TITLE_SIZE,
            "axes.linewidth": AXES_LINEWIDTH,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": TICK_LABEL_SIZE,
            "ytick.labelsize": TICK_LABEL_SIZE,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": AXES_LINEWIDTH,
            "ytick.major.width": AXES_LINEWIDTH,
            "xtick.major.size": TICK_LENGTH,
            "ytick.major.size": TICK_LENGTH,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def validate_data_sources(data_sources: list[dict]) -> None:
    """Ensure every source has a unique non-empty string id and label, with an assigned color."""
    source_ids = [source.get("id") for source in data_sources]
    labels = [source.get("label") for source in data_sources]
    if any(not isinstance(sid, str) or not sid for sid in source_ids):
        raise ValueError('Every data source must define a non-empty string "id".')
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Data-source IDs must be unique.")
    if any(not isinstance(label, str) or not label for label in labels):
        raise ValueError('Every data source must define a non-empty string "label".')
    missing_colors = [sid for sid in source_ids if sid not in DATASET_COLORS]
    if missing_colors:
        raise ValueError(f"No shared color configured for data-source IDs: {missing_colors}")


def dataset_color(dataset_id: str) -> str:
    try:
        return DATASET_COLORS[dataset_id]
    except KeyError as error:
        raise KeyError(f"No shared color configured for data-source ID {dataset_id!r}.") from error


def nmme_color_mapping(labels: list[str]) -> dict[str, str]:
    return {label: color for label, color in zip(labels, cycle(NMME_COLORS))}


def reorder_legend_handles_by_row(handles: list, labels: list[str], ncol: int) -> tuple[list, list[str]]:
    """Reorder legend entries so multi-column legends read left-to-right by row.

    Matplotlib lays multi-column legends out column-first by default.  This
    reorder makes the visual rows follow the original handle/label order.
    """
    if ncol <= 1 or len(handles) <= ncol:
        return handles, labels

    reordered_handles = []
    reordered_labels = []
    n_items = len(handles)
    nrows = ceil(n_items / ncol)
    for col in range(ncol):
        for row in range(nrows):
            index = row * ncol + col
            if index < n_items:
                reordered_handles.append(handles[index])
                reordered_labels.append(labels[index])
    return reordered_handles, reordered_labels


def add_compact_figure_legend(
    fig: Figure,
    *,
    handles: list,
    labels: list[str] | None = None,
    ncol: int = 4,
    bbox_to_anchor: tuple[float, float] = (0.5, 0.98),
    fontsize: float = LEGEND_SIZE,
    columnspacing: float = 0.40,
    handlelength: float = 1.2,
    labelspacing: float = 0.25,
    loc: str = "upper center",
):
    if labels is None:
        labels = [handle.get_label() for handle in handles]
    handles, labels = reorder_legend_handles_by_row(handles, labels, ncol)
    return fig.legend(
        handles=handles,
        labels=labels,
        loc=loc,
        ncol=ncol,
        frameon=False,
        bbox_to_anchor=bbox_to_anchor,
        fontsize=fontsize,
        columnspacing=columnspacing,
        handlelength=handlelength,
        labelspacing=labelspacing,
    )


def panel_title(panel_letter: str, label: str) -> str:
    return f"({panel_letter}) {label}"


def compact_source_legend_label(label: str) -> str:
    """Wrap the longest shared variant name without abbreviating its content."""
    return label.replace("10MIROC6+10CanESM5", "10MIROC6+\n10CanESM5")


def panel_title_only(panel_letter: str) -> str:
    return f"({panel_letter})"


def source_panel_grid_5x2(
    fig: Figure,
    *,
    left: float = 0.08,
    right: float = 0.98,
    bottom: float = 0.08,
    top: float = 0.95,
    wspace: float = 0.14,
    hspace: float = 0.30,
) -> list[Axes]:
    """Create a 10-panel equal source layout ordered row-wise in a 5-by-2 grid."""
    grid = fig.add_gridspec(
        5, 2, left=left, right=right, bottom=bottom, top=top, wspace=wspace, hspace=hspace,
    )
    return [fig.add_subplot(grid[row, column]) for row in range(5) for column in range(2)]


def style_source_panel_axes_5x2(axes: list[Axes], *, n_visible: int | None = None) -> None:
    """Hide repeated tick labels in equal 5-by-2 source-panel layouts."""
    if n_visible is None:
        n_visible = len(axes)
    visible_indices = list(range(n_visible))
    bottom_row_start = max(0, n_visible - 2)

    for panel_index, ax in enumerate(axes):
        if panel_index >= n_visible:
            ax.set_visible(False)
            continue
        _, column_index = divmod(panel_index, 2)
        if column_index == 1:
            ax.tick_params(axis="y", labelleft=False)
        if panel_index not in visible_indices[bottom_row_start:]:
            ax.tick_params(axis="x", labelbottom=False)


def add_shared_axis_labels(
    fig: Figure,
    *,
    xlabel: str | None = None,
    ylabel: str | None = None,
    xlabel_y: float = 0.035,
    ylabel_x: float = 0.02,
    fontsize: float = AXIS_LABEL_SIZE,
) -> None:
    if xlabel:
        fig.supxlabel(xlabel, y=xlabel_y, fontsize=fontsize)
    if ylabel:
        fig.supylabel(ylabel, x=ylabel_x, fontsize=fontsize)


def mm_to_inches(value_mm: float) -> float:
    """Convert millimetres to inches for Matplotlib figure sizes."""
    return float(value_mm) / MM_PER_INCH


def figure_output_paths(
    output_base: Path,
    formats: tuple[str, ...] = DEFAULT_OUTPUT_FORMATS,
) -> list[Path]:
    """Return output paths with the requested publication file extensions."""
    return [output_base.with_suffix(f".{output_format}") for output_format in formats]


def save_publication_figure(
    fig: Figure,
    output_paths: list[Path],
    *,
    dpi: int = 600,
    bbox_inches: str | None = "tight",
    pad_inches: float = 0.02,
    print_paths: bool = False,
) -> list[Path]:
    for output_path in output_paths:
        fig.savefig(output_path, bbox_inches=bbox_inches, pad_inches=pad_inches, dpi=dpi)
        if print_paths:
            print(f"Saved {output_path}")
    return output_paths


def style_light_grid(
    ax: Axes,
    *,
    axis: str = "y",
    color: str = LIGHT_GRID_COLOR,
    linewidth: float = LIGHT_GRID_LINEWIDTH,
    linestyle: str = ":",
    alpha: float = LIGHT_GRID_ALPHA,
) -> None:
    ax.grid(True, axis=axis, color=color, linewidth=linewidth, linestyle=linestyle, alpha=alpha)


def disable_axis_grid(ax: Axes) -> None:
    ax.grid(False)


def style_colorbar(
    colorbar: Colorbar,
    *,
    label: str | None = None,
    fontsize: float = COMPACT_TICK_LABEL_SIZE,
    tick_labelsize: float = COLORBAR_TICK_SIZE,
    labelpad: float = 3,
    tick_length: float = 2,
    tick_width: float = 0.55,
    tick_pad: float = 1.8,
) -> None:
    if label:
        colorbar.set_label(label, fontsize=fontsize, labelpad=labelpad)
    colorbar.ax.tick_params(labelsize=tick_labelsize, length=tick_length, width=tick_width, pad=tick_pad)
    style_boxed_axes(colorbar.ax)


def style_open_axes(ax: Axes) -> None:
    for spine in ax.spines.values():
        spine.set_linewidth(AXES_LINEWIDTH)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", direction="in", length=TICK_LENGTH, width=AXES_LINEWIDTH)


def style_boxed_axes(ax: Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(AXES_LINEWIDTH)
    ax.tick_params(axis="both", direction="in", length=TICK_LENGTH, width=AXES_LINEWIDTH)
