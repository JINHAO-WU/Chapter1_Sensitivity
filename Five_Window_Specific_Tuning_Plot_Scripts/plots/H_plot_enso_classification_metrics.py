"""Five-class forecast diagnostics for each selected evaluation window.

Pooled diagnostics sum raw monthly confusion counts only when the selected
windows have no repeated verification months. Event segments are deduplicated
using IDs from the corresponding full observed record.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from A_basic_sources import SELECTED_WINDOWS, get_dl_sources, load_forecasts
from lib.analysis_output import save_figure, save_table
from lib.enso_categories import (class_metric_table, classification_counts,
                                 event_order, sampled_event_segments, source_event_catalog)
from lib.plot_style import (EVENT_COLORS, add_shared_axis_labels, configure_publication_style,
                            disable_axis_grid, mm_to_inches, style_boxed_axes, style_colorbar,
                            style_open_axes)


# =============================================================================
# User configuration
# =============================================================================
LEADS = [6]
CLASS_COUNTS = (5,)
CLASS_METRIC = "f1"  # "precision", "recall" or "f1"; all three are saved in tables.
WINDOWS = SELECTED_WINDOWS
MAKE_POOLED_FIGURE = True
G_CLASSIFICATION_STYLE = {
    "axis_label_size": 10.5, "tick_label_size": 6.2, "panel_label_size": 7.5,
    "metric_title_size": 7.0, "cell_label_size": 5.2, "bar_label_size": 5.2,
    "colorbar_tick_size": 6.0, "tick_length": 1.8, "tick_width": .5,
    "tick_pad": 1.2, "bar_edge_width": .55, "heatmap_colorbar_height": .010,
    "figure_width_mm": 183, "figure_height_mm": 270,
}
SHOW_MONTHLY_COUNTS_IN_CELLS = False  # Raw counts remain in the optional numeric tables.
DATA_SOURCES = get_dl_sources()


def _window_label(window):
    return f"{window[0]}_{window[1]}"


def pooling_allowed(monthly):
    """A pooled monthly confusion matrix cannot repeat any verification month."""
    return not monthly["target_date"].duplicated().any()


def compute_metrics(monthly, n_type, index, events):
    """Evaluate one source, one lead and one window, retaining raw counts."""
    if monthly["target_date"].duplicated().any():
        raise ValueError("Repeated target months must not be silently averaged for classification.")
    raw = classification_counts(monthly, n_type)
    actual = raw.sum(axis=1)
    normalized = np.divide(raw, actual[:, None], out=np.full(raw.shape, np.nan),
                           where=actual[:, None] != 0)
    segments = sampled_event_segments(monthly, index, events)
    scores = class_metric_table(raw, n_type)
    counts = segments[f"event_class_{n_type}"].value_counts()
    scores["sampled_event_segments"] = [
        np.nan if label == "N" else int(counts.get(label, 0)) for label in scores["class"]]
    complete = segments.loc[segments["event_fully_sampled"], f"event_class_{n_type}"].value_counts()
    scores["fully_sampled_event_segments"] = [
        np.nan if label == "N" else int(complete.get(label, 0)) for label in scores["class"]]
    return {"raw": raw, "normalized": normalized, "scores": scores,
            "n_months": len(monthly), "segments": segments}


def _wrap(label, max_length=27):
    if len(label) <= max_length or "+" not in label:
        return label
    parts = label.split("+")
    wrapped = parts[0]
    for part in parts[1:]:
        separator = "+\n" if len(wrapped.split("\n")[-1]) + len(part) + 1 > max_length else "+"
        wrapped += separator + part
    return wrapped


def plot_classification(results, n_type, lead, window_id):
    """Use the original five-row, two-source layout with matrix/bar pairs."""
    if CLASS_METRIC not in ("precision", "recall", "f1"):
        raise ValueError("CLASS_METRIC must be precision, recall or f1.")
    style = G_CLASSIFICATION_STYLE
    figure = plt.figure(figsize=(mm_to_inches(style["figure_width_mm"]),
                                  mm_to_inches(style["figure_height_mm"])), facecolor="white")
    rows = (len(results) + 1) // 2
    outer = figure.add_gridspec(rows, 2, left=.100, right=.985, bottom=.082, top=.960,
                                wspace=.09, hspace=.18)
    order = event_order(n_type)
    labels = [label.replace(" ", "\n") for label in order]
    axes, image = [], None
    for number, result in enumerate(results):
        row, block = divmod(number, 2)
        inner = outer[row, block].subgridspec(1, 2, width_ratios=(1, 1.08), wspace=.10)
        matrix_axis = figure.add_subplot(inner[0, 0])
        score_axis = figure.add_subplot(inner[0, 1])
        axes.extend([matrix_axis, score_axis])
        metric = result["metrics"]
        matrix = metric["normalized"]
        image = matrix_axis.imshow(np.ma.masked_invalid(matrix), cmap="Blues", vmin=0, vmax=1,
                                   aspect="auto", interpolation="nearest")
        matrix_axis.set_facecolor("#E6E6E6")
        matrix_axis.set_xticks(range(n_type), labels if row == rows - 1 else [])
        matrix_axis.set_yticks(range(n_type), labels if block == 0 else [])
        matrix_axis.tick_params(labelsize=style["tick_label_size"], length=style["tick_length"],
                                width=style["tick_width"], pad=style["tick_pad"])
        matrix_axis.set_title(f"$\\mathbf{{({chr(97 + number)})}}$ {_wrap(result['label'])}",
                              loc="left", fontsize=style["panel_label_size"], pad=4)
        if row == rows - 1:
            matrix_axis.set_xlabel("Predicted", fontsize=style["axis_label_size"], labelpad=2)
        for actual in range(n_type):
            for predicted in range(n_type):
                value = matrix[actual, predicted]
                count = metric["raw"][actual, predicted]
                text = f"{value:.2f}" if np.isfinite(value) else "NA"
                if SHOW_MONTHLY_COUNTS_IN_CELLS:
                    text += f"\n({count})"
                matrix_axis.text(predicted, actual, text, ha="center", va="center",
                                 fontsize=style["cell_label_size"], fontweight="semibold",
                                 color="white" if np.isfinite(value) and value >= .60 else "#1A1A1A")
        disable_axis_grid(matrix_axis)
        style_boxed_axes(matrix_axis)
        scores = metric["scores"][CLASS_METRIC].to_numpy()
        positions = np.arange(n_type) + .5
        score_axis.bar(positions, scores, color=EVENT_COLORS[:n_type], width=.74,
                       edgecolor="#333333", linewidth=style["bar_edge_width"])
        for position, value in enumerate(scores):
            score_axis.text(position + .5, .025 if not np.isfinite(value) or value == 0
                            else min(value + .035, 1.045),
                            "NA" if not np.isfinite(value) else f"{value:.3f}",
                            ha="center", va="bottom", fontsize=style["bar_label_size"],
                            fontweight="semibold", color="#666666" if not np.isfinite(value) else "#1A1A1A")
        score_axis.set_ylim(0, 1.08)
        score_axis.set_xlim(0, n_type)
        score_axis.set_xticks(positions, labels if row == rows - 1 else [])
        score_axis.set_yticks(np.arange(0, 1.01, .2))
        score_axis.tick_params(labelsize=style["tick_label_size"], length=style["tick_length"],
                               width=style["tick_width"], pad=style["tick_pad"])
        score_axis.tick_params(axis="y", labelleft=block == 0)
        disable_axis_grid(score_axis)
        style_open_axes(score_axis)
        if row == 0:
            score_axis.set_title({"f1": "F1-score", "precision": "Precision", "recall": "Recall"}[CLASS_METRIC],
                                 fontsize=style["metric_title_size"], pad=2)
    add_shared_axis_labels(figure, ylabel="Observed", ylabel_x=.032, fontsize=style["axis_label_size"])
    figure.text(.5, .992, f"{window_id.replace('_', '–')} | lead {lead} months | {n_type} classes",
                ha="center", va="top", fontsize=7)
    figure.canvas.draw()
    left = outer[0, 0].get_position(figure).x0
    right = outer[0, 1].get_position(figure).x1
    colorbar_axis = figure.add_axes([left, .028, right - left, style["heatmap_colorbar_height"]])
    colorbar = figure.colorbar(image, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_ticks([0, .5, 1])
    style_colorbar(colorbar, tick_labelsize=style["colorbar_tick_size"], tick_length=1.6, tick_pad=1.1)
    save_figure(figure, f"H_classification_{window_id}_type{n_type}_{CLASS_METRIC}_lead{lead:02d}",
                metrics={"lead": lead, "window": window_id, "n_classes": n_type,
                         "normalization": "row fractions from raw monthly counts",
                         "event_units": "global contiguous segments; independence not assumed"}, axes=axes)
    plt.close(figure)


def main():
    configure_publication_style()
    forecasts = load_forecasts(windows=WINDOWS, leads=LEADS, sources=DATA_SOURCES, common_months=True)
    class_rows, confusion_rows, support_rows, event_tables, pool_status = [], [], [], [], []
    for source in DATA_SOURCES:
        index, events = source_event_catalog(source)
        source_data = forecasts.loc[forecasts.source_id == source["id"]]
        for lead in LEADS:
            lead_data = source_data.loc[source_data.lead == lead].copy()
            duplicated = lead_data["target_date"].duplicated(keep=False)
            pool_status.append({"source_id": source["id"], "label": source["label"], "lead": lead,
                                "pool_allowed": pooling_allowed(lead_data),
                                "overlapping_target_months": int(lead_data.loc[duplicated, "target_date"].nunique()),
                                "reason": "overlapping target months; pooled diagnostics omitted" if duplicated.any()
                                          else "raw confusion counts may be summed across disjoint target months"})
    status = pd.DataFrame(pool_status)
    for lead in LEADS:
        for n_type in CLASS_COUNTS:
            windows = [_window_label(window) for window in WINDOWS]
            if MAKE_POOLED_FIGURE and status.loc[status.lead == lead, "pool_allowed"].all():
                windows.append("pooled")
            for window_id in windows:
                plotted = []
                for source in DATA_SOURCES:
                    index, events = source_event_catalog(source)
                    monthly = forecasts.loc[(forecasts.source_id == source["id"]) & (forecasts.lead == lead)]
                    if window_id != "pooled":
                        monthly = monthly.loc[monthly.window_id == window_id]
                    monthly = monthly.sort_values("target_date")
                    if monthly.empty:
                        raise ValueError(f"No paired forecast months for {source['id']}, {window_id}, lead {lead}")
                    metric = compute_metrics(monthly, n_type, index, events)
                    if window_id == "pooled":
                        per_window = [classification_counts(group, n_type)
                                      for _, group in monthly.groupby("window_id", sort=False)]
                        if not np.array_equal(np.sum(per_window, axis=0), metric["raw"]):
                            raise ValueError("Pooled confusion counts differ from summed per-window raw counts.")
                    base = {"source_id": source["id"], "label": source["label"], "window_id": window_id,
                            "lead": lead, "n_classes": n_type, "n_target_months": len(monthly)}
                    for row in metric["scores"].to_dict("records"):
                        class_rows.append({**base, **row})
                    for actual, observed in enumerate(event_order(n_type)):
                        for predicted, prediction in enumerate(event_order(n_type)):
                            confusion_rows.append({**base, "observed_class": observed,
                                                   "predicted_class": prediction,
                                                   "monthly_count": int(metric["raw"][actual, predicted]),
                                                   "row_fraction": metric["normalized"][actual, predicted]})
                    support_rows.append({**base, "n_event_segments": len(metric["segments"]),
                                         "n_fully_sampled_event_segments": int(metric["segments"].event_fully_sampled.sum()),
                                         "first_target_month": str(monthly.target_date.min())[:10],
                                         "last_target_month": str(monthly.target_date.max())[:10],
                                         "event_definition": "full-record continuous same-phase runs; no minimum duration"})
                    details = metric["segments"].drop(columns="event_class_3")
                    for key, value in base.items():
                        details[key] = value
                    event_tables.append(details)
                    plotted.append({"label": source["label"], "metrics": metric})
                plot_classification(plotted, n_type, lead, window_id)
    save_table(pd.DataFrame(class_rows), "H_class_metrics")
    save_table(pd.DataFrame(confusion_rows), "H_confusion_counts_and_fractions")
    save_table(pd.DataFrame(support_rows), "H_month_and_segment_support")
    save_table(pd.concat(event_tables, ignore_index=True), "H_sampled_global_event_segments")
    save_table(status, "H_pooling_status")
    for row in status.loc[~status.pool_allowed].itertuples(index=False):
        print(f"Pooling omitted: {row.source_id}, lead {row.lead}: {row.reason}")


if __name__ == "__main__":
    main()
