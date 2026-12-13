"""Compare NOAA and HadISST forecast correlations across nine paired variants."""

import json
from pathlib import Path
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_ROOT))

from A_basic_sources import (
    ACTIVE_EXPERIMENT, FORECAST_MONTHS, MAIN_WINDOW, OPTUNA_ROOT, PREDICTIONS_ROOT,
    get_dl_sources, load_forecasts, selected_prediction_file, validate_prediction_payload,
)
from B_plot_lead_correlation import (
    B_LEAD_CORRELATION_STYLE, REFERENCE_R, average_monthly_forecasts, calculate_lead_metrics,
)
from lib.analysis_output import save_figure
from lib.comparison_axes import CORRELATION_TICK_STEP, axis_ticks, correlation_limits
from lib.plot_style import (
    add_compact_figure_legend, add_shared_axis_labels, configure_publication_style, dataset_color,
    mm_to_inches, source_panel_grid_5x2, style_open_axes, style_source_panel_axes_5x2,
)


# User configuration
WINDOW = MAIN_WINDOW
LEADS = tuple(range(1, FORECAST_MONTHS + 1))
HADISST_SEARCH_VERSION = "v1_hadisst_1996_2025_full1000_startup100"
OUTPUT_SUFFIX = f"{WINDOW[0]}_{WINDOW[1]}_lead{min(LEADS)}-{max(LEADS)}"
CORRELATION_STEM = f"I_1_NOAA_HadISST_9_variants_correlation_{OUTPUT_SUFFIX}"
CORRELATION_SIZE_MM = (183, 220)
PRODUCTS = (("NOAA", "NOAA"), ("HadISST", "HadI"))
# Configuration title, NOAA source ID from figure B, HadISST experiment.
VARIANTS = (
    ("SST only", "source_1", "HadI"),
    ("Pacific SST", "source_3", "HadI_PO"),
    ("SST + OHC300", "source_4", "HadI_OHC"),
    ("SST + 10 MIROC6", "source_5", "HadI_10MIROC6"),
    ("SST + 10 MIROC6 + 10 CanESM5", "source_6", "HadI_10MIROC6_10CanESM5"),
    ("10 CMIP6 only", "source_7", "10CMIP6_eval_HadI"),
    ("SST + 10 CMIP6", "source_8", "HadI_10CMIP6"),
    ("TL: 10 CMIP6 → SST", "source_9", "HadI_10CMIP6_TL"),
    ("SST + 20 CMIP6", "source_10", "HadI_20CMIP6"),
)


def get_comparison_source_pairs():
    archived_sources = {source["id"]: source for source in get_dl_sources()}
    pairs = []
    for label, noaa_id, hadisst_experiment in VARIANTS:
        noaa = {**archived_sources[noaa_id], "label": label}
        hadisst = archived_sources["source_2"] if hadisst_experiment == "HadI" else {
            "id": hadisst_experiment,
            "experiment": hadisst_experiment,
            "observation": "HadI",
            "pickle_dir": PREDICTIONS_ROOT / hadisst_experiment,
            "search_version": HADISST_SEARCH_VERSION,
        }
        if ACTIVE_EXPERIMENT == "target_detrending" and hadisst_experiment != "HadI":
            hadisst = {**hadisst, "detrended": True, "search_version": "DT01_HadISST"}
        elif ACTIVE_EXPERIMENT == "full_detrending":
            hadisst = {**hadisst, "detrended": True, "data_mode": ACTIVE_EXPERIMENT,
                       "search_version": noaa["search_version"]}
        pairs.append((noaa, {**hadisst, "label": label}))
    return pairs


def _normalize_protocol(config):
    """Normalize config fields across legacy DT01 base dicts and extended/HadISST schemas."""
    region = config.get("region")
    if isinstance(region, dict):
        lat_range = list(region["latitude"])
        lon_range = list(region["longitude"])
        region_name = "pacific" if lat_range == [-20, 20] else "global"
    else:
        region_name = region
        lat_range = list(config["lat_range"])
        lon_range = list(config["lon_range"])
    return {
        "variables": list(config["variables"]),
        "region": region_name,
        "lat_range": lat_range,
        "lon_range": lon_range,
        "train_periods": [[int(a), int(b)] for a, b in config["train_periods"]],
        "members": list(config.get("members", ())),
    }


def _completed_trials(payload, source):
    """Read completed Optuna trial count from payload metadata or local Optuna export."""
    if "completed_trials" in payload:
        return int(payload["completed_trials"])
    config = payload["config"]
    if isinstance(config.get("source"), dict) and "completed_trials" in config["source"]:
        return int(config["source"]["completed_trials"])
    best_path = OPTUNA_ROOT / source["experiment"] / f"{WINDOW[0]}_{WINDOW[1]}_seed0" / "best_params.json"
    if best_path.is_file():
        return int(json.loads(best_path.read_text(encoding="utf-8-sig"))["completed_trials"])
    return int(config["target_complete_trials"])


def validate_comparison_sources(sources, source_pairs):
    configs = {}
    for source in sources:
        path = selected_prediction_file(source, WINDOW)
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        validate_prediction_payload(payload, source, WINDOW)
        config = payload["config"]
        expected_obs = ("HadI", "HadISST") if source["observation"] == "HadI" else ("NOAA",)
        if config["observation"] not in expected_obs:
            raise ValueError(f"Verification product differs from expected: {path}")
        if _completed_trials(payload, source) != config["target_complete_trials"]:
            raise ValueError(f"Incomplete parameter search for {path}")
        configs[source["id"]] = config

    matching_fields = ("variables", "region", "lat_range", "lon_range", "train_periods", "members")
    expected_member_counts = {"source_1": 0, "source_10": 20}
    for noaa, hadisst in source_pairs:
        left = _normalize_protocol(configs[noaa["id"]])
        right = _normalize_protocol(configs[hadisst["id"]])
        for field in matching_fields:
            if left[field] != right[field]:
                raise ValueError(f"{noaa['label']} differs between NOAA and HadISST in {field}.")
        expected_count = expected_member_counts.get(noaa["id"])
        members = left["members"]
        if expected_count is not None and (len(members) != expected_count or len(set(members)) != expected_count):
            raise ValueError(f"{noaa['label']} requires {expected_count} distinct CMIP6 members.")
    return configs


def validate_verification_observations(monthly, sources):
    observed = monthly.pivot(index=["lead", "target_date"], columns="source_id", values="real")
    for name, product in PRODUCTS:
        ids = [source["id"] for source in sources if source["observation"] == product]
        values = observed[ids].to_numpy()
        if not np.allclose(values, values[:, :1], atol=1e-5, rtol=0):
            raise ValueError(f"{name} variants use different verification observations.")


def pretraining_label(config):
    if config.get("pretrain_epoch_rule") == "same_as_finetuning":
        return "shared with fine-tuning"
    if config.get("pretrain_epochs"):
        return f"fixed at {config['pretrain_epochs']} epochs"
    return ""


def make_correlation_table(metrics, source_pairs, configs):
    table_rows = []
    for (name, _), product_sources in zip(PRODUCTS, zip(*source_pairs)):
        for source in product_sources:
            values = metrics.loc[metrics.source_id == source["id"]].sort_values("lead")
            table_rows.append(values[["lead", "r", "mse", "n_samples"]].assign(
                observation=name, variant=source["label"], experiment=source["experiment"],
                search_version=configs[source["id"]]["search_version"],
                pretraining_epoch_rule=pretraining_label(configs[source["id"]]),
            ))
    table = pd.concat(table_rows, ignore_index=True).rename(columns={"n_samples": "n_target_months"})
    return table[["observation", "variant", "experiment", "search_version", "pretraining_epoch_rule",
                  "lead", "r", "mse", "n_target_months"]]


def plot_correlations(correlations):
    """Show the NOAA and HadISST pair in each of nine equally scaled panels."""
    style = B_LEAD_CORRELATION_STYLE
    figure = plt.figure(figsize=tuple(map(mm_to_inches, CORRELATION_SIZE_MM)))
    axes = source_panel_grid_5x2(figure, left=.11, right=.98, bottom=.082, top=.91,
                                wspace=.14, hspace=.39)
    data_axes = axes[:-1]
    y_limits = correlation_limits(correlations)
    for panel_index, (axis, (variant, values)) in enumerate(
        zip(data_axes, correlations.groupby("variant", sort=False))
    ):
        for name, color_id in (("NOAA", "source_1"), ("HadISST", "source_2")):
            series = values.loc[values.observation == name]
            axis.plot(series.lead, series.r, label=name, color=dataset_color(color_id), marker="o",
                      markersize=style["lead_marker_size"], linewidth=style["line_width"])
        axis.axhline(0, color=".75", lw=style["zero_line_width"], zorder=0)
        axis.axhline(REFERENCE_R, color=".45", lw=style["reference_line_width"], ls="--", zorder=0)
        axis.set(xlim=(min(LEADS) - .5, max(LEADS) + .5), ylim=y_limits, xticks=LEADS,
                 yticks=axis_ticks(y_limits, CORRELATION_TICK_STEP))
        axis.set_title(f"$\\mathbf{{({chr(97 + panel_index)})}}$ {variant}", loc="left", fontsize=9)
        axis.tick_params(labelsize=style["tick_label_size"])
        style_open_axes(axis)
        axis.grid(False, axis="x")
    style_source_panel_axes_5x2(axes, n_visible=len(data_axes))
    add_shared_axis_labels(figure, xlabel="Forecast lead (months)", ylabel="Pearson correlation coefficient",
                           xlabel_y=.033, ylabel_x=.029, fontsize=style["axis_label_size"])
    data_axes[1].set_title(f"{WINDOW[0]}–{WINDOW[1]}", loc="right", fontsize=9.5)
    handles, labels = data_axes[0].get_legend_handles_labels()
    add_compact_figure_legend(figure, handles=handles, labels=labels, loc="upper center", ncol=2,
                             bbox_to_anchor=(.5, .98), fontsize=style["legend_size"],
                             handlelength=1.0, columnspacing=.45, labelspacing=.22)
    save_figure(figure, CORRELATION_STEM, metrics=correlations, axes=data_axes)


def main():
    source_pairs = get_comparison_source_pairs()
    sources = [source for pair in source_pairs for source in pair]
    missing = [
        source["experiment"]
        for source in sources
        if not (Path(source["pickle_dir"]) / f"{WINDOW[0]}_{WINDOW[1]}.pickle").is_file()
    ]
    if missing:
        print(
            f"I_1 skipped for ACTIVE_EXPERIMENT={ACTIVE_EXPERIMENT!r}: "
            f"missing {len(missing)} prediction file(s): {', '.join(missing)}"
        )
        return
    configs = validate_comparison_sources(sources, source_pairs)
    forecasts = load_forecasts(windows=(WINDOW,), leads=LEADS, sources=sources, common_months=True)
    monthly = average_monthly_forecasts(forecasts)
    validate_verification_observations(monthly, sources)
    metrics = calculate_lead_metrics(monthly, leads=LEADS)
    correlations = make_correlation_table(metrics, source_pairs, configs)

    configure_publication_style()
    plot_correlations(correlations)


if __name__ == "__main__":
    main()
