"""Export manuscript supplementary tables (Table S2, S3, S4, S5) from active results.

Run directly with the project's PyTorch Python environment:
    python Five_Window_Specific_Tuning_Plot_Scripts/export_paper_tables.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from A_basic_sources import (
    ACTIVE_EXPERIMENT,
    OPTUNA_ROOT,
    PREDICTIONS_ROOT,
    SELECTED_WINDOWS,
    TABLE_ROOT,
    get_dl_sources,
    load_forecasts,
)
from lib.enso_categories import classify_nino, event_order


# =============================================================================
# User configuration
# =============================================================================
PAPER_TABLE_DIR = TABLE_ROOT.parent / "paper_tables"
SEED = 0
TABLE_S3_LEADS = (6, 12, 18)
TABLE_S4_LEAD = 6
HADISST_SUPPLEMENTAL_CASES = (
    "HadI_PO",
    "HadI_OHC",
    "HadI_10MIROC6",
    "HadI_10MIROC6_10CanESM5",
    "10CMIP6_eval_HadI",
    "HadI_10CMIP6",
    "HadI_10CMIP6_TL",
    "HadI_20CMIP6",
)


def export_table_s2(sources):
    """Collect winning Optuna hyperparameters across all five windows and ten variants."""
    rows = []
    missing = []
    for window in SELECTED_WINDOWS:
        window_id = f"{window[0]}_{window[1]}"
        for source in sources:
            best_path = OPTUNA_ROOT / source["experiment"] / f"{window_id}_seed{SEED}" / "best_params.json"
            if not best_path.is_file():
                missing.append(str(best_path))
                continue
            data = json.loads(best_path.read_text(encoding="utf-8-sig"))
            params = data["best_params"]
            rows.append({
                "window_id": window_id,
                "start_year": window[0],
                "end_year": window[1],
                "source_id": source["id"],
                "configuration": source["experiment"],
                "label": source["label"],
                "completed_trials": int(data["completed_trials"]),
                "best_trial": int(data["best_trial"]),
                "best_mean_mse_C2": float(-data["best_score"]),
                "M_1": int(params["M_1"]),
                "M_2": int(params["M_2"]),
                "M_3": int(params["M_3"]),
                "N_Num": int(params["N_Num"]),
                "lr": float(params["lr"]),
                "optimizer": str(params["optimizer"]),
                "batch_size": int(params["batch_size"]),
                "max_epochs": int(params["max_epochs"]),
            })
    if missing:
        print(
            f"Table S2: skipped writing because {len(missing)}/{len(SELECTED_WINDOWS) * len(sources)} "
            f"best_params.json file(s) are missing locally (existing table preserved); first missing: {missing[0]}"
        )
        return None
    table = pd.DataFrame(rows)
    out_path = PAPER_TABLE_DIR / "Table_S2_selected_hyperparameters.csv"
    table.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {out_path} ({len(table)} rows)")
    return table


def export_table_s3(sources):
    """Export lead-6, lead-12, and lead-18 Pearson correlations (full precision and 3-decimal display)."""
    forecasts = load_forecasts(windows=SELECTED_WINDOWS, leads=TABLE_S3_LEADS, sources=sources, common_months=False)
    rows = []
    for window in SELECTED_WINDOWS:
        window_id = f"{window[0]}_{window[1]}"
        for source in sources:
            sub = forecasts[(forecasts["window_id"] == window_id) & (forecasts["source_id"] == source["id"])]
            row = {
                "window_id": window_id,
                "start_year": window[0],
                "end_year": window[1],
                "source_id": source["id"],
                "configuration": source["experiment"],
                "label": source["label"],
            }
            for lead in TABLE_S3_LEADS:
                lead_sub = sub[sub["lead"] == lead]
                r = float(np.corrcoef(lead_sub["pred"], lead_sub["real"])[0, 1])
                row[f"lead_{lead}_r"] = r
                row[f"lead_{lead}_r_3dp"] = f"{r:.3f}"
            rows.append(row)
    table = pd.DataFrame(rows)
    out_path = PAPER_TABLE_DIR / "Table_S3_lead6_12_18_correlation.csv"
    table.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {out_path} ({len(table)} rows)")
    return table


def export_table_s4(sources):
    """Export observed ENSO category month counts at TABLE_S4_LEAD for NOAA and HadISST."""
    obs_sources = [s for s in sources if s["id"] in ("source_1", "source_2")]
    forecasts = load_forecasts(windows=SELECTED_WINDOWS, leads=(TABLE_S4_LEAD,), sources=obs_sources, common_months=False)
    class_order = event_order(5)
    rows = []
    for window in SELECTED_WINDOWS:
        window_id = f"{window[0]}_{window[1]}"
        for source in obs_sources:
            sub = forecasts[(forecasts["window_id"] == window_id) & (forecasts["source_id"] == source["id"])]
            classes = sub["real"].map(lambda value: classify_nino(value, n_type=5))
            counts = classes.value_counts()
            rows.append({
                "window_id": window_id,
                "start_year": window[0],
                "end_year": window[1],
                "lead": TABLE_S4_LEAD,
                "observation": source["observation"],
                "total_months": len(sub),
                **{label: int(counts.get(label, 0)) for label in class_order},
            })
    table = pd.DataFrame(rows)
    out_path = PAPER_TABLE_DIR / "Table_S4_lead6_enso_category_months.csv"
    table.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {out_path} ({len(table)} rows)")
    return table


def export_table_s5():
    """Export Table S5 (9-variant NOAA vs HadISST 1996-2025 comparison + supplemental HadISST hyperparameters)."""
    missing = [
        case for case in HADISST_SUPPLEMENTAL_CASES
        if not (PREDICTIONS_ROOT / case / "1996_2025.pickle").is_file()
    ]
    if missing:
        print(
            f"Table S5 skipped: waiting for {len(missing)}/{len(HADISST_SUPPLEMENTAL_CASES)} "
            f"supplemental 1996-2025 HadISST predictions ({', '.join(missing)})."
        )
        return None

    plots_dir = _HERE / "plots"
    if str(plots_dir) not in sys.path:
        sys.path.insert(0, str(plots_dir))
    import I_1_plot_NOAA_HadISST_20CMIP6_skill_gain as i1

    source_pairs = i1.get_comparison_source_pairs()
    sources = [source for pair in source_pairs for source in pair]
    configs = i1.validate_comparison_sources(sources, source_pairs)
    forecasts = load_forecasts(windows=(i1.WINDOW,), leads=TABLE_S3_LEADS, sources=sources, common_months=True)

    rows = []
    for noaa, hadisst in source_pairs:
        row = {
            "window_id": f"{i1.WINDOW[0]}_{i1.WINDOW[1]}",
            "variant": noaa["label"],
            "noaa_experiment": noaa["experiment"],
            "hadisst_experiment": hadisst["experiment"],
            "noaa_pretraining_rule": i1.pretraining_label(configs[noaa["id"]]),
            "hadisst_pretraining_rule": i1.pretraining_label(configs[hadisst["id"]]),
        }
        for lead in TABLE_S3_LEADS:
            n_sub = forecasts[(forecasts["source_id"] == noaa["id"]) & (forecasts["lead"] == lead)]
            h_sub = forecasts[(forecasts["source_id"] == hadisst["id"]) & (forecasts["lead"] == lead)]
            r_noaa = float(np.corrcoef(n_sub["pred"], n_sub["real"])[0, 1])
            r_had = float(np.corrcoef(h_sub["pred"], h_sub["real"])[0, 1])
            delta = r_had - r_noaa
            row[f"lead_{lead}_noaa_r"] = r_noaa
            row[f"lead_{lead}_hadisst_r"] = r_had
            row[f"lead_{lead}_delta_r"] = delta
            row[f"lead_{lead}_noaa_r_3dp"] = f"{r_noaa:.3f}"
            row[f"lead_{lead}_hadisst_r_3dp"] = f"{r_had:.3f}"
            row[f"lead_{lead}_delta_r_3dp"] = f"{delta:+.3f}"
        rows.append(row)

    table = pd.DataFrame(rows)
    out_path = PAPER_TABLE_DIR / "Table_S5_NOAA_HadISST_9_variants_1996_2025.csv"
    table.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {out_path} ({len(table)} rows)")

    # Also export selected Optuna hyperparameters for the 8 supplemental HadISST runs when available locally.
    param_rows = []
    missing_params = []
    for _, hadisst in source_pairs:
        exp = hadisst["experiment"]
        if exp not in HADISST_SUPPLEMENTAL_CASES:
            continue
        best_path = OPTUNA_ROOT / exp / f"{i1.WINDOW[0]}_{i1.WINDOW[1]}_seed{SEED}" / "best_params.json"
        if not best_path.is_file():
            missing_params.append(str(best_path))
            continue
        data = json.loads(best_path.read_text(encoding="utf-8-sig"))
        params = data["best_params"]
        param_rows.append({
            "window_id": f"{i1.WINDOW[0]}_{i1.WINDOW[1]}",
            "variant": hadisst["label"],
            "configuration": exp,
            "completed_trials": int(data["completed_trials"]),
            "best_trial": int(data["best_trial"]),
            "best_mean_mse_C2": float(-data["best_score"]),
            "pretrain_epoch_rule": i1.pretraining_label(configs[hadisst["id"]]),
            "M_1": int(params["M_1"]),
            "M_2": int(params["M_2"]),
            "M_3": int(params["M_3"]),
            "N_Num": int(params["N_Num"]),
            "lr": float(params["lr"]),
            "optimizer": str(params["optimizer"]),
            "batch_size": int(params["batch_size"]),
            "max_epochs": int(params["max_epochs"]),
        })
    if missing_params:
        print(
            f"Table S5 hyperparameters skipped: missing {len(missing_params)} best_params.json file(s) "
            f"(existing table preserved); first missing: {missing_params[0]}"
        )
    else:
        hp_table = pd.DataFrame(param_rows)
        hp_path = PAPER_TABLE_DIR / "Table_S5_HadISST_selected_hyperparameters_1996_2025.csv"
        hp_table.to_csv(hp_path, index=False, encoding="utf-8-sig")
        print(f"Saved {hp_path} ({len(hp_table)} rows)")
    return table


def main():
    PAPER_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    sources = get_dl_sources()
    print(f"Exporting paper tables for ACTIVE_EXPERIMENT={ACTIVE_EXPERIMENT!r} -> {PAPER_TABLE_DIR}")
    export_table_s2(sources)
    export_table_s3(sources)
    export_table_s4(sources)
    export_table_s5()


if __name__ == "__main__":
    main()
