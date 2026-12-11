"""Export manuscript supplementary tables (Table S2, S3, S4) from active results.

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


def report_table_s5_readiness():
    """Report whether the 8 supplemental 1996-2025 HadISST predictions are present locally."""
    missing = [
        case for case in HADISST_SUPPLEMENTAL_CASES
        if not (PREDICTIONS_ROOT / case / "1996_2025.pickle").is_file()
    ]
    if missing:
        print(
            f"Table S5 skipped: waiting for {len(missing)}/{len(HADISST_SUPPLEMENTAL_CASES)} "
            f"supplemental 1996-2025 HadISST predictions ({', '.join(missing)})."
        )
    else:
        print("All 8 supplemental 1996-2025 HadISST predictions are present; ready to wire Table S5.")


def main():
    PAPER_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    sources = get_dl_sources()
    print(f"Exporting paper tables for ACTIVE_EXPERIMENT={ACTIVE_EXPERIMENT!r} -> {PAPER_TABLE_DIR}")
    export_table_s2(sources)
    export_table_s3(sources)
    export_table_s4(sources)
    report_table_s5_readiness()


if __name__ == "__main__":
    main()
