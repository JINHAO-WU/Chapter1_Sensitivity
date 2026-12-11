"""Paths and scientific settings for the full-detrending sensitivity experiment."""

from pathlib import Path
import sys


# Configuration
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
SHARED_DATA = PROJECT_ROOT / "Data"
DT01_ROOT = PROJECT_ROOT / "Five_Window_Nino34_Target_Detrending"
RAW_ROOT = PROJECT_ROOT.parent / "Raw_dataset" / "Obs"
PREPARED_DIR = ROOT / "Data" / "Prepared"
PREDICTION_DIR = ROOT / "Predictions"
COMPARISON_DIR = ROOT / "comparison"
TUNED_DIR = ROOT / "Tuned"
PRODUCTS = ("NOAA", "HadISST")
RAW_SST = {
    "NOAA": RAW_ROOT / "NOAA" / "SST_NOAA_1854-202604.nc",
    "HadISST": RAW_ROOT / "HadI" / "HadISST_sst_1870-2025.nc",
}
ARCHIVED_SST = {
    "NOAA": SHARED_DATA / "Obs" / "SST" / "SST_NOAA_1871-2025.nc",
    "HadISST": SHARED_DATA / "Obs" / "SST" / "SST_HadI_1871-2025.nc",
}
RECORD = (1871, 2025)
WINDOW = (1996, 2025)
WINDOW_NAME = f"{WINDOW[0]}_{WINDOW[1]}"
INPUT_MONTHS = 6
LEADS = 18
SEED = 0
EXPERIMENT = "Full_Detrending"

# Make shared_core and sibling project packages importable from any working directory.
for _path in (PROJECT_ROOT, ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def prepared_sst(product):
    return PREPARED_DIR / f"{product}_SST_{RECORD[0]}_{RECORD[1]}_{EXPERIMENT}.nc"


def dt01_paths(product):
    run = DT01_ROOT / "Optuna" / product / f"{WINDOW_NAME}_seed{SEED}"
    return {
        "label": SHARED_DATA / "Detrended" / "Obs" / f"{product}_1871_2025_Nino34.nc",
        "params": run / "best_params.json",
        "config": run / "run_config.json",
        "prediction": DT01_ROOT / "Predictions" / product / f"{WINDOW_NAME}.pickle",
    }


def prediction_paths(product, prediction_dir=None):
    directory = (PREDICTION_DIR if prediction_dir is None else prediction_dir) / product
    return (
        directory / f"{WINDOW_NAME}.pickle",
        directory / f"{WINDOW_NAME}_weights.pt",
        directory / f"{WINDOW_NAME}_run_config.json",
    )
