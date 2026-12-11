"""Configuration and task identities for the consolidated DT01 archive."""

from pathlib import Path
import sys


# Configuration
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
SHARED_DATA = PROJECT_ROOT / "Data"
BASELINE_PREDICTIONS = PROJECT_ROOT / "archive" / "original_targets_five_window" / "Results" / "Predictions"
OPTUNA = ROOT / "Optuna"
PREDICTIONS = ROOT / "Predictions"
STATUS = ROOT / "status"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
WINDOWS = ((1876, 1905), (1906, 1935), (1935, 1964), (1966, 1995), (1996, 2025))
INPUT_MONTHS = 6
LEADS = 18
SEED = 0
TRIALS = 1000
SEARCH_FILES = ("best_params.json", "trial_summary.csv", "optuna_study.db", "sampler_state.pkl", "run_config.json")
BATCH_CASES = {
    "DT01": ("NOAA", "HadISST"),
    "DT01_Extended": ("NOAA_PO", "NOAA_OHC", "NOAA_10MIROC6", "10CMIP6", "NOAA_10CMIP6", "NOAA_10CMIP6_TL"),
    "DT01_20CMIP6": ("NOAA_10MIROC6_10CanESM5", "NOAA_20CMIP6"),
}

# Resolve project modules whether launched from project root or this folder.
for _path in (PROJECT_ROOT, ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def training_data_path(relative_path):
    """Resolve paths from the archived provenance without modifying its keys."""
    relative = Path(relative_path)
    if relative.is_absolute() or relative.anchor or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Invalid archived input path: {relative_path}")
    if relative.parts[0] in ("Detrended", "Obs", "CMIP6"):
        return SHARED_DATA / relative
    raise ValueError(f"Unrecognized archived input path: {relative_path}")


def result_paths(case, window):
    period = f"{window[0]}_{window[1]}"
    return (OPTUNA / case / f"{period}_seed{SEED}", PREDICTIONS / case / f"{period}.pickle",
            PREDICTIONS / case / f"{period}_weights.pt")
