"""Paths and scientific settings for the full-detrending sensitivity experiment."""

from pathlib import Path
import sys
import os


# Configuration
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
SHARED_DATA = PROJECT_ROOT / "Data"
TARGET_DETRENDED_ROOT = PROJECT_ROOT / "Five_Window_Nino34_Target_Detrending"
RAW_ROOT = PROJECT_ROOT.parent / "Raw_dataset"
TASK_SUITE = os.environ.get("TASK_SUITE", "full_detrending_pilot")
PILOT_TRIALS = 2
FORMAL_TRIALS = 1000
SEARCH_SECONDS_PER_ALLOCATION = 22 * 3600
PREPARED_DIR = ROOT / "Data" / "Prepared"
PREDICTION_DIR = ROOT / "Predictions"
COMPARISON_DIR = ROOT / "comparison"
TUNED_DIR = ROOT / "Tuned"
SST_ONLY_TUNED_DIR = ROOT / "SST_Only" / "Tuned"
PRODUCTS = ("NOAA", "HadISST")
RAW_SST = {
    "NOAA": RAW_ROOT / "Obs" / "NOAA" / "SST_NOAA_1854-202604.nc",
    "HadISST": RAW_ROOT / "Obs" / "HadI" / "HadISST_sst_1870-2025.nc",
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


from shared_core import experiment_registry as registry


def task_slots(suite):
    standard = [(name, year) for name in registry.STANDARD_EXPERIMENTS
                for year in registry.FIVE_WINDOW_START_YEARS]
    supplemental = [(name, 1996) for name in registry.HADISST_VARIANTS]
    return {
        "full_detrending_pilot": [("NOAA", 1996)],
        "full_detrending_50": standard,
        "full_detrending_hadisst_8": supplemental,
        "full_detrending_58": standard + supplemental,
        "dt01_noaa_tl_5": [("NOAA_10CMIP6_TL", y) for y in registry.FIVE_WINDOW_START_YEARS],
    }[suite]


def task_config(suite, slot):
    name, year = task_slots(suite)[slot]
    pilot = suite == "full_detrending_pilot"
    mode = "target_detrending" if suite == "dt01_noaa_tl_5" else "full_detrending"
    config = registry.build_experiment_config(
        name, year, data_mode=mode, search_version=mode + "_equal_epochs_v1",
        input_length=INPUT_MONTHS, leading_time=LEADS,
        pretrain_epoch_rule="same_as_finetuning" if registry.ALL_SPECS[name]["mode"] == "transfer" else "fixed",
        pretrain_epochs=0, seed=SEED,
        target_complete_trials=PILOT_TRIALS if pilot else FORMAL_TRIALS,
        startup_trials=1 if pilot else 100,
    )
    config["smoke"] = pilot
    return config


def results_directory(suite):
    if suite == "full_detrending_pilot":
        return ROOT / "Pilot"
    if suite == "dt01_noaa_tl_5":
        return ROOT / "DT01_TL_Rerun"
    return TUNED_DIR


def study_directory(directory, config):
    window = "_".join(config["validation_period"])
    return directory / "Optuna" / config["experiment"] / f"{window}_seed{config['seed']}"


def prepared_sst(product):
    return PREPARED_DIR / "Obs" / "SST" / ARCHIVED_SST[product].name


def target_detrended_paths(product):
    run = TARGET_DETRENDED_ROOT / "Optuna" / product / f"{WINDOW_NAME}_seed{SEED}"
    return {
        "label": SHARED_DATA / "Detrended" / "Obs" / f"{product}_1871_2025_Nino34.nc",
        "params": run / "best_params.json",
        "config": run / "run_config.json",
        "prediction": TARGET_DETRENDED_ROOT / "Predictions" / product / f"{WINDOW_NAME}.pickle",
    }


def prediction_paths(product, prediction_dir=None):
    directory = (PREDICTION_DIR if prediction_dir is None else prediction_dir) / product
    return (
        directory / f"{WINDOW_NAME}.pickle",
        directory / f"{WINDOW_NAME}_weights.pt",
        directory / f"{WINDOW_NAME}_run_config.json",
    )
