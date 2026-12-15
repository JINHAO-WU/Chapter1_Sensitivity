"""Read five paired tuning/evaluation windows without mixing window identities."""

from __future__ import annotations

import pickle
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# =============================================================================
# User configuration: switch active experiment and five 30-year windows here.
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ACTIVE_EXPERIMENT = "target_detrending"  # "target_detrending", "full_detrending", or "original"

ORIGINAL_OBSERVATION_PATHS = {
    "NOAA": PROJECT_ROOT / "Data/Obs/ENSO/nino34_NOAA_1871-2025.nc",
    "HadI": PROJECT_ROOT / "Data/Obs/ENSO/nino34_HadI_1871-2025.nc",
}
DETRENDING_OBSERVATION_PATHS = {
    "NOAA": PROJECT_ROOT / "Data/Detrended/Obs/NOAA_1871_2025_Nino34.nc",
    "HadI": PROJECT_ROOT / "Data/Detrended/Obs/HadISST_1871_2025_Nino34.nc",
}

DETRENDING_ROOT = PROJECT_ROOT / "Five_Window_Nino34_Target_Detrending"
FULL_DETRENDING_ROOT = PROJECT_ROOT / "Five_Window_Full_Detrending"
ORIGINAL_RESULTS_ROOT = PROJECT_ROOT / "archive/original_targets_five_window/Results"
ORIGINAL_FIGURE_ROOT = PROJECT_ROOT / "archive/original_targets_five_window/Figures"

EXPERIMENTS = {
    "target_detrending": {
        "detrended": True,
        "results_root": DETRENDING_ROOT,
        "figure_root": DETRENDING_ROOT / "figures",
        "table_root": DETRENDING_ROOT / "tables/five_window_tuning",
        "observation_paths": DETRENDING_OBSERVATION_PATHS,
    },
    "full_detrending": {
        "detrended": True,
        "results_root": FULL_DETRENDING_ROOT / "Tuned",
        "figure_root": FULL_DETRENDING_ROOT / "figures/five_window_tuning",
        "table_root": FULL_DETRENDING_ROOT / "tables/five_window_tuning",
        "observation_paths": DETRENDING_OBSERVATION_PATHS,
    },
    "original": {
        "detrended": False,
        "results_root": ORIGINAL_RESULTS_ROOT,
        "figure_root": ORIGINAL_FIGURE_ROOT,
        "table_root": ORIGINAL_FIGURE_ROOT / "Five_Window_Specific_Tuning_Tables",
        "observation_paths": ORIGINAL_OBSERVATION_PATHS,
    },
}

if ACTIVE_EXPERIMENT not in EXPERIMENTS:
    raise ValueError(f"Unknown ACTIVE_EXPERIMENT: {ACTIVE_EXPERIMENT!r}. Choose from {tuple(EXPERIMENTS)}.")

_ACTIVE = EXPERIMENTS[ACTIVE_EXPERIMENT]
USE_DETRENDED_TARGETS = _ACTIVE["detrended"]
RESULTS_VERSION = "v1_five_windows_full1000_startup100"
NOAA_TL_SEARCH_VERSIONS = {
    1876: "v1_noaa_tl_shared_epochs_five_windows_full1000_startup100",
    1906: "v1_noaa_tl_shared_epochs_five_windows_full1000_startup100",
    1935: "v1_noaa_tl_shared_epochs_five_windows_full1000_startup100",
    1966: "v1_noaa_tl_shared_epochs_five_windows_full1000_startup100",
    1996: "v1_noaa_tl_shared_epochs_1996_2025_full1000_startup100",
}
RESULTS_ROOT = _ACTIVE["results_root"]
OPTUNA_ROOT = RESULTS_ROOT / "Optuna"
PREDICTIONS_ROOT = RESULTS_ROOT / "Predictions"
SELECTED_WINDOWS = ((1876, 1905), (1906, 1935), (1935, 1964),
                    (1966, 1995), (1996, 2025))
MAIN_WINDOW = (1996, 2025)
INPUT_MONTHS = 6  # months of gridded input (6 -> 336 samples, 12 -> 330 samples per 30-yr window)
FORECAST_MONTHS = 18  # forecast horizon in months (test_time_index stores lead-1 date; lead L = lead1 + L - 1)
FIGURE_ROOT = _ACTIVE["figure_root"]
TABLE_ROOT = _ACTIVE["table_root"]
RECORD_START_YEAR, RECORD_END_YEAR = 1871, 2025
OBSERVATION_PATHS = _ACTIVE["observation_paths"]
BASE_DETRENDING_CASES = {"NOAA", "HadISST"}
TWENTY_MEMBER_CASES = {"NOAA_10MIROC6_10CanESM5", "NOAA_20CMIP6"}
HADISST_SUPPLEMENTAL_CASES = {
    "HadI_PO",
    "HadI_OHC",
    "HadI_10MIROC6",
    "HadI_10MIROC6_10CanESM5",
    "10CMIP6_eval_HadI",
    "HadI_10CMIP6",
    "HadI_10CMIP6_TL",
    "HadI_20CMIP6",
}

SOURCE_DEFINITIONS = (
    ("source_1", "NOAA", "SST (NOAA)", "NOAA"),
    ("source_2", "HadI", "SST (HadISST)", "HadI"),
    ("source_3", "NOAA_PO", r"SST (NOAA$_{\mathrm{Pac}}$)", "NOAA"),
    ("source_4", "NOAA_OHC", "SST (NOAA)+OHC300", "NOAA"),
    ("source_5", "NOAA_10MIROC6", "SST (NOAA+10MIROC6)", "NOAA"),
    ("source_6", "NOAA_10MIROC6_10CanESM5", "SST (NOAA+10MIROC6+10CanESM5)", "NOAA"),
    ("source_7", "10CMIP6", "SST (10CMIP6)", "NOAA"),
    ("source_8", "NOAA_10CMIP6", "SST (NOAA+10CMIP6)", "NOAA"),
    ("source_9", "NOAA_10CMIP6_TL", "SST (TL-10CMIP6+NOAA)", "NOAA"),
    ("source_10", "NOAA_20CMIP6", "SST (NOAA+20CMIP6)", "NOAA"),
)


def validate_configuration():
    windows = tuple(tuple(map(int, w)) for w in SELECTED_WINDOWS)
    if len(windows) != 5 or len(set(windows)) != 5:
        raise ValueError("Configure exactly five distinct windows.")
    for start, end in windows:
        if end - start != 29 or start < RECORD_START_YEAR or end > RECORD_END_YEAR:
            raise ValueError(f"Invalid 30-year window: {(start, end)}")
    if tuple(MAIN_WINDOW) not in windows:
        raise ValueError("MAIN_WINDOW must be one of the five configured windows.")
    if INPUT_MONTHS not in (6, 12) or FORECAST_MONTHS != 18:
        raise ValueError("Choose input 6 or 12 months and 18 forecast leads.")
    if not RESULTS_VERSION or RESULTS_VERSION in (".", "..") or any(c in RESULTS_VERSION for c in '/\\:'):
        raise ValueError("The results version must be a valid experiment identifier.")
    return windows


def output_directories():
    validate_configuration()
    return FIGURE_ROOT, TABLE_ROOT


def get_dl_sources(sample_size=None, *, detrended=USE_DETRENDED_TARGETS):
    validate_configuration()
    archive_root = DETRENDING_ROOT if detrended else ORIGINAL_RESULTS_ROOT
    prediction_root = PREDICTIONS_ROOT if detrended == USE_DETRENDED_TARGETS else archive_root / "Predictions"
    sources = []
    for sid, experiment, label, observation in SOURCE_DEFINITIONS:
        experiment = "HadISST" if detrended and experiment == "HadI" else experiment
        directory = prediction_root / experiment
        source = dict(id=sid, experiment=experiment, label=label,
                      pickle_dir=directory, observation=observation, detrended=detrended)
        if ACTIVE_EXPERIMENT == "full_detrending" and detrended:
            source["data_mode"] = "full_detrending"
            source["search_version"] = "full_detrending_equal_epochs_v1"
        if sample_size is not None:
            source["sample_size"] = int(sample_size)
        sources.append(source)
    return sources


def parse_start_year(path):
    name = Path(path).name
    match = re.fullmatch(r"(\d{4})_(\d{4})\.pickle", name)
    if match:
        return int(match.group(1))
    match = re.search(r"_(\d{4})_", name)
    if match is None:
        raise ValueError(f"Cannot parse window year: {name}")
    return int(match.group(1))


def parse_input_months(path, default=None):
    match = re.search(r"input(\d+)", Path(path).name)
    return int(match.group(1)) if match else int(INPUT_MONTHS if default is None else default)


def selected_prediction_file(source, window):
    window = tuple(map(int, window))
    if window not in validate_configuration():
        raise ValueError(f"Window is not in the configured five: {window}")
    directory = Path(source["pickle_dir"])
    path = directory / f"{window[0]}_{window[1]}.pickle"
    if not path.is_file():
        raise FileNotFoundError(f"Missing window-specific prediction: {path}")
    return path


def load_prediction_arrays(path):
    with Path(path).open("rb") as handle:
        payload = pickle.load(handle)
    pred, obs = np.asarray(payload["predict_value"], dtype=float), np.asarray(payload["real_value"], dtype=float)
    if pred.ndim != 2 or pred.shape != obs.shape:
        raise ValueError("Prediction and observation must be identically shaped 2D arrays.")
    return pred, obs


def expected_search_version(source, window):
    """Resolve the recorded study version for each configured experiment/window."""
    if "search_version" in source:
        return source["search_version"]
    if source["experiment"] == "NOAA_10CMIP6_TL":
        return NOAA_TL_SEARCH_VERSIONS[int(window[0])]
    return RESULTS_VERSION


@lru_cache(maxsize=2)
def detrended_observation(observation):
    """Read the archived, full-precision NOAA or HadISST target series."""
    path = DETRENDING_OBSERVATION_PATHS[observation]
    with xr.open_dataset(path) as dataset:
        values = dataset["sst"].load()
    months = pd.DatetimeIndex(values.time.values).to_period("M")
    expected = pd.period_range(f"{RECORD_START_YEAR}-01", f"{RECORD_END_YEAR}-12", freq="M")
    if values.dims != ("time",) or not months.equals(expected) or not np.isfinite(values.values).all():
        raise ValueError(f"Expected a complete monthly detrended index: {path}")
    return pd.Series(values.values.astype(float), index=months)


def validate_detrended_payload(payload, source, window, dates, input_months):
    """Verify the archive protocol and pair forecasts with native target values."""
    config = payload["config"]
    case = source["experiment"]
    # Legacy JASMIN archive batch identifiers ("DT01", "DT01_Extended", "DT01_20CMIP6", "DT01_HadISST")
    # stored inside archived prediction metadata; kept for strict provenance validation.
    if case in BASE_DETRENDING_CASES:
        batch = "DT01"
    elif case in TWENTY_MEMBER_CASES:
        batch = "DT01_20CMIP6"
    elif case in HADISST_SUPPLEMENTAL_CASES:
        batch = "DT01_HadISST"
    else:
        batch = "DT01_Extended"
    expected_observations = ("HadI", "HadISST") if source["observation"] == "HadI" else ("NOAA",)
    expected_case = batch if batch == "DT01" else case
    if source.get("data_mode") == "full_detrending":
        expected_case = case
        batch = "full_detrending_equal_epochs_v1"
        if config.get("data_mode") != "full_detrending":
            raise ValueError("Expected full-detrending predictors")
    elif case == "NOAA_10CMIP6_TL":
        batch = "target_detrending_equal_epochs_v1"
        if (config.get("data_mode") != "target_detrending"
                or config.get("pretrain_epoch_rule") != "same_as_finetuning"
                or payload.get("completed_trials") != 1000):
            raise ValueError("Expected the completed equal-epoch NOAA transfer rerun")
    if (config["experiment"] != expected_case
            or config["search_version"] != batch or config["observation"] not in expected_observations
            or tuple(map(int, config["validation_period"])) != tuple(window)
            or config["input_length"] != input_months or config["leading_time"] != FORECAST_MONTHS
            or config["validation_samples"] != len(dates) or config["seed"] != 0
            or config["target_complete_trials"] != 1000 or config["smoke"]
            or config["validation_role"] != "retrospective_tuning_and_refit_evaluation"):
        raise ValueError(f"Prediction protocol differs from the detrended archive: {case}, {window}")
    observed = detrended_observation(source["observation"])
    first_months = dates.to_period("M")
    native = np.column_stack([observed.loc[first_months + offset] for offset in range(FORECAST_MONTHS)])
    saved = np.asarray(payload["real_value"])
    np.testing.assert_array_equal(saved, native.astype(saved.dtype), err_msg=f"Wrong observations: {case}, {window}")
    return native


def validate_prediction_payload(payload, source, window, *, input_months=None):
    """Check completed window-specific predictions before producing paired rows."""
    input_months = INPUT_MONTHS if input_months is None else int(input_months)
    start, end = map(int, window)
    if input_months not in (6, 12) or end - start != 29:
        raise ValueError("Invalid input length or window length.")
    pred = np.asarray(payload["predict_value"], dtype=float)
    obs = np.asarray(payload["real_value"], dtype=float)
    expected = (360 - input_months - FORECAST_MONTHS, FORECAST_MONTHS)
    if pred.shape != expected or obs.shape != expected:
        raise ValueError(f"Expected arrays {expected}, got {pred.shape}, {obs.shape}")
    if not np.isfinite(pred).all() or not np.isfinite(obs).all():
        raise ValueError("Prediction arrays contain non-finite values.")
    dates = pd.date_range(f"{start}-01-01", f"{end}-12-01", freq="MS")[input_months:-FORECAST_MONTHS]
    if "test_time_index" not in payload:
        raise ValueError("Formal prediction requires recorded lead-1 target dates.")
    recorded = pd.DatetimeIndex(pd.to_datetime(payload["test_time_index"]))
    if not recorded.equals(dates):
        raise ValueError("Recorded lead-1 dates do not match the configured window.")
    if source.get("detrended", False):
        return pred, validate_detrended_payload(payload, source, window, dates, input_months), dates

    config, split = payload.get("config", {}), payload.get("split", {})
    if not isinstance(config, dict) or not isinstance(split, dict):
        raise ValueError("Prediction config/split must be dictionaries.")
    if int(config.get("input_length", input_months)) != input_months:
        raise ValueError("Prediction input length differs from plotting configuration.")
    if config.get("experiment", source["experiment"]) != source["experiment"]:
        raise ValueError("Prediction belongs to a different model configuration.")
    if split and (int(split.get("test_start", start)) != start or int(split.get("test_end", end)) != end):
        raise ValueError("Prediction split differs from the selected window.")
    if not split or "test_start" not in split or "test_end" not in split:
        raise ValueError("Formal prediction requires recorded window split metadata.")
    if payload.get("complete") is not True or payload.get("schema_version") != 1:
        raise ValueError("Formal prediction requires schema 1 and complete=True.")
    required = ("experiment", "search_version", "input_length", "leading_time",
                "prediction_period", "tuning_period", "source", "validation_role")
    if any(key not in config for key in required):
        raise ValueError("Missing formal prediction provenance.")
    expected_version = expected_search_version(source, window)
    if config["search_version"] != expected_version or config["leading_time"] != FORECAST_MONTHS:
        raise ValueError("Prediction experiment version or lead count differs.")
    expected_period = [str(start), str(end)]
    for period in (config["prediction_period"], config["tuning_period"],
                   config["source"].get("tuning_period")):
        if list(map(str, period or [])) != expected_period:
            raise ValueError("Tuning and evaluation must match the selected window.")
    if payload.get("source") != config["source"]:
        raise ValueError("Prediction source metadata differ from frozen parameters.")
    if config["validation_role"] != "tuning_window_best_parameter_refit_not_independent_test":
        raise ValueError("Unrecognized formal evaluation role.")
    return pred, obs, dates


def load_source_forecast_table(source, base_year=1871, input_months=None, leads=None,
                               value_names=("pred", "real"), windows=None):
    validate_configuration()
    input_months = INPUT_MONTHS if input_months is None else int(input_months)
    if input_months != INPUT_MONTHS:
        raise ValueError("Change the shared INPUT_MONTHS configuration for all plots.")
    windows = (MAIN_WINDOW,) if windows is None else tuple(windows)
    selected_leads = tuple(range(1, FORECAST_MONTHS + 1)) if leads is None else tuple(map(int, leads))
    if not selected_leads or len(set(selected_leads)) != len(selected_leads) or any(l < 1 or l > FORECAST_MONTHS for l in selected_leads):
        raise ValueError("Leads must be unique one-based integers from 1 to 18.")
    frames = []
    for window in windows:
        window = tuple(map(int, window))
        path = selected_prediction_file(source, window)
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        pred, obs, lead1_dates = validate_prediction_payload(payload, source, window, input_months=input_months)
        window_id = f"{window[0]}_{window[1]}"
        for lead in selected_leads:
            dates = lead1_dates + pd.DateOffset(months=lead - 1)
            month_index = (dates.year - int(base_year)) * 12 + dates.month - 1
            frames.append(pd.DataFrame({
                "source_id": source["id"], "label": source["label"],
                "window_id": window_id, "window_start": window[0], "window_end": window[1],
                "tuning_window_id": window_id, "pickle_year": window[0],
                "target_date": dates, "abs_month": month_index, "target_month": month_index,
                "year": dates.year, "month": dates.month, "lead": lead, "leading": lead,
                "input_len": input_months,
                "input_start_month": (dates - pd.DateOffset(months=input_months + lead - 1)).month,
                "first_forecast_month": lead1_dates.month,
                value_names[0]: pred[:, lead - 1], value_names[1]: obs[:, lead - 1],
            }))
    if not frames:
        raise ValueError("No windows were selected.")
    return pd.concat(frames, ignore_index=True)


def load_forecasts(windows=None, leads=None, sources=None, common_months=True, value_names=("pred", "real")):
    sources = get_dl_sources() if sources is None else list(sources)
    if not sources or len({s["id"] for s in sources}) != len(sources):
        raise ValueError("Choose distinct model configurations.")
    if len({source.get("detrended", False) for source in sources}) > 1:
        raise ValueError("Forecast configurations must use the same target scale.")
    table = pd.concat([load_source_forecast_table(s, leads=leads, windows=windows,
                        value_names=value_names) for s in sources], ignore_index=True)
    if common_months:
        keys = ["window_id", "lead", "target_date"]
        counts = table.groupby(keys).source_id.nunique()
        common = counts[counts == len(sources)].reset_index()[keys]
        table = table.merge(common, on=keys, validate="many_to_one")
        if table.empty:
            raise ValueError("No common target months within the selected windows/leads.")
    return table


def validate_pickle_source_dirs(sources):
    for source in sources:
        for window in SELECTED_WINDOWS:
            selected_prediction_file(source, window)
