"""Shared experiment definitions, CMIP6 member lists, and path/config builders.

This module is the single source of truth for:
- Explicit CMIP6 member subsets (matching ``shared_core/Readme_CMIP6.txt``)
- The 10 Chapter 1 experiment configurations
- Non-overlapping train/validation window splitting
- Data path resolution across ``target_detrending``, ``original``, and ``full_detrending``
"""

from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "Data"
TARGET_DETRENDING_ROOT = PROJECT_ROOT / "Five_Window_Nino34_Target_Detrending"
FULL_DETRENDING_ROOT = PROJECT_ROOT / "Five_Window_Full_Detrending"

RECORD_START_YEAR = 1871
RECORD_END_YEAR = 2025
FIVE_WINDOW_START_YEARS = (1876, 1906, 1935, 1966, 1996)

REGIONS = {
    "global": {
        "lat_range": (-60, 60),
        "lon_range": (0, 357.5),
        "field_shape": (49, 144),
    },
    "pacific": {
        "lat_range": (-20, 20),
        "lon_range": (160, 300),
        "field_shape": (17, 57),
    },
}

# Explicit CMIP6 member lists (see shared_core/Readme_CMIP6.txt; never auto-discover).
MIROC6_MEMBERS = tuple(f"MIROC6_hist_r{i}" for i in range(1, 11))
CANESM5_MEMBERS = tuple(f"CanESM5_hist_r{i}" for i in range(1, 11))

CMIP6_10_MEMBERS = (
    "CanESM5_hist_r1",
    "CESM2_hist_r1",
    "CMCC-CM2-SR5_hist_r1",
    "EC-Earth3_hist_r1",
    "FGOALS-f3-L_hist_r1",
    "GFDL-CM4_hist_r1",
    "MIROC6_hist_r1",
    "CIESM_hist_r1",
    "MRI-ESM2-0_hist_r1",
    "NorCPM1_hist_r1",
)

CMIP6_20_MEMBERS = (
    "ACCESS-CM2_hist_r1",
    "BCC-ESM1_hist_r1",
    "CAMS-CSM1-0_hist_r1",
    "CanESM5_hist_r1",
    "CESM2_hist_r1",
    "CIESM_hist_r1",
    "CMCC-CM2-SR5_hist_r1",
    "EC-Earth3-AerChem_hist_r1",
    "EC-Earth3_hist_r1",
    "FGOALS-f3-L_hist_r1",
    "FIO-ESM-2-0_hist_r1",
    "GFDL-CM4_hist_r1",
    "GISS-E2-1-G_hist_r1",
    "MIROC6_hist_r1",
    "IPSL-CM6A-LR_hist_r1",
    "FGOALS-g3_hist_r1",
    "MPI-ESM-1-2-HAM_hist_r1",
    "MRI-ESM2-0_hist_r1",
    "NorCPM1_hist_r1",
    "NorESM2-LM_hist_r1",
)

EXPERIMENTS = {
    "NOAA": dict(
        observation="NOAA",
        variables=("sst",),
        region="global",
        mode="obs_only",
        members=(),
    ),
    "HadISST": dict(
        observation="HadISST",
        variables=("sst",),
        region="global",
        mode="obs_only",
        members=(),
    ),
    "NOAA_PO": dict(
        observation="NOAA",
        variables=("sst",),
        region="pacific",
        mode="obs_only",
        members=(),
    ),
    "NOAA_OHC": dict(
        observation="NOAA",
        variables=("sst", "ohc"),
        region="global",
        mode="obs_only",
        members=(),
    ),
    "NOAA_10MIROC6": dict(
        observation="NOAA",
        variables=("sst",),
        region="global",
        mode="obs_cmip6",
        members=MIROC6_MEMBERS,
    ),
    "NOAA_10MIROC6_10CanESM5": dict(
        observation="NOAA",
        variables=("sst",),
        region="global",
        mode="obs_cmip6",
        members=MIROC6_MEMBERS + CANESM5_MEMBERS,
    ),
    "10CMIP6": dict(
        observation="NOAA",
        variables=("sst",),
        region="global",
        mode="cmip6_only",
        members=CMIP6_10_MEMBERS,
    ),
    "NOAA_10CMIP6": dict(
        observation="NOAA",
        variables=("sst",),
        region="global",
        mode="obs_cmip6",
        members=CMIP6_10_MEMBERS,
    ),
    "NOAA_10CMIP6_TL": dict(
        observation="NOAA",
        variables=("sst",),
        region="global",
        mode="transfer",
        members=CMIP6_10_MEMBERS,
    ),
    "NOAA_20CMIP6": dict(
        observation="NOAA",
        variables=("sst",),
        region="global",
        mode="obs_cmip6",
        members=CMIP6_20_MEMBERS,
    ),
}

STANDARD_EXPERIMENTS = tuple(EXPERIMENTS)
HADISST_VARIANTS = {
    ("10CMIP6_eval_HadI" if name == "10CMIP6" else name.replace("NOAA", "HadI")): name
    for name in STANDARD_EXPERIMENTS if name not in ("NOAA", "HadISST")
}
ALL_SPECS = {**EXPERIMENTS, **{
    variant: dict(EXPERIMENTS[standard], observation="HadISST")
    for variant, standard in HADISST_VARIANTS.items()
}}

EXPERIMENT_ALIASES = {
    "HadI": "HadISST",
}

DEFAULT_SEARCH_SPACE = {
    "lr": [1e-4, 2e-3],
    "batch_size": [128, 256, 512, 1024],
    "max_epochs": [10, 15, 20, 25, 30],
    "optimizer": ["Adam", "AdamW"],
    "M_1": [16, 32, 64],
    "M_2": [16, 32, 64],
    "M_3": [16, 32, 64],
    "N_Num": [16, 32, 64, 128, 256, 512],
}

DEFAULT_OPTIMIZER_SETTINGS = {
    "Adam": {"weight_decay": 0.0, "betas": [0.9, 0.999], "eps": 1e-8},
    "AdamW": {"weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8},
}


def canonical_experiment_name(name):
    """Resolve legacy aliases (e.g., 'HadI' -> 'HadISST') and validate."""
    resolved = EXPERIMENT_ALIASES.get(name, name)
    if resolved not in ALL_SPECS:
        valid = ", ".join(ALL_SPECS)
        raise ValueError(f"Unknown experiment {name!r}. Valid choices: {valid}")
    return resolved


def resolve_device(device_setting="auto"):
    """Select 'cuda' or 'cpu' based on top-level configuration."""
    if device_setting == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_setting == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "DEVICE='cuda' was requested, but torch.cuda.is_available() is False. "
                "Set DEVICE='auto' or DEVICE='cpu' to run on CPU."
            )
        return "cuda"
    if device_setting == "cpu":
        return "cpu"
    raise ValueError(f"DEVICE must be 'auto', 'cuda', or 'cpu', got {device_setting!r}")


def build_window_splits(
    test_start_year,
    input_length=6,
    leading_time=18,
    test_length_years=30,
    record_start=RECORD_START_YEAR,
    record_end=RECORD_END_YEAR,
):
    """Build strictly non-overlapping observation train periods and test dates.

    Segments too short to yield at least one sliding sample
    (months <= input_length + leading_time) are omitted automatically.
    """
    test_start = int(test_start_year)
    test_end = test_start + int(test_length_years) - 1
    if test_start < record_start or test_end > record_end:
        raise ValueError(
            f"Window {test_start}-{test_end} falls outside {record_start}-{record_end}."
        )
    if input_length not in (3, 6, 12):
        raise ValueError(f"input_length must be 3, 6, or 12; got {input_length!r}")
    if leading_time not in (6, 12, 18):
        raise ValueError(f"leading_time must be 6, 12, or 18; got {leading_time!r}")

    min_months = input_length + leading_time
    candidates = ((record_start, test_start - 1), (test_end + 1, record_end))
    train_periods = [
        [str(start), str(end)]
        for start, end in candidates
        if end >= start and (end - start + 1) * 12 > min_months
    ]
    observation_train_samples = sum(
        (int(end) - int(start) + 1) * 12 - min_months for start, end in train_periods
    )
    validation_months = int(test_length_years) * 12
    validation_samples = validation_months - min_months
    if validation_samples <= 0:
        raise ValueError("Validation window is too short for input_length + leading_time.")

    first_target = pd.Timestamp(f"{test_start}-01-01") + pd.DateOffset(months=input_length)
    test_time_index = pd.date_range(first_target, periods=validation_samples, freq="MS")

    return {
        "train_periods": train_periods,
        "validation_period": [str(test_start), str(test_end)],
        "observation_train_samples": observation_train_samples,
        "validation_samples": validation_samples,
        "test_time_index": test_time_index,
        "window_tag": f"{test_start}_{test_end}",
    }


def resolve_data_paths(
    experiment_name,
    data_mode="target_detrending",
    data_root=DATA_ROOT,
    full_detrended_sst_dir=None,
):
    """Return input NetCDF file paths required by shared_core.training.prepare_data."""
    name = canonical_experiment_name(experiment_name)
    case = ALL_SPECS[name]
    root = Path(data_root)
    obs_product = case["observation"]

    if data_mode not in ("target_detrending", "original", "full_detrending"):
        raise ValueError(
            "DATA_MODE must be 'target_detrending', 'original', or 'full_detrending'; "
            f"got {data_mode!r}"
        )

    obs_sst_files = {
        "NOAA": root / "Obs" / "SST" / "SST_NOAA_1871-2025.nc",
        "HadISST": root / "Obs" / "SST" / "SST_HadI_1871-2025.nc",
    }
    original_enso_files = {
        "NOAA": root / "Obs" / "ENSO" / "nino34_NOAA_1871-2025.nc",
        "HadISST": root / "Obs" / "ENSO" / "nino34_HadI_1871-2025.nc",
    }
    detrended_enso_files = {
        "NOAA": root / "Detrended" / "Obs" / "NOAA_1871_2025_Nino34.nc",
        "HadISST": root / "Detrended" / "Obs" / "HadISST_1871_2025_Nino34.nc",
    }

    if data_mode == "full_detrending":
        prepared_dir = (
            FULL_DETRENDING_ROOT / "Data" / "Prepared"
            if full_detrended_sst_dir is None
            else Path(full_detrended_sst_dir)
        )
        candidates = (
            prepared_dir / "Obs" / "SST" / obs_sst_files[obs_product].name,
            prepared_dir / f"{obs_product}_SST_1871_2025_Full_Detrending.nc",
            # Legacy pilot filename ("DT02" was the internal codename for full detrending).
            prepared_dir / f"{obs_product}_SST_1871_2025_DT02.nc",
        )
        obs_sst = next((p for p in candidates if p.is_file()), candidates[0])
        obs_enso = detrended_enso_files[obs_product]
    elif data_mode == "target_detrending":
        obs_sst = obs_sst_files[obs_product]
        obs_enso = detrended_enso_files[obs_product]
    else:
        obs_sst = obs_sst_files[obs_product]
        obs_enso = original_enso_files[obs_product]

    predictor_root = prepared_dir if data_mode == "full_detrending" else root
    paths = {"obs_sst": obs_sst, "obs_enso": obs_enso}
    if "ohc" in case["variables"]:
        paths["obs_ohc"] = predictor_root / "Obs" / "OHC" / "ohc300_SODA_ORAS5_1871-2025.nc"

    for member in case["members"]:
        paths[f"sst:{member}"] = predictor_root / "CMIP6" / "SST" / f"sst_{member}.nc"
        if data_mode in ("target_detrending", "full_detrending"):
            paths[f"enso:{member}"] = root / "Detrended" / "CMIP6" / f"{member}_Nino34.nc"
        else:
            paths[f"enso:{member}"] = root / "CMIP6" / "ENSO" / f"nino34_{member}.nc"

    missing = [str(p) for p in paths.values() if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required data file(s):\n  " + "\n  ".join(missing)
        )
    return paths


def build_experiment_config(
    experiment_name,
    test_start_year,
    *,
    data_mode="target_detrending",
    search_version="local_tpe",
    input_length=6,
    leading_time=18,
    test_length_years=30,
    seed=0,
    target_complete_trials=1000,
    startup_trials=100,
    pretrain_epoch_rule="fixed",
    pretrain_epochs=10,
    search_space=None,
    optimizer_settings=None,
    cpu_threads=4,
):
    """Build a complete configuration dict compatible with shared_core."""
    name = canonical_experiment_name(experiment_name)
    case = ALL_SPECS[name]
    region = REGIONS[case["region"]]
    split = build_window_splits(
        test_start_year,
        input_length=input_length,
        leading_time=leading_time,
        test_length_years=test_length_years,
    )
    if pretrain_epoch_rule not in ("fixed", "same_as_finetuning"):
        raise ValueError(
            "PRETRAIN_EPOCH_RULE must be 'fixed' or 'same_as_finetuning'; "
            f"got {pretrain_epoch_rule!r}"
        )
    if case["mode"] == "transfer" and pretrain_epoch_rule == "fixed" and pretrain_epochs < 1:
        raise ValueError("PRETRAIN_EPOCHS must be a positive integer for transfer learning.")

    space = deepcopy(DEFAULT_SEARCH_SPACE if search_space is None else search_space)
    opt_settings = deepcopy(
        DEFAULT_OPTIMIZER_SETTINGS if optimizer_settings is None else optimizer_settings
    )

    return {
        "experiment": name,
        "search_version": search_version,
        "data_mode": data_mode,
        "observation": case["observation"],
        "variables": list(case["variables"]),
        "region": case["region"],
        "mode": case["mode"],
        "members": list(case["members"]),
        "lat_range": list(region["lat_range"]),
        "lon_range": list(region["lon_range"]),
        "field_shape": list(region["field_shape"]),
        "time_range": [str(RECORD_START_YEAR), str(RECORD_END_YEAR)],
        "train_periods": split["train_periods"],
        "validation_period": split["validation_period"],
        "observation_train_samples": split["observation_train_samples"],
        "validation_samples": split["validation_samples"],
        "input_length": int(input_length),
        "leading_time": int(leading_time),
        "seed": int(seed),
        "target_complete_trials": int(target_complete_trials),
        "startup_trials": int(startup_trials),
        "search_space": space,
        "optimizer_settings": opt_settings,
        "pretrain_epoch_rule": pretrain_epoch_rule,
        "pretrain_epochs": int(pretrain_epochs) if case["mode"] == "transfer" else 0,
        "align_sst_months": True,
        "main_score_method": "all_18_mse",
        "direction": "maximize",
        "cpu_threads": int(cpu_threads),
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "cudnn_allow_tf32": True,
        "matmul_allow_tf32": False,
        "validation_role": "retrospective_tuning_and_refit_evaluation",
    }
