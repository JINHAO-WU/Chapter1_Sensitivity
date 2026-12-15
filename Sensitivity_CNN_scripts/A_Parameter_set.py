"""Top-level configuration for local/VS Code HamCNN training and evaluation.

Edit the USER CONFIGURATION block below, then run ``python A_Main_Run.py``
(either from the repository root or from inside ``Sensitivity_CNN_scripts/``).
"""

from copy import deepcopy
import json
import math
from pathlib import Path
import sys


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared_core import experiment_registry as reg  # noqa: E402


# ==================== USER CONFIGURATION ====================
# Experiment choices (see shared_core/experiment_registry.py & shared_core/Readme_CMIP6.txt):
#   "NOAA"                     NOAA SST (observation-only)
#   "HadISST"                  HadISST SST (observation-only; alias "HadI" also accepted)
#   "NOAA_PO"                  Tropical Pacific NOAA SST (observation-only)
#   "NOAA_OHC"                 NOAA SST + SODA/ORAS5 OHC300 (observation-only)
#   "NOAA_10MIROC6"            NOAA + 10 MIROC6 members
#   "NOAA_10MIROC6_10CanESM5"  NOAA + 10 MIROC6 + 10 CanESM5 members
#   "10CMIP6"                  10 CMIP6 models only (validated on NOAA)
#   "NOAA_10CMIP6"             NOAA + 10 CMIP6 models
#   "NOAA_10CMIP6_TL"          10 CMIP6 pre-training -> NOAA fine-tuning
#   "NOAA_20CMIP6"             NOAA + 20 CMIP6 models
# Use a tuple of names (keep trailing comma for one item) or "ALL".
SELECTED_EXPERIMENTS = ("NOAA",)

# Data / target mode:
#   "target_detrending"  Current manuscript workflow (detrended Nino 3.4 targets in Data/Detrended/)
#   "original"           Legacy non-detrended Nino 3.4 targets in Data/Obs/ENSO/ & Data/CMIP6/ENSO/
#   "full_detrending"    Prepared full-detrended SST inputs + detrended targets (NOAA/HadISST SST-only)
DATA_MODE = "target_detrending"

# Start year(s) of each 30-year test window (each year Y tests [Y, Y+29]).
# Examples:
#   (1996,)                             -> single 1996-2025 window
#   (1876, 1906, 1935, 1966, 1996)      -> all five manuscript windows
#   tuple(range(1871, 1997))            -> all 126 sliding windows
TEST_START_YEARS = (1996,)
TEST_LENGTH_YEARS = 30

# Input window (3, 6, or 12 months) and forecast horizon (6, 12, or 18 months).
# Default 6 -> 336 test samples per 30-year window; 12 -> 330 test samples.
INPUT_LENGTH = 6
LEADING_TIME = 18

# Random seed and compute device ("auto", "cuda", or "cpu").
SEED = 0
DEVICE = "auto"
CPU_THREADS = 4

# Hyperparameter source:
#   "auto"    Load best_params.json from OPTUNA_SOURCE below
#   "manual"  Use MANUAL_PARAMETERS defined at the bottom of this file
PARAMETER_SOURCE = "auto"

# Where "auto" mode searches for best_params.json:
#   "archived_target_detrending" -> Five_Window_Nino34_Target_Detrending/Optuna/<exp>/<start>_<end>_seed<seed>/
#   "local_optuna"               -> Parameter_Research_Optuna/Optuna/<SEARCH_VERSION>/<exp>/<start>_<end>_seed<seed>/
OPTUNA_SOURCE = "archived_target_detrending"
SEARCH_VERSION = "local_tpe"

# Transfer-learning pretraining rule (used for NOAA_10CMIP6_TL):
#   "same_as_finetuning"  Match pretraining epochs to the selected max_epochs
#                         (matches active archived target-detrended TL runs)
#   "fixed"               Pretrain for PRETRAIN_EPOCHS (legacy pre-2026-12-15 fixed-10 setting)
PRETRAIN_EPOCH_RULE = "same_as_finetuning"
PRETRAIN_EPOCHS = 10

# Output controls
DATA_ROOT = reg.DATA_ROOT
OUTPUT_ROOT = SCRIPT_DIR / "Results"
RUN_VERSION = "local_run"
SKIP_COMPLETED = True
SAVE_MODEL_WEIGHTS = True
SAVE_DIAGNOSTIC_PLOT = False
FIGURE_DPI = 300

# Manual hyperparameters (used only when PARAMETER_SOURCE == "manual").
# You can freely edit any value here for quick local tests (e.g., max_epochs=5).
MANUAL_PARAMETERS = {
    "NOAA": dict(
        lr=0.0005, batch_size=256, max_epochs=15, optimizer="Adam",
        M_1=32, M_2=32, M_3=32, N_Num=128,
    ),
    "HadISST": dict(
        lr=0.0005, batch_size=256, max_epochs=15, optimizer="Adam",
        M_1=32, M_2=32, M_3=32, N_Num=128,
    ),
    "NOAA_PO": dict(
        lr=0.0005, batch_size=256, max_epochs=15, optimizer="Adam",
        M_1=32, M_2=32, M_3=32, N_Num=128,
    ),
    "NOAA_OHC": dict(
        lr=0.0005, batch_size=256, max_epochs=15, optimizer="Adam",
        M_1=32, M_2=32, M_3=32, N_Num=128,
    ),
    "NOAA_10MIROC6": dict(
        lr=0.0005, batch_size=512, max_epochs=10, optimizer="Adam",
        M_1=32, M_2=32, M_3=32, N_Num=128,
    ),
    "NOAA_10MIROC6_10CanESM5": dict(
        lr=0.0005, batch_size=512, max_epochs=10, optimizer="AdamW",
        M_1=32, M_2=32, M_3=32, N_Num=128,
    ),
    "10CMIP6": dict(
        lr=0.0005, batch_size=512, max_epochs=10, optimizer="AdamW",
        M_1=32, M_2=32, M_3=32, N_Num=128,
    ),
    "NOAA_10CMIP6": dict(
        lr=0.0005, batch_size=512, max_epochs=10, optimizer="AdamW",
        M_1=32, M_2=32, M_3=32, N_Num=128,
    ),
    "NOAA_10CMIP6_TL": dict(
        lr=0.0005, batch_size=512, max_epochs=10, optimizer="AdamW",
        M_1=32, M_2=32, M_3=32, N_Num=128,
    ),
    "NOAA_20CMIP6": dict(
        lr=0.0005, batch_size=512, max_epochs=10, optimizer="Adam",
        M_1=32, M_2=32, M_3=32, N_Num=128,
    ),
}
# ============================================================


def selected_experiments():
    """Return validated canonical experiment names selected above."""
    raw = tuple(reg.EXPERIMENTS) if SELECTED_EXPERIMENTS == "ALL" else SELECTED_EXPERIMENTS
    if isinstance(raw, str):
        raw = (raw,)
    names = tuple(reg.canonical_experiment_name(name) for name in raw)
    if not names or len(set(names)) != len(names):
        raise ValueError("SELECTED_EXPERIMENTS must list unique valid experiment names.")
    return names


def resolve_optuna_best_params_path(experiment_name, window_tag, seed):
    """Locate best_params.json for PARAMETER_SOURCE='auto'."""
    name = reg.canonical_experiment_name(experiment_name)
    folder = f"{window_tag}_seed{seed}"
    if OPTUNA_SOURCE == "archived_target_detrending":
        return reg.TARGET_DETRENDING_ROOT / "Optuna" / name / folder / "best_params.json"
    if OPTUNA_SOURCE == "local_optuna":
        return (
            PROJECT_ROOT
            / "Parameter_Research_Optuna"
            / "Optuna"
            / SEARCH_VERSION
            / name
            / folder
            / "best_params.json"
        )
    raise ValueError(
        "OPTUNA_SOURCE must be 'archived_target_detrending' or 'local_optuna'; "
        f"got {OPTUNA_SOURCE!r}"
    )


def validate_hyperparameters(params):
    """Validate that a hyperparameter dictionary can build a valid HamCNN."""
    required = ("lr", "batch_size", "max_epochs", "optimizer", "M_1", "M_2", "M_3", "N_Num")
    missing = [key for key in required if key not in params]
    if missing:
        raise ValueError(f"Missing hyperparameter keys: {missing}")
    lr = params["lr"]
    if not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError(f"lr must be finite and positive; got {lr!r}")
    for key in ("batch_size", "max_epochs", "M_1", "M_2", "M_3", "N_Num"):
        if type(params[key]) is not int or params[key] <= 0:
            raise ValueError(f"{key} must be a positive integer; got {params[key]!r}")
    if params["optimizer"] not in ("Adam", "AdamW"):
        raise ValueError(f"optimizer must be 'Adam' or 'AdamW'; got {params['optimizer']!r}")
    return {key: params[key] for key in required}


def load_parameters(experiment_name, window_tag, seed):
    """Load hyperparameters and provenance metadata from auto or manual source."""
    name = reg.canonical_experiment_name(experiment_name)
    if PARAMETER_SOURCE == "manual":
        params = validate_hyperparameters(deepcopy(MANUAL_PARAMETERS[name]))
        return params, {"parameter_source": "manual"}

    if PARAMETER_SOURCE == "auto":
        path = resolve_optuna_best_params_path(name, window_tag, seed)
        if not path.is_file():
            raise FileNotFoundError(
                f"Auto parameter file not found: {path}\n"
                "Run Parameter_Research_Optuna/optuna_tpe_search.py first, switch "
                "OPTUNA_SOURCE, or set PARAMETER_SOURCE = 'manual' in A_Parameter_set.py."
            )
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        target_trials = payload.get("config", {}).get("target_complete_trials")
        completed = payload.get("completed_trials", 0)
        if target_trials is not None and completed < target_trials:
            raise ValueError(
                f"Optuna study is incomplete ({completed}/{target_trials}): {path}"
            )
        if not payload.get("best_params"):
            raise ValueError(f"No best_params recorded in {path}")
        params = validate_hyperparameters(payload["best_params"])
        return params, {
            "parameter_source": "auto",
            "optuna_source": OPTUNA_SOURCE,
            "best_params_path": str(path.resolve()),
            "best_trial": payload.get("best_trial"),
            "best_score": payload.get("best_score"),
            "completed_trials": completed,
        }

    raise ValueError(
        f"PARAMETER_SOURCE must be 'auto' or 'manual'; got {PARAMETER_SOURCE!r}"
    )


def build_run_spec(experiment_name, test_start_year):
    """Build config, paths, hyperparameters, and output paths for one task."""
    name = reg.canonical_experiment_name(experiment_name)
    split = reg.build_window_splits(
        test_start_year,
        input_length=INPUT_LENGTH,
        leading_time=LEADING_TIME,
        test_length_years=TEST_LENGTH_YEARS,
    )
    params, param_meta = load_parameters(name, split["window_tag"], SEED)
    config = reg.build_experiment_config(
        name,
        test_start_year,
        data_mode=DATA_MODE,
        search_version=SEARCH_VERSION,
        input_length=INPUT_LENGTH,
        leading_time=LEADING_TIME,
        test_length_years=TEST_LENGTH_YEARS,
        seed=SEED,
        pretrain_epoch_rule=PRETRAIN_EPOCH_RULE,
        pretrain_epochs=PRETRAIN_EPOCHS,
        cpu_threads=CPU_THREADS,
    )
    paths = reg.resolve_data_paths(name, data_mode=DATA_MODE, data_root=DATA_ROOT)
    out_dir = Path(OUTPUT_ROOT) / RUN_VERSION / DATA_MODE / name
    tag = f"{split['window_tag']}_input{INPUT_LENGTH}_lead{LEADING_TIME}_seed{SEED}"
    return {
        "experiment": name,
        "window_tag": split["window_tag"],
        "test_time_index": split["test_time_index"],
        "config": config,
        "paths": paths,
        "params": params,
        "param_meta": param_meta,
        "output_dir": out_dir,
        "prediction_path": out_dir / f"{tag}.pickle",
        "weight_path": out_dir / f"{tag}_weights.pt",
        "config_path": out_dir / f"{tag}_run_config.json",
        "plot_path": out_dir / f"{tag}_skill.png",
    }
