"""Local/VS Code Optuna TPE hyperparameter search built on shared_core.

Edit the USER CONFIGURATION block below, then run directly:

    python Parameter_Research_Optuna/optuna_tpe_search.py

Interrupting (Ctrl+C / SIGTERM) preserves completed trials and the persisted
TPESampler RNG state (sampler_state.pkl). Re-running with the same settings
resumes cleanly up to N_TRIALS completed trials.
"""

from pathlib import Path
import sys
import time

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for _path in (PROJECT_ROOT, SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from shared_core import (  # noqa: E402
    experiment_registry as reg,
    optuna_tpe_search as search,
    pipeline_utils as io_utils,
)


# ==================== USER CONFIGURATION ====================
# Experiment choices (see shared_core/experiment_registry.py & shared_core/Readme_CMIP6.txt):
#   "NOAA", "HadISST" (or "HadI"), "NOAA_PO", "NOAA_OHC",
#   "NOAA_10MIROC6", "NOAA_10MIROC6_10CanESM5",
#   "10CMIP6", "NOAA_10CMIP6", "NOAA_10CMIP6_TL", "NOAA_20CMIP6"
# Use a tuple of names (keep trailing comma for one item) or "ALL".
SELECTED_EXPERIMENTS = ("NOAA",)

# Data / target mode:
#   "target_detrending"  Current manuscript workflow (Data/Detrended/ targets)
#   "original"           Legacy non-detrended targets (Data/Obs/ENSO/ & Data/CMIP6/ENSO/)
#   "full_detrending"    Prepared full-detrended SST + detrended targets (NOAA/HadISST SST-only)
DATA_MODE = "target_detrending"

# Start year(s) of each 30-year validation window (each year Y validates on [Y, Y+29]).
# Examples:
#   (1996,)                          -> 1996-2025 window
#   (1876, 1906, 1935, 1966, 1996)   -> all five manuscript windows
VALIDATION_START_YEARS = (1996,)
VALIDATION_LENGTH_YEARS = 30

# Input window (3, 6, or 12 months) and forecast horizon (6, 12, or 18 months).
INPUT_LENGTH = 6
LEADING_TIME = 18

# Study version & Optuna budget:
#   Change SEARCH_VERSION whenever you modify the search space or protocol.
#   For a quick local smoke test, set e.g. SEARCH_VERSION="smoke_test", N_TRIALS=5, STARTUP_TRIALS=3.
SEARCH_VERSION = "local_tpe"
N_TRIALS = 1000
STARTUP_TRIALS = 100
SEED = 0
LOG_EVERY_TRIALS = 5

# Compute device ("auto", "cuda", or "cpu") and CPU threads.
DEVICE = "auto"
CPU_THREADS = 4

# Transfer-learning pretraining rule (used for NOAA_10CMIP6_TL):
#   "same_as_finetuning"  Match pretraining epochs to each trial's sampled max_epochs
#                         (matches active archived target-detrended TL runs)
#   "fixed"               Pretrain for PRETRAIN_EPOCHS (legacy pre-2026-12-15 fixed-10 setting)
PRETRAIN_EPOCH_RULE = "same_as_finetuning"
PRETRAIN_EPOCHS = 10

# Hyperparameter search space (shared default Chapter 1 TPE space).
SEARCH_SPACE = {
    "lr": [1e-4, 2e-3],
    "batch_size": [128, 256, 512, 1024],
    "max_epochs": [10, 15, 20, 25, 30],
    "optimizer": ["Adam", "AdamW"],
    "M_1": [16, 32, 64],
    "M_2": [16, 32, 64],
    "M_3": [16, 32, 64],
    "N_Num": [16, 32, 64, 128, 256, 512],
}

# Data root and study output root (OUTPUT_ROOT is gitignored via **/Optuna/).
DATA_ROOT = reg.DATA_ROOT
OUTPUT_ROOT = SCRIPT_DIR / "Optuna"
# ============================================================


def selected_experiments():
    """Return validated canonical experiment names."""
    raw = tuple(reg.EXPERIMENTS) if SELECTED_EXPERIMENTS == "ALL" else SELECTED_EXPERIMENTS
    if isinstance(raw, str):
        raw = (raw,)
    names = tuple(reg.canonical_experiment_name(name) for name in raw)
    if not names or len(set(names)) != len(names):
        raise ValueError("SELECTED_EXPERIMENTS must list unique valid experiment names.")
    return names


def build_study_manifest(config, paths):
    """Build provenance manifest hashing shared_core, registry, and this driver."""
    return {
        "schema_version": 1,
        "config": config,
        "data_files": io_utils.data_fingerprints(paths),
        "source_sha256": io_utils.source_hashes(
            extra_files=[
                ("shared_core/experiment_registry.py", PROJECT_ROOT / "shared_core" / "experiment_registry.py"),
                ("driver", Path(__file__)),
            ]
        ),
        "packages": io_utils.package_versions(),
    }


def run_single_study(experiment_name, start_year, device):
    """Run or resume one Optuna TPE study for one experiment and window."""
    name = reg.canonical_experiment_name(experiment_name)
    config = reg.build_experiment_config(
        name,
        start_year,
        data_mode=DATA_MODE,
        search_version=SEARCH_VERSION,
        input_length=INPUT_LENGTH,
        leading_time=LEADING_TIME,
        test_length_years=VALIDATION_LENGTH_YEARS,
        seed=SEED,
        target_complete_trials=N_TRIALS,
        startup_trials=STARTUP_TRIALS,
        pretrain_epoch_rule=PRETRAIN_EPOCH_RULE,
        pretrain_epochs=PRETRAIN_EPOCHS,
        search_space=SEARCH_SPACE,
        cpu_threads=CPU_THREADS,
    )
    paths = reg.resolve_data_paths(name, data_mode=DATA_MODE, data_root=DATA_ROOT)
    window_tag = f"{config['validation_period'][0]}_{config['validation_period'][1]}"
    run_dir = Path(OUTPUT_ROOT) / SEARCH_VERSION / name / f"{window_tag}_seed{SEED}"
    manifest = build_study_manifest(config, paths)

    best_path = run_dir / "best_params.json"
    completed_before = (
        io_utils.read_json(best_path)["completed_trials"] if best_path.is_file() else 0
    )
    print(
        f"\n=== Optuna TPE: {name} | window={window_tag} | mode={DATA_MODE} "
        f"| progress={completed_before}/{N_TRIALS} | device={device} ===",
        flush=True,
    )
    started = time.monotonic()

    def log_progress(study):
        completed = search.completed_trials(study)
        if completed == 1 or completed % LOG_EVERY_TRIALS == 0 or completed == N_TRIALS:
            elapsed = time.monotonic() - started
            done_this_session = max(completed - completed_before, 1)
            print(
                f"[{name} {window_tag}] {completed}/{N_TRIALS} | "
                f"best trial #{study.best_trial.number} | "
                f"best mean MSE={-study.best_value:.6f} C^2 | "
                f"{elapsed / done_this_session:.1f} s/trial",
                flush=True,
            )

    best = search.run_search(
        config,
        paths,
        run_dir,
        device=device,
        manifest=manifest,
        after_trial=log_progress,
    )
    print(
        f"[DONE] {name} ({window_tag}) -> {best['completed_trials']}/{N_TRIALS} trials | "
        f"best trial #{best['best_trial']} | mean MSE={-best['best_score']:.6f}",
        flush=True,
    )
    print(f"Best params: {best['best_params']}", flush=True)
    print(f"Saved in   : {run_dir}", flush=True)
    return run_dir, best


def run_all():
    """Run Optuna TPE searches for all selected experiments and windows."""
    device = reg.resolve_device(DEVICE)
    experiments = selected_experiments()
    years = tuple(VALIDATION_START_YEARS)
    if not years:
        raise ValueError("VALIDATION_START_YEARS cannot be empty.")

    print(
        f"Device: {device}"
        + (f" ({torch.cuda.get_device_name()})" if device == "cuda" else "")
    )
    print(
        f"Data mode: {DATA_MODE} | Version: {SEARCH_VERSION} | "
        f"Experiments: {experiments} | Years: {years}"
    )

    results = []
    for experiment_name in experiments:
        for start_year in years:
            results.append(run_single_study(experiment_name, start_year, device))
    print(f"\nFinished {len(results)} Optuna study/studies.")
    return results


if __name__ == "__main__":
    run_all()
