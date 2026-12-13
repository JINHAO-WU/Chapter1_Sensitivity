"""Legacy two-product SST search. Use run_jasmin_task.py for the five-window suites."""

from pathlib import Path
import time

import torch

import experiment_config as cfg
from compare_with_target_detrended import compare
from shared_core import optuna_tpe_search as search
from shared_core.pipeline_utils import file_hash, file_lock, package_versions, read_json, source_hashes
from train_sst_only import prepare_training, train_product


# Configuration
COMPLETE_TRIALS = 1000
STARTUP_TRIALS = 100
LOG_EVERY_TRIALS = 10


def run_product(product):
    prepared = prepare_training(product)
    base_config, _, train, validation, _, _, preprocessing = prepared
    config = {
        **base_config,
        "experiment": product,
        "search_version": cfg.EXPERIMENT,
        "target_complete_trials": COMPLETE_TRIALS,
        "startup_trials": STARTUP_TRIALS,
        "preprocessing": {
            **base_config["preprocessing"],
            "sst": preprocessing["processing"],
        },
    }
    paths = cfg.target_detrended_paths(product)
    search_inputs = {
        "sst": cfg.prepared_sst(product),
        "target_detrended_label": paths["label"],
        "target_detrended_config": paths["config"],
        "target_detrended_prediction": paths["prediction"],
    }
    study_dir = cfg.SST_ONLY_TUNED_DIR / "Optuna" / product / f"{cfg.WINDOW_NAME}_seed{cfg.SEED}"
    prediction_dir = cfg.SST_ONLY_TUNED_DIR / "Predictions"
    manifest = {
        "schema_version": 1,
        "config": config,
        "input_sha256": {name: file_hash(path) for name, path in search_inputs.items()},
        "source_sha256": source_hashes(
            extra_files=[
                ("driver", Path(__file__)),
                ("training_entry", cfg.ROOT / "train_sst_only.py"),
            ]
        ),
        "packages": package_versions(),
    }

    with file_lock(study_dir.with_suffix(".lock")):
        best_path = study_dir / "best_params.json"
        completed_before = read_json(best_path)["completed_trials"] if best_path.is_file() else 0
        print(f"{product}: Optuna TPE {completed_before}/{COMPLETE_TRIALS}, GPU={torch.cuda.get_device_name()}", flush=True)
        started = time.monotonic()

        def progress(study):
            completed = search.completed_trials(study)
            if completed == 1 or completed % LOG_EVERY_TRIALS == 0 or completed == COMPLETE_TRIALS:
                elapsed = time.monotonic() - started
                print(
                    f"{product}: {completed}/{COMPLETE_TRIALS}, trial {study.best_trial.number}, "
                    f"best MSE={-study.best_value:.6f} degC^2, "
                    f"{elapsed / max(completed - completed_before, 1):.1f} s/trial this session",
                    flush=True,
                )

        best = search.run_search(
            config,
            search_inputs,
            study_dir,
            datasets=(train, None, validation),
            manifest=manifest,
            after_trial=progress,
        )
        if best["completed_trials"] != COMPLETE_TRIALS:
            raise RuntimeError(f"{product}: wait for the complete study before refitting")

        train_product(
            product,
            selection=best,
            study_dir=study_dir,
            prediction_dir=prediction_dir,
            prepared=prepared,
        )


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU (e.g., JASMIN orchid) is required to run Optuna studies.")
    for product in cfg.PRODUCTS:
        run_product(product)
    compare(cfg.SST_ONLY_TUNED_DIR / "Predictions", cfg.SST_ONLY_TUNED_DIR / "comparison")


if __name__ == "__main__":
    run()
