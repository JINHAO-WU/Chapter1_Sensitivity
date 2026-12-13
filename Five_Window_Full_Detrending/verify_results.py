"""Read-only completion check for one JASMIN suite, including refits and target dates."""

import pickle

import numpy as np
import pandas as pd
import xarray as xr

import experiment_config as cfg
from shared_core import optuna_tpe_search as search, pipeline_utils as io


# Configuration. Run with the same TASK_SUITE as the Slurm array.
SUITE = cfg.TASK_SUITE


def check_predictions(path, config, best):
    with path.open("rb") as stream:
        result = pickle.load(stream)
    if (result["config"] != config or result["best_params"] != best["best_params"]
            or result["completed_trials"] != best["completed_trials"]):
        raise ValueError("Refit and selected study differ")
    start, end = config["validation_period"]
    inputs, leads = config["input_length"], config["leading_time"]
    months = pd.period_range(f"{start}-01", f"{end}-12", freq="M")
    first_targets = pd.DatetimeIndex(result["test_time_index"]).to_period("M")
    if not first_targets.equals(months[inputs:-leads]):
        raise ValueError("Incorrect lead-one dates")
    label = cfg.target_detrended_paths(config["observation"])["label"]
    with xr.open_dataset(label) as data:
        observed = data["sst"].sel(time=slice(start, end))
        if not pd.DatetimeIndex(observed.time.values).to_period("M").equals(months):
            raise ValueError("Unexpected observation months")
        expected = np.lib.stride_tricks.sliding_window_view(observed.values, leads)[inputs:-1]
    target, prediction = result["real_value"], result["predict_value"]
    np.testing.assert_array_equal(target, expected.astype(np.float32))
    score, mse, correlation = search.calculate_metrics(target, prediction)
    np.testing.assert_allclose(result["mse_by_lead"], mse)
    np.testing.assert_allclose(result["mean_mse"], -score)
    np.testing.assert_allclose(np.asarray(result["Pearson"], float), np.asarray(correlation, float))


def check_refit(directory, config):
    study = cfg.study_directory(directory, config)
    best = search.validate_search(study, config)
    if best["config"] != config or best["completed_trials"] != config["target_complete_trials"]:
        raise ValueError("Unexpected search configuration or budget")
    window = "_".join(config["validation_period"])
    out = directory / "Predictions" / config["experiment"]
    manifest = io.read_json(out / f"{window}_refit_manifest.json")
    if (manifest["config"] != config or manifest["best_trial"] != best["best_trial"]
            or manifest["best_params"] != best["best_params"]):
        raise ValueError("Refit manifest does not match best trial")
    prediction = out / f"{window}.pickle"
    for key, path in (("selection", study / "best_params.json"),
                      ("study_manifest", study / "run_config.json"),
                      ("prediction", prediction), ("weights", out / f"{window}_weights.pt")):
        if io.file_hash(path) != manifest[key + "_sha256"]:
            raise ValueError(f"Hash mismatch for {path}")
    check_predictions(prediction, config, best)


def main():
    directory = cfg.results_directory(SUITE)
    slots = cfg.task_slots(SUITE)
    passed = 0
    for index, (name, year) in enumerate(slots):
        config = cfg.task_config(SUITE, index)
        study = cfg.study_directory(directory, config)
        if not study.is_dir():
            print(index, name, year, "no study")
            continue
        try:
            check_refit(directory, config)
        except Exception as error:
            print(index, name, year, type(error).__name__, error)
            continue
        passed += 1
    print(f"{SUITE}: {passed}/{len(slots)} verified")
    return 0 if passed == len(slots) else 1


if __name__ == "__main__":
    raise SystemExit(main())
