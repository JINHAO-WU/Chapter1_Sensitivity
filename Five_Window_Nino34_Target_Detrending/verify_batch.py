"""Validate the merged Optuna studies and their final seed 0 predictions."""

import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
import xarray as xr

_HERE = Path(__file__).resolve().parent
for _path in (_HERE.parent, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from combined_config import (
    ARCHIVE_CASES, BASELINE_PREDICTIONS, BATCH_CASES, BATCH_WINDOWS, HADISST_BATCH,
    INPUT_MONTHS, LEADS, ROOT, SEARCH_FILES, SEED, STATUS, TRIALS,
    EXTENDED_STRIDE, TL_BATCH, TL_VERSION, result_paths, training_data_path,
)
from shared_core import optuna_tpe_search as search, pipeline_utils as run_io, training
from shared_core.data_utils import set_random_seed


# Configuration for an explicit supplemental refit, if ever needed.
REFIT_CASE = os.environ.get("TARGET_DETRENDED_REFIT_CASE", os.environ.get("DT01_COMBINED_REFIT_CASE", ""))
REFIT_WINDOW = os.environ.get("TARGET_DETRENDED_REFIT_WINDOW", os.environ.get("DT01_COMBINED_REFIT_WINDOW", ""))
BASELINE_NAMES = {"HadISST": "HadI"}


def target_dates(config):
    year = config["validation_period"][0]
    first = pd.Timestamp(f"{year}-01-01") + pd.DateOffset(months=config["input_length"])
    return pd.date_range(first, periods=config["validation_samples"], freq="MS").to_numpy(dtype="datetime64[ns]")


def read_prediction(path, dates):
    with path.open("rb") as stream:
        data = pickle.load(stream)
    saved_dates = pd.DatetimeIndex(data["test_time_index"]).to_numpy(dtype="datetime64[ns]")
    np.testing.assert_array_equal(saved_dates, dates)
    for key in ("predict_value", "real_value"):
        data[key] = np.asarray(data[key], dtype=np.float64)
        if data[key].shape != (len(dates), LEADS) or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid {key}: {path.name}")
    return data


def validate_study(run, batch, case, window, provenance):
    recorded = run_io.read_json(run / "run_config.json")
    config = recorded["config"]
    # "DT01" is the legacy JASMIN archive batch ID for the base NOAA/HadISST runs.
    base_run = batch == "DT01"
    observation = case if base_run else ("HadI" if batch == HADISST_BATCH else "NOAA")
    if (config["seed"] != SEED or config["target_complete_trials"] != TRIALS
            or config["input_length"] != INPUT_MONTHS or config["leading_time"] != LEADS
            or config["validation_samples"] != 30 * 12 - INPUT_MONTHS - LEADS
            or tuple(map(int, config["validation_period"])) != window or config["smoke"]
            or config["search_version"] != (TL_VERSION if batch == TL_BATCH else batch)
            or config["observation"] != observation
            or config["experiment"] != (batch if base_run else case)):
        raise ValueError("Unexpected scientific protocol")
    best = search.validate_search(run, config)
    if best["completed_trials"] != TRIALS:
        raise ValueError("Best parameters export contains an unexpected trial count")
    batch_info = provenance["batches"][batch]
    if batch_info["source_sha256"] != recorded["source_sha256"]:
        raise ValueError("The historical source hashes do not match this study")
    files = dict(recorded["data_files"])
    if batch == TL_BATCH:
        if (config["data_mode"] != "target_detrending" or config["mode"] != "transfer"
                or config["pretrain_epoch_rule"] != "same_as_finetuning"):
            raise ValueError("Unexpected NOAA transfer protocol")
    elif files.pop("data_manifest")["sha256"] != batch_info["original_data_manifest_sha256"]:
        raise ValueError("Unexpected original data manifest")
    expected_keys = {"sst", "labels"} if base_run else {"obs_sst", "obs_enso"}
    for member in config.get("members", ()):
        expected_keys.update((f"sst:{member}", f"enso:{member}"))
    if "ohc" in config["variables"]:
        expected_keys.add("obs_ohc")
    if files.keys() != expected_keys:
        raise ValueError("The study recorded unexpected training input keys")
    paths, expected_hashes = {}, {}
    for key, record in files.items():
        lookup = f"{case}:{key}" if base_run else key
        item = batch_info["training_data"][lookup]
        if record["sha256"] != item["original_sha256"]:
            raise ValueError(f"Unexpected original input checksum: {key}")
        input_name = {"sst": "obs_sst", "labels": "obs_enso"}.get(key, key)
        paths[input_name] = training_data_path(item["path"])
        expected_hashes[input_name] = provenance["files"][item["path"]]
    for key, actual in run_io.data_fingerprints(paths).items():
        if actual["sha256"] != expected_hashes[key]:
            raise ValueError(f"Unexpected archived input checksum: {paths[key]}")
    return config, best, recorded, paths


def paired_months(batch, case, window, config, paths, prediction, provenance):
    dates = target_dates(config)
    months = pd.DatetimeIndex(dates).to_period("M").asi8[:, None] + np.arange(LEADS)
    with xr.open_dataset(paths["obs_enso"]) as labels:
        label_months = pd.DatetimeIndex(labels.time.values).to_period("M")
        positions = label_months.get_indexer(pd.PeriodIndex.from_ordinals(months.ravel(), freq="M"))
        if (positions < 0).any() or not label_months.is_unique:
            raise ValueError("Archived observation labels have missing or duplicate months")
        native, original = (labels[key].values[positions].reshape(months.shape)
                            for key in ("sst", "original_nino34"))
    filename = f"{window[0]}_{window[1]}.pickle"
    relative = f"Chapter1_Baseline/{case}/{filename}"
    baseline_case = BASELINE_NAMES.get(case, case)
    baseline_path = BASELINE_PREDICTIONS / baseline_case / filename
    if run_io.file_hash(baseline_path) != provenance["baselines"][relative]:
        raise ValueError(f"Chapter 1 baseline checksum differs from the archived manifest: {baseline_path}")
    baseline = read_prediction(baseline_path, dates)
    if (baseline["config"]["experiment"] != baseline_case
            or tuple(map(int, baseline["config"]["prediction_period"])) != window):
        raise ValueError("The Chapter 1 baseline identifies a different task")
    np.testing.assert_array_equal(baseline["real_value"], original.astype(np.float32))
    np.testing.assert_array_equal(prediction["real_value"], native.astype(np.float32))
    return pd.DataFrame({
        "batch": batch, "configuration": case, "observation": config["observation"],
        "start_year": window[0], "end_year": window[1],
        "lead": np.tile(np.arange(1, LEADS + 1), len(dates)),
        "target_month": pd.PeriodIndex.from_ordinals(months.ravel(), freq="M").to_timestamp(),
        "chapter1_prediction_C": baseline["predict_value"].ravel(),
        "original_observation_C": original.ravel(),
        "target_detrended_prediction_native_C": prediction["predict_value"].ravel(),
        "target_detrended_observation_native_C": native.ravel(),
    })


def validate_refit(prediction_path, weight_path, config, best, manifest):
    dates = target_dates(config)
    prediction = read_prediction(prediction_path, dates)
    weight_hash = run_io.file_hash(weight_path)
    if prediction["config"] != config or prediction["best_params"] != best["best_params"]:
        raise ValueError("Prediction configuration or parameters differ from the study")
    if config["search_version"] == TL_VERSION:
        refit = run_io.read_json(prediction_path.with_name(prediction_path.stem + "_refit_manifest.json"))
        study = result_paths(config["experiment"], config["validation_period"])[0]
        if (refit["config"] != config or refit["best_trial"] != best["best_trial"]
                or refit["best_params"] != best["best_params"] or prediction["completed_trials"] != TRIALS
                or refit["weights_sha256"] != weight_hash
                or refit["prediction_sha256"] != run_io.file_hash(prediction_path)
                or refit["selection_sha256"] != run_io.file_hash(study / "best_params.json")
                or refit["study_manifest_sha256"] != run_io.file_hash(study / "run_config.json")):
            raise ValueError("NOAA transfer refit manifest does not match study or outputs")
    elif (prediction["best_trial"] != best["best_trial"] or prediction["run_manifest"] != manifest
            or prediction["run_manifest_sha256"] != run_io.json_hash(manifest)
            or prediction["weights_sha256"] != weight_hash):
        raise ValueError("Refit provenance differs from its Optuna study or weights")
    score = -np.mean((prediction["real_value"] - prediction["predict_value"]) ** 2)
    np.testing.assert_allclose(-score, prediction["mean_mse"], rtol=1e-6, atol=1e-10)
    return prediction, {"prediction_sha256": run_io.file_hash(prediction_path), "weights_sha256": weight_hash}


def recover_refit(prediction_path, weight_path, config, best, manifest, paths):
    import torch
    from skorch.helper import SliceDataset

    if not torch.cuda.is_available() or run_io.package_versions() != manifest["packages"]:
        raise RuntimeError("Supplemental refit requires CUDA and the original study package versions")
    training_config = config
    # Legacy "DT01" archive configs store region/year bounds in nested fields.
    if config["experiment"] == "DT01":
        training_config = {**config, "lat_range": config["region"]["latitude"],
                           "lon_range": config["region"]["longitude"], "time_range": ["1871", "2025"],
                           "train_periods": [list(map(str, period)) for period in config["train_periods"]],
                           "validation_period": list(map(str, config["validation_period"])), "members": []}
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    with run_io.file_lock(prediction_path.with_suffix(".lock")):
        if prediction_path.exists():
            validate_refit(prediction_path, weight_path, config, best, manifest)
            return
        train, pretrain, validation = training.prepare_data(training_config, paths)
        training.configure_torch(config)
        set_random_seed(config["seed"])
        params = best["best_params"]
        net = training.make_net(params, config, "cuda")
        training.fit_trial(net, train, pretrain, config, params)
        predictions = np.asarray(net.predict(SliceDataset(validation, idx=0)))
        targets = np.stack([validation[i][1].numpy() for i in range(len(validation))])
        score, mse_by_lead, correlation = search.calculate_metrics(targets, predictions)
        temporary = weight_path.with_suffix(".pt.tmp")
        try:
            torch.save({key: value.detach().cpu() for key, value in net.module_.state_dict().items()}, temporary)
            run_io.replace_output(temporary, weight_path)
        finally:
            temporary.unlink(missing_ok=True)
        run_io.atomic_pickle(prediction_path, {
            "config": config, "run_manifest": manifest, "run_manifest_sha256": run_io.json_hash(manifest),
            "best_trial": best["best_trial"], "best_params": params, "weights_sha256": run_io.file_hash(weight_path),
            "test_time_index": target_dates(config), "predict_value": predictions, "real_value": targets,
            "Pearson": correlation, "mean_mse": -score, "mse_by_lead": mse_by_lead,
            "refit_source": "supplemental", "refit_inputs": run_io.data_fingerprints(paths),
            "refit_source_sha256": run_io.source_hashes(),
        })


def collect_results(snapshot, provenance, refit_task=None, include_baseline=True, batches=BATCH_CASES):
    expected_tasks = []
    for batch, cases in batches.items():
        stride = EXTENDED_STRIDE if batch == "DT01_Extended" else len(cases)
        for i, window in enumerate(BATCH_WINDOWS[batch]):
            for j, case in enumerate(cases):
                expected_tasks.append((batch, i * stride + j, case, window))
    if refit_task and refit_task not in {(case, window) for _, _, case, window in expected_tasks}:
        raise ValueError(f"Unknown supplemental task: {refit_task}")
    rows, paired = [], []
    for batch, index, case, window in expected_tasks:
        if refit_task and refit_task != (case, window):
            continue
        batch_status = snapshot["batches"][batch]
        tag = f"{batch}_{case}_{window[0]}_{window[1]}_seed{SEED}"
        run, prediction_path, weight_path = result_paths(case, window)
        trials, remote_prediction = batch_status["runs"].get(tag, [0, False])
        state, exit_code = batch_status["accounting"].get(str(index), ["UNKNOWN", ""])
        row = {"batch": batch, "configuration": case, "start_year": window[0], "end_year": window[1],
               "job_id": f"{batch_status['job']}_{index}", "slurm_state": state, "exit_code": exit_code,
               "completed_trials": trials, "remote_prediction": remote_prediction,
               "result_status": "pending", "optuna_path": run.relative_to(ROOT).as_posix(),
               "prediction_path": prediction_path.relative_to(ROOT).as_posix(),
               "weight_path": weight_path.relative_to(ROOT).as_posix()}
        rows.append(row)
        if not (run / "run_config.json").is_file():
            if trials == TRIALS:
                row["result_status"] = "awaiting_archive"
            continue
        try:
            if batch in (HADISST_BATCH, TL_BATCH):
                checksums = provenance["batches"][batch]["artifact_sha256"]
                artifacts = [*(run / name for name in SEARCH_FILES), prediction_path, weight_path]
                if batch == TL_BATCH:
                    artifacts.append(prediction_path.with_name(prediction_path.stem + "_refit_manifest.json"))
                for path in artifacts:
                    if run_io.file_hash(path) != checksums[path.relative_to(ROOT).as_posix()]:
                        raise ValueError(f"JASMIN checksum mismatch: {path}")
            config, best, manifest, paths = validate_study(run, batch, case, window, provenance)
            row.update(best_trial=best["best_trial"], best_mean_mse=-best["best_score"],
                       best_params=json.dumps(best["best_params"], sort_keys=True))
            if not prediction_path.is_file():
                row["result_status"] = "refit_needed"
                if not refit_task:
                    continue
                if state.split()[0] in {"RUNNING", "PENDING", "COMPLETING", "CONFIGURING", "REQUEUED", "UNKNOWN"}:
                    raise RuntimeError(f"Source job has no terminal state: {state}")
                recover_refit(prediction_path, weight_path, config, best, manifest, paths)
            prediction, hashes = validate_refit(prediction_path, weight_path, config, best, manifest)
            if include_baseline:
                paired.append(paired_months(batch, case, window, config, paths, prediction, provenance))
            row.update(result_status="verified", refit_source=prediction.get("refit_source", "archived"), **hashes)
        except (OSError, ValueError, KeyError, AssertionError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
            row.update(result_status="validation_failed", detail=(str(exc).splitlines() or [type(exc).__name__])[0])
    for batch in batches:
        records = [row for row in rows if row["batch"] == batch]
        if records:
            print(f"{batch}: {sum(row['result_status'] == 'verified' for row in records)}/{len(records)} verified.")
    return rows, paired


def main():
    snapshot = run_io.read_json(STATUS / "jasmin_snapshot.json")
    provenance = run_io.read_json(STATUS / "provenance.json")
    if REFIT_CASE and REFIT_WINDOW:
        window = tuple(map(int, REFIT_WINDOW.split("_")))
        rows, _ = collect_results(
            snapshot, provenance, (REFIT_CASE, window), include_baseline=BASELINE_PREDICTIONS.is_dir()
        )
        if rows[0]["result_status"] != "verified":
            raise RuntimeError(rows[0].get("detail", rows[0]["result_status"]))
        return
    # The supplemental HadISST runs have no five-window baseline comparison.
    rows, _ = collect_results(snapshot, provenance, include_baseline=False, batches=ARCHIVE_CASES)
    verified = sum(row["result_status"] == "verified" for row in rows)
    print(f"Standalone target-detrended verification: {verified}/{len(rows)} verified.")
    if verified != len(rows):
        failed = [row for row in rows if row["result_status"] != "verified"]
        raise RuntimeError(f"Verification failed for {len(failed)} task(s); first: {failed[0]}")


if __name__ == "__main__":
    main()
