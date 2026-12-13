"""Run one indexed study and refit its winning parameters on the same split."""

import time

import numpy as np
import torch
from skorch.helper import SliceDataset

import experiment_config as cfg
from shared_core import data_utils, optuna_tpe_search as search, pipeline_utils as io, training


# Configuration
LOCAL_SLOT = 0


def refit(config, best, datasets, directory, study, device="cuda"):
    name = config["experiment"]
    window = "_".join(config["validation_period"])
    out = directory / "Predictions" / name
    out.mkdir(parents=True, exist_ok=True)
    prediction = out / f"{window}.pickle"
    weights = out / f"{window}_weights.pt"
    manifest = out / f"{window}_refit_manifest.json"
    selection = io.file_hash(study / "best_params.json")
    if manifest.exists():
        saved = io.read_json(manifest)
        if (saved["selection_sha256"] == selection and saved["config"] == config
                and saved["study_manifest_sha256"] == io.file_hash(study / "run_config.json")
                and io.file_hash(prediction) == saved["prediction_sha256"]
                and io.file_hash(weights) == saved["weights_sha256"]):
            return
        raise ValueError(f"Conflicting refit artifacts: {manifest}")
    params = best["best_params"]
    training.configure_torch(config)
    data_utils.set_random_seed(config["seed"])
    model = training.make_net(params, config, device)
    training.fit_trial(model, *datasets[:2], config, params)
    validation = datasets[2]
    forecast = np.asarray(model.predict(SliceDataset(validation, idx=0)))
    target = np.stack([validation[i][1].numpy() for i in range(len(validation))])
    if forecast.shape != (config["validation_samples"], config["leading_time"]):
        raise ValueError("Unexpected refit prediction shape")
    score, mse, correlations = search.calculate_metrics(target, forecast)
    split = cfg.registry.build_window_splits(int(config["validation_period"][0]),
                                             config["input_length"], config["leading_time"])
    staged = weights.with_suffix(".tmp")
    torch.save({k: v.detach().cpu() for k, v in model.module_.state_dict().items()}, staged)
    io.replace_output(staged, weights)
    io.atomic_pickle(prediction, dict(config=config, best_params=params, completed_trials=best["completed_trials"],
                                     test_time_index=split["test_time_index"],
                                     predict_value=forecast, real_value=target, Pearson=correlations,
                                     mean_mse=-score, mse_by_lead=mse))
    io.atomic_json(manifest, dict(config=config, best_trial=best["best_trial"], best_params=params,
                                  selection_sha256=selection, study_manifest_sha256=io.file_hash(study / "run_config.json"),
                                  prediction_sha256=io.file_hash(prediction),
                                  weights_sha256=io.file_hash(weights)))


def main():
    deadline = time.monotonic() + cfg.SEARCH_SECONDS_PER_ALLOCATION
    suite = cfg.TASK_SUITE
    slot = io.task_index(LOCAL_SLOT, len(cfg.task_slots(suite)))
    config = cfg.task_config(suite, slot)
    directory = cfg.results_directory(suite)
    study = cfg.study_directory(directory, config)
    cfg.registry.resolve_device("cuda")
    paths = cfg.registry.resolve_data_paths(config["experiment"], config["data_mode"])
    if config["data_mode"] == "full_detrending" and paths["obs_sst"] != cfg.prepared_sst(config["observation"]):
        raise FileNotFoundError(cfg.prepared_sst(config["observation"]))
    with io.file_lock(study.with_suffix(".lock")):
        manifest = io.runtime_manifest(config, paths)
        manifest["source_sha256"]["run_jasmin_task.py"] = io.file_hash(__file__)
        manifest["source_sha256"]["experiment_config.py"] = io.file_hash(cfg.__file__)
        manifest["source_sha256"]["shared_core/experiment_registry.py"] = io.file_hash(cfg.registry.__file__)
        datasets = training.prepare_data(config, paths)

        def within_allocation(study, sampled_params):
            # Once a trial is suggested, finish it before yielding the allocation.
            return sampled_params is not None or time.monotonic() < deadline

        best = search.run_search(config, paths, study, datasets=datasets, manifest=manifest,
                                 should_continue=within_allocation)
        if best["completed_trials"] < config["target_complete_trials"] or time.monotonic() >= deadline:
            return 75
        refit(config, best, datasets, directory, study)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

