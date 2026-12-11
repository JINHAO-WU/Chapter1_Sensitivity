"""Refit NOAA-only and HadISST-only HamCNN with full-detrended SST inputs."""

from importlib.metadata import version
import json
import os
import platform

import numpy as np
import pandas as pd
import torch
import xarray as xr
from skorch.helper import SliceDataset

import experiment_config as cfg
from compare_with_dt01 import read_dt02_run, read_prediction
from shared_core import data_utils, training
from shared_core.pipeline_utils import atomic_json, atomic_pickle, file_hash, file_lock, read_json, replace_output


def load_dt01_configuration(product, paths):
    archived = read_json(paths["config"])
    config = archived["config"]
    best = read_json(paths["params"])
    if (
        config["experiment"] != "DT01"
        or config["observation"] != product
        or config["mode"] != "obs_only"
        or config["variables"] != ["sst"]
        or tuple(config["validation_period"]) != cfg.WINDOW
        or config["input_length"] != cfg.INPUT_MONTHS
        or config["leading_time"] != cfg.LEADS
        or config["seed"] != cfg.SEED
        or best["config"] != config
        or file_hash(paths["label"]) != archived["data_files"]["labels"]["sha256"]
    ):
        raise ValueError(f"DT01 archive does not match the selected {product} protocol")

    # The archived reader's DT01 branch aligns SST and labels by calendar month.
    fit_config = {
        **config,
        "lat_range": config["region"]["latitude"],
        "lon_range": config["region"]["longitude"],
        "time_range": list(map(str, cfg.RECORD)),
        "train_periods": [list(map(str, period)) for period in config["train_periods"]],
        "validation_period": list(map(str, cfg.WINDOW)),
        "members": [],
    }
    return fit_config, best


def prepare_training(product):
    paths = cfg.dt01_paths(product)
    fit_config, best = load_dt01_configuration(product, paths)
    prepared = cfg.prepared_sst(product)
    with xr.open_dataset(prepared) as dataset:
        provenance = json.loads(dataset.attrs["provenance"])
        checks = json.loads(dataset.attrs["checks"])
    if provenance["experiment"] != cfg.EXPERIMENT or provenance["product"] != product:
        raise ValueError(f"Wrong prepared SST identity: {prepared}")
    if checks["valid_mask_disagreements"] or not checks["valid_sst_values"]:
        raise ValueError(f"Prepared SST mask has not been validated: {prepared}")

    train, pretrain, validation = training.prepare_data(
        fit_config, {"obs_sst": prepared, "obs_enso": paths["label"]}
    )
    if len(train) != fit_config["observation_train_samples"] or pretrain is not None:
        raise ValueError(f"{product}: unexpected SST-only training split")
    archived_prediction = read_prediction(paths["prediction"])
    target = np.stack([validation[index][1].numpy() for index in range(len(validation))])
    np.testing.assert_array_equal(target, archived_prediction["real_value"])
    return fit_config, best, train, validation, archived_prediction, target, provenance


def train_product(product, *, selection=None, study_dir=None, prediction_dir=None, prepared=None):
    prediction_path, weight_path, config_path = cfg.prediction_paths(product, prediction_dir)
    paths = cfg.dt01_paths(product)
    inputs = {
        "sst": file_hash(cfg.prepared_sst(product)),
        "dt01_label": file_hash(paths["label"]),
        "dt01_config": file_hash(paths["config"]),
        "dt01_prediction": file_hash(paths["prediction"]),
    }
    if selection is None:
        inputs["dt01_best_params"] = file_hash(paths["params"])
    else:
        inputs["dt02_best_params"] = file_hash(study_dir / "best_params.json")
        inputs["dt02_optuna_db"] = file_hash(study_dir / "optuna_study.db")
        if selection != read_json(study_dir / "best_params.json"):
            raise ValueError(f"{product}: parameters differ from the completed study export")
    with file_lock(config_path.with_suffix(".lock")):
        if config_path.exists():
            existing, _ = read_dt02_run(product, prediction_dir)
            if existing["inputs"] != inputs:
                raise ValueError(f"{product}: saved run has different inputs")
            print(f"{product}: using completed DT02 run")
            return prediction_path

        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required to fit this model.")
        if prepared is None:
            prepared = prepare_training(product)
        config, best, train, validation, old, target, preprocessing = prepared
        selection_details = {"dt01_best_trial": best["best_trial"]}
        if selection is not None:
            config = selection["config"]
            best = selection
            selection_details = {
                "selection_method": f"{cfg.EXPERIMENT} Optuna TPE",
                "dt02_best_trial": best["best_trial"],
                "dt02_completed_trials": best["completed_trials"],
                "dt02_best_mean_mse_C2": -best["best_score"],
            }
        device = "cuda"
        training.configure_torch(config)
        data_utils.set_random_seed(cfg.SEED)
        params = training.resolve_params(best["best_params"], config)
        net = training.make_net(params, config, device)
        print(f"{product}: fitting on {torch.cuda.get_device_name()} with {params}", flush=True)
        try:
            training.fit_trial(net, train, None, config, params)
            predicted = np.asarray(net.predict(SliceDataset(validation, idx=0)))
            if predicted.shape != target.shape or not np.isfinite(predicted).all():
                raise ValueError(f"{product}: unexpected prediction shape or nonfinite output")

            temporary = weight_path.with_suffix(f".{os.getpid()}.tmp")
            try:
                torch.save({key: value.detach().cpu() for key, value in net.module_.state_dict().items()}, temporary)
                replace_output(temporary, weight_path)
            finally:
                temporary.unlink(missing_ok=True)
        finally:
            del net
            torch.cuda.empty_cache()

        atomic_pickle(prediction_path, {
            "config": {
                "experiment": cfg.EXPERIMENT,
                "observation": product,
                "mode": "obs_only",
                "variables": ["sst"],
                "input_length": cfg.INPUT_MONTHS,
                "leading_time": cfg.LEADS,
                "seed": cfg.SEED,
                "train_periods": config["train_periods"],
                "validation_period": list(cfg.WINDOW),
            },
            "best_params": params,
            "test_time_index": pd.DatetimeIndex(old["test_time_index"]),
            "predict_value": predicted,
            "real_value": target,
        })
        atomic_json(config_path, {
            "experiment": cfg.EXPERIMENT,
            "product": product,
            "window": list(cfg.WINDOW),
            "seed": cfg.SEED,
            "inputs": inputs,
            "preprocessing": preprocessing,
            **selection_details,
            "training_config": config,
            "best_params": params,
            "runtime": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "gpu": torch.cuda.get_device_name(),
                "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
                **{name: version(name) for name in ("torch", "skorch", "numpy", "pandas", "xarray", "netCDF4")},
            },
            "prediction_sha256": file_hash(prediction_path),
            "weights_sha256": file_hash(weight_path),
        })
        read_dt02_run(product, prediction_dir)
    print(f"{product}: saved {prediction_path}")
    return prediction_path


if __name__ == "__main__":
    for selected_product in cfg.PRODUCTS:
        train_product(selected_product)
