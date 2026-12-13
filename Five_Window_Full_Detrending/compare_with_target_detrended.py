"""Compare full-detrending and target-detrended forecasts on identical Niño 3.4 labels."""

import os
import pickle

import numpy as np
import pandas as pd

import experiment_config as cfg
from shared_core.pipeline_utils import file_hash, read_json, replace_output


def read_prediction(path):
    with path.open("rb") as stream:
        prediction = pickle.load(stream)
    dates = pd.DatetimeIndex(prediction["test_time_index"]).to_period("M")
    months_in_window = (cfg.WINDOW[1] - cfg.WINDOW[0] + 1) * 12
    sample_count = months_in_window - cfg.INPUT_MONTHS - cfg.LEADS
    first_target = pd.Period(f"{cfg.WINDOW[0]}-01", freq="M") + cfg.INPUT_MONTHS
    expected = pd.period_range(first_target, periods=sample_count, freq="M")
    if not dates.equals(expected):
        raise ValueError(f"Unexpected first-lead target dates in {path}")
    for key in ("real_value", "predict_value"):
        values = np.asarray(prediction[key])
        if values.shape != (sample_count, cfg.LEADS) or not np.isfinite(values).all():
            raise ValueError(f"Unexpected {key} shape or values in {path}")
    return prediction


def read_full_detrending_run(product, prediction_dir=None):
    prediction, weights, configuration = cfg.prediction_paths(product, prediction_dir)
    manifest = read_json(configuration)
    baseline_hash = file_hash(cfg.target_detrended_paths(product)["prediction"])
    if (
        manifest["experiment"] != cfg.EXPERIMENT
        or manifest["product"] != product
        or manifest["window"] != list(cfg.WINDOW)
        or manifest["seed"] != cfg.SEED
        or manifest["inputs"]["target_detrended_prediction"] != baseline_hash
        or manifest["prediction_sha256"] != file_hash(prediction)
        or manifest["weights_sha256"] != file_hash(weights)
    ):
        raise ValueError(f"Full-detrending run does not match its manifest: {configuration}")
    return manifest, read_prediction(prediction)


def lead_metrics(observed, predicted):
    return {
        "pearson_r": float(np.corrcoef(observed, predicted)[0, 1])
        if np.ptp(predicted) > 0 and np.ptp(observed) > 0 else np.nan,
        "rmse_C": float(np.sqrt(np.mean((predicted - observed)**2))),
        "prediction_sd_C": float(np.std(predicted, ddof=1)),
    }


def compare_product(product, prediction_dir=None):
    old = read_prediction(cfg.target_detrended_paths(product)["prediction"])
    _, new = read_full_detrending_run(product, prediction_dir)
    np.testing.assert_array_equal(new["real_value"], old["real_value"])
    rows = []
    first_lead_dates = pd.DatetimeIndex(old["test_time_index"]).to_period("M")
    for index in range(cfg.LEADS):
        target_months = first_lead_dates + index
        target = np.asarray(old["real_value"][:, index], dtype=np.float64)
        old_metrics = lead_metrics(target, np.asarray(old["predict_value"][:, index], dtype=np.float64))
        new_metrics = lead_metrics(target, np.asarray(new["predict_value"][:, index], dtype=np.float64))
        row = {
            "product": product,
            "window": cfg.WINDOW_NAME,
            "lead": index + 1,
            "target_month_start": str(target_months[0]),
            "target_month_end": str(target_months[-1]),
            "samples": len(target),
        }
        for metric, old_value in old_metrics.items():
            row[f"target_detrended_{metric}"] = old_value
            row[f"full_detrended_{metric}"] = new_metrics[metric]
            row[f"delta_{metric}"] = new_metrics[metric] - old_value
        rows.append(row)
    return rows


def compare(prediction_dir=None, comparison_dir=None):
    rows = []
    for product in cfg.PRODUCTS:
        rows.extend(compare_product(product, prediction_dir))
    table = pd.DataFrame(rows)
    directory = cfg.COMPARISON_DIR if comparison_dir is None else comparison_dir
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"Full_Detrending_vs_Target_Detrended_{cfg.WINDOW_NAME}_lead_metrics.csv"
    temporary = destination.with_suffix(f".{os.getpid()}.tmp")
    try:
        table.to_csv(temporary, index=False)
        replace_output(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(table[table["lead"].isin([6, 12])].to_string(index=False))
    return destination


if __name__ == "__main__":
    compare()
