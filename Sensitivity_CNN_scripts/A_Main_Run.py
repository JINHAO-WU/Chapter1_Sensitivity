"""Run local/VS Code HamCNN training and evaluation using shared_core.

Configure experiments, windows, data mode, and hyperparameters in
``A_Parameter_set.py``, then run:

    python Sensitivity_CNN_scripts/A_Main_Run.py
"""

from pathlib import Path
import os
import platform
import sys
import time

import numpy as np
import torch
from skorch.helper import SliceDataset


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for _path in (PROJECT_ROOT, SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import A_Parameter_set as par  # noqa: E402
from shared_core import (  # noqa: E402
    data_utils,
    experiment_registry as reg,
    optuna_tpe_search as search,
    pipeline_utils as io_utils,
    training,
)


def save_diagnostic_figure(plot_path, experiment, window_tag, correlations, mse_by_lead, dpi):
    """Save a quick two-panel lead-by-lead correlation and RMSE figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    leads = np.arange(1, len(correlations) + 1)
    rmse_by_lead = np.sqrt(np.asarray(mse_by_lead, dtype=np.float64))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    axes[0].plot(leads, correlations, marker="o", linewidth=1.8)
    axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=1.0)
    axes[0].set_title(f"{experiment} ({window_tag}) — Lead Correlation")
    axes[0].set_xlabel("Forecast Lead (months)")
    axes[0].set_ylabel("Pearson r")
    axes[0].set_xticks(leads)
    axes[0].set_ylim(-0.1, 1.05)
    axes[0].grid(alpha=0.3)

    axes[1].plot(leads, rmse_by_lead, marker="s", color="tab:orange", linewidth=1.8)
    axes[1].set_title(f"{experiment} ({window_tag}) — Lead RMSE")
    axes[1].set_xlabel("Forecast Lead (months)")
    axes[1].set_ylabel("RMSE (°C)")
    axes[1].set_xticks(leads)
    axes[1].grid(alpha=0.3)

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=dpi)
    plt.close(fig)


def format_lead_summary(correlations):
    """Format key lead correlations for concise console output."""
    highlights = [lead for lead in (1, 3, 6, 12, 18) if lead <= len(correlations)]
    parts = []
    for lead in highlights:
        value = correlations[lead - 1]
        parts.append(f"L{lead}={value:.4f}" if value is not None else f"L{lead}=None")
    return ", ".join(parts)


def run_single_window(experiment_name, test_start_year, device):
    """Train and evaluate one experiment on one 30-year test window."""
    spec = par.build_run_spec(experiment_name, test_start_year)
    config = spec["config"]
    params = spec["params"]
    prediction_path = spec["prediction_path"]
    weight_path = spec["weight_path"]
    config_path = spec["config_path"]

    if (
        par.SKIP_COMPLETED
        and prediction_path.is_file()
        and config_path.is_file()
        and (not par.SAVE_MODEL_WEIGHTS or weight_path.is_file())
    ):
        existing_meta = io_utils.read_json(config_path)
        if (
            existing_meta.get("config") == config
            and existing_meta.get("best_params") == params
        ):
            print(f"[SKIP] Reusing completed run: {prediction_path}")
            return prediction_path
        raise ValueError(
            f"Existing output has different config/params: {config_path}. "
            "Change RUN_VERSION or set SKIP_COMPLETED = False in A_Parameter_set.py."
        )

    print(
        f"\n=== Training {spec['experiment']} | window={spec['window_tag']} "
        f"| mode={config['data_mode']} | device={device} ===",
        flush=True,
    )
    print(f"Parameters ({spec['param_meta']['parameter_source']}): {params}", flush=True)

    started = time.monotonic()
    train_ds, pretrain_ds, valid_ds = training.prepare_data(config, spec["paths"])
    print(
        f"Samples -> train: {len(train_ds)}, "
        f"pretrain: {len(pretrain_ds) if pretrain_ds is not None else 0}, "
        f"test: {len(valid_ds)}",
        flush=True,
    )

    training.configure_torch(config)
    data_utils.set_random_seed(config["seed"])
    net = training.make_net(params, config, device)
    try:
        training.fit_trial(net, train_ds, pretrain_ds, config, params)
        predictions = np.asarray(net.predict(SliceDataset(valid_ds, idx=0)))
        targets = np.stack([valid_ds[i][1].numpy() for i in range(len(valid_ds))])
        score, mse_by_lead, correlations = search.calculate_metrics(targets, predictions)

        weight_sha256 = None
        if par.SAVE_MODEL_WEIGHTS:
            weight_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = weight_path.with_suffix(f".{os.getpid()}.tmp")
            try:
                state_dict = {
                    k: v.detach().cpu() for k, v in net.module_.state_dict().items()
                }
                torch.save(state_dict, temporary)
                io_utils.replace_output(temporary, weight_path)
            finally:
                temporary.unlink(missing_ok=True)
            weight_sha256 = io_utils.file_hash(weight_path)
    finally:
        del net
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    elapsed = time.monotonic() - started
    payload = {
        "config": config,
        "best_params": params,
        "parameter_meta": spec["param_meta"],
        "test_time_index": spec["test_time_index"],
        "predict_value": predictions,
        "real_value": targets,
        "Pearson": correlations,
        "mean_mse": -score,
        "mse_by_lead": mse_by_lead,
        "weights_sha256": weight_sha256,
    }
    io_utils.atomic_pickle(prediction_path, payload)

    run_metadata = {
        "experiment": spec["experiment"],
        "window": config["validation_period"],
        "data_mode": config["data_mode"],
        "config": config,
        "best_params": params,
        "parameter_meta": spec["param_meta"],
        "data_files": io_utils.data_fingerprints(spec["paths"]),
        "source_sha256": io_utils.source_hashes(
            extra_files=[
                ("shared_core/experiment_registry.py", PROJECT_ROOT / "shared_core" / "experiment_registry.py"),
                ("A_Parameter_set.py", SCRIPT_DIR / "A_Parameter_set.py"),
                ("A_Main_Run.py", Path(__file__)),
            ]
        ),
        "metrics": {
            "mean_mse": -score,
            "pearson_by_lead": correlations,
            "mse_by_lead": [float(v) for v in mse_by_lead],
        },
        "runtime": {
            "elapsed_seconds": round(elapsed, 2),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "device": device,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        },
        "prediction_sha256": io_utils.file_hash(prediction_path),
        "weights_sha256": weight_sha256,
    }
    io_utils.atomic_json(config_path, run_metadata)

    if par.SAVE_DIAGNOSTIC_PLOT:
        save_diagnostic_figure(
            spec["plot_path"],
            spec["experiment"],
            spec["window_tag"],
            correlations,
            mse_by_lead,
            par.FIGURE_DPI,
        )

    print(
        f"[DONE] {spec['experiment']} ({spec['window_tag']}) in {elapsed:.1f}s | "
        f"Mean MSE={-score:.5f} | {format_lead_summary(correlations)}",
        flush=True,
    )
    print(f"Saved pickle: {prediction_path}", flush=True)
    return prediction_path


def run_all():
    """Run all selected experiments and test-start years from A_Parameter_set.py."""
    device = reg.resolve_device(par.DEVICE)
    experiments = par.selected_experiments()
    years = tuple(par.TEST_START_YEARS)
    if not years:
        raise ValueError("TEST_START_YEARS in A_Parameter_set.py cannot be empty.")

    print(
        f"Device: {device}"
        + (f" ({torch.cuda.get_device_name()})" if device == "cuda" else "")
    )
    print(f"Data mode: {par.DATA_MODE} | Experiments: {experiments} | Years: {years}")

    saved = []
    for experiment_name in experiments:
        for start_year in years:
            saved.append(run_single_window(experiment_name, start_year, device))
    print(f"\nFinished {len(saved)} run(s).")
    return saved


if __name__ == "__main__":
    run_all()
