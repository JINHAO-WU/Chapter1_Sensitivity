# Sensitivity CNN Scripts

Direct entry point for running HamCNN training and evaluation locally (e.g., VS Code / PowerShell) or on an HPC GPU node. All model, training, and dataset builders are imported from [`shared_core/`](../shared_core/) and [`shared_core/experiment_registry.py`](../shared_core/experiment_registry.py) (using the canonical CMIP6 member lists in [`shared_core/Readme_CMIP6.txt`](../shared_core/Readme_CMIP6.txt)).

## Quick Start

1. Activate the project PyTorch environment.
2. Edit the top-level `USER CONFIGURATION` block in [`A_Parameter_set.py`](A_Parameter_set.py):
   - `SELECTED_EXPERIMENTS`: one or more experiment names (e.g., `("NOAA",)`, `("NOAA", "HadISST")`, or `"ALL"`).
   - `DATA_MODE`:
     - `"target_detrending"` (default manuscript workflow using `Data/Detrended/`);
     - `"original"` (non-detrended labels under `Data/Obs/ENSO/` and `Data/CMIP6/ENSO/`);
     - `"full_detrending"` (full-detrended SST inputs + detrended targets).
   - `TEST_START_YEARS`: 30-year evaluation window start years, e.g., `(1996,)`, the five selected windows `(1876, 1906, 1935, 1966, 1996)`, or all 126 sliding windows `tuple(range(1871, 1997))`.
   - `INPUT_LENGTH`: input window length in months (`6` → 336 samples, `12` → 330 samples, or `3`).
   - `PARAMETER_SOURCE`:
     - `"auto"`: loads `best_params.json` from `OPTUNA_SOURCE` (defaults to archived `Five_Window_Nino34_Target_Detrending/Optuna/`, or `"local_optuna"` for `Parameter_Research_Optuna/Optuna/`);
     - `"manual"`: uses `MANUAL_PARAMETERS` directly.
   - `DEVICE`: `"auto"` (CUDA if available, otherwise CPU), `"cuda"`, or `"cpu"`.
3. Run directly:

```bash
python Sensitivity_CNN_scripts/A_Main_Run.py
```

## Outputs

Results are written to `Sensitivity_CNN_scripts/Results/<RUN_VERSION>/<DATA_MODE>/<EXPERIMENT>/` (excluded from Git via `.gitignore`):

- `<start>_<end>_input<L>_lead<H>_seed<S>.pickle`: `predict_value`, `real_value`, `test_time_index`, `Pearson`, `mean_mse`, `mse_by_lead`, `config`, and `best_params`.
- `<start>_<end>_input<L>_lead<H>_seed<S>_weights.pt`: model weights (when `SAVE_MODEL_WEIGHTS = True`).
- `<start>_<end>_input<L>_lead<H>_seed<S>_run_config.json`: configuration, input checksums, and metrics manifest.
- `<start>_<end>_input<L>_lead<H>_seed<S>_skill.png`: lead 1–18 correlation and RMSE diagnostic plot (when `SAVE_DIAGNOSTIC_PLOT = True`).
