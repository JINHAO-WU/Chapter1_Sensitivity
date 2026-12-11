# Parameter Research Optuna

Direct entry point for running resumable Optuna TPE hyperparameter searches locally (e.g., VS Code / PowerShell) or on an HPC GPU node. All search, training, and dataset logic is imported from [`shared_core/optuna_tpe_search.py`](../shared_core/optuna_tpe_search.py) and [`shared_core/experiment_registry.py`](../shared_core/experiment_registry.py) (using the canonical CMIP6 member lists in [`shared_core/Readme_CMIP6.txt`](../shared_core/Readme_CMIP6.txt)).

## Quick Start

1. Activate the project PyTorch environment.
2. Edit the top-level `USER CONFIGURATION` block in [`optuna_tpe_search.py`](optuna_tpe_search.py):
   - `SELECTED_EXPERIMENTS`: one or more of the 10 standard experiment names (e.g., `("NOAA",)`, `("HadISST",)`, `("NOAA_OHC",)`, `("NOAA_10CMIP6_TL",)`).
   - `DATA_MODE`: `"target_detrending"` (default), `"original"`, or `"full_detrending"`.
   - `VALIDATION_START_YEARS`: 30-year window start years, e.g., `(1996,)` or `(1876, 1906, 1935, 1966, 1996)`.
   - `SEARCH_VERSION`: version label for the study directory (increment when changing the search space or protocol).
   - `N_TRIALS` / `STARTUP_TRIALS`: `1000 / 100` for formal runs (reduce for quick local smoke tests).
   - `DEVICE`: `"auto"` (CUDA if available, otherwise CPU), `"cuda"`, or `"cpu"`.
3. Run directly:

```bash
python Parameter_Research_Optuna/optuna_tpe_search.py
```

## Checkpointing and Outputs

Studies are saved to `Parameter_Research_Optuna/Optuna/<SEARCH_VERSION>/<EXPERIMENT>/<start>_<end>_seed<SEED>/` (excluded from Git via `**/Optuna/`):

- `optuna_study.db`: SQLite trial database.
- `sampler_state.pkl`: persisted `TPESampler` RNG state for deterministic resumption after interruption or Slurm requeue.
- `best_params.json`: winning trial index, score, and hyperparameters.
- `trial_summary.csv`: per-trial hyperparameters, MSE, and lead-by-lead correlations.
- `run_config.json`: configuration, input-data checksums, and source-code SHA-256 manifest.

## Hand-off to Model Training

After a search completes, set the following in [`Sensitivity_CNN_scripts/A_Parameter_set.py`](../Sensitivity_CNN_scripts/A_Parameter_set.py) and run `python Sensitivity_CNN_scripts/A_Main_Run.py`:

```python
PARAMETER_SOURCE = "auto"
OPTUNA_SOURCE = "local_optuna"
SEARCH_VERSION = "local_tpe"  # match SEARCH_VERSION used above
```
