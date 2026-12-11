# Five-Window Full Detrending (Input + Target Detrending)

This directory holds the follow-up preprocessing and CUDA/JASMIN Optuna sensitivity workflow that removes both the seasonal cycle and full-record linear trend from gridded SST predictors before calendar-month standardisation, paired with the detrended Niño 3.4 target index.

> **Current status (next-stage milestone)**:
> - All six scripts below are wired directly to [`shared_core/`](../shared_core/) and root `Data/Detrended/` for the `1996–2025` NOAA and HadISST SST-only pilot protocol.
> - Expanding to the full 58-case multi-window JASMIN suite (adding OHC300, CMIP6 ensembles, transfer learning, and all five 30-year windows) is planned as the next stage: first validating one full case end-to-end (preprocessing → resumable Optuna search → refit → evaluation → plotting) before submitting the full Slurm array. Once completed, set `ACTIVE_EXPERIMENT = "full_detrending"` in `Five_Window_Specific_Tuning_Plot_Scripts/A_basic_sources.py` to regenerate all manuscript figures.

## Scripts

| Script | Role |
| --- | --- |
| `experiment_config.py` | Central paths and settings for raw SST, `Data/Obs/SST`, `Data/Detrended/Obs`, window, and experiment tag |
| `prepare_sst.py` | Bilinearly regrids raw SST with CDO, preserves the valid ocean mask, removes calendar-month climatology and OLS linear trend, and applies monthly z-score standardisation (`ddof=0`) |
| `train_sst_only.py` | Fixed-hyperparameter CUDA refit entry point saving predictions, weights, and SHA-256 run manifest |
| `run_tuned_experiment.py` | Resumable CUDA/JASMIN Optuna TPE search (1,000 trials, 100 startup) followed by winning-model refit |
| `compare_with_dt01.py` | Lead-by-lead comparison against target-detrended (`DT01`) forecasts on identical target labels |
| `plot_i2_dt02_vs_dt01.py` | Time-series, correlation, and spread comparison figure against target-detrended forecasts |

## Usage (PyTorch + CUDA Environment)

```bash
python Five_Window_Full_Detrending/prepare_sst.py
python Five_Window_Full_Detrending/run_tuned_experiment.py
python Five_Window_Full_Detrending/compare_with_dt01.py
python Five_Window_Full_Detrending/plot_i2_dt02_vs_dt01.py
```
