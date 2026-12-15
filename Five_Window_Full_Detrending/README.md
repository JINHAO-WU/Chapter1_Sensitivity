# Five-window full detrending

## Prepare the predictors

Run from the project root in the research Python environment with NumPy, pandas, netCDF4, xarray, PyTorch, skorch and Optuna. CDO must be on the Linux PATH (under WSL on Windows). Set RAW_ROOT in experiment_config.py if the sibling Raw_dataset directory is elsewhere.

```bash
python -B Five_Window_Full_Detrending/verify_workflow.py
python -B Five_Window_Full_Detrending/prepare_predictors.py
```

The first command checks source calendars, raw-to-reference mapping, suite membership and a synthetic detrending example. The second writes Data/Prepared inside this experiment. Use prepare_sst.py alone for the two observational SST products. Every product records raw and reference hashes and numerical checks. Restart preparation to reuse completed files with matching provenance. After preparation, set CHECK_PREPARED = True in verify_workflow.py and rerun it to compare every saved mask with its source.

NOAA and HadISST provide 1,860 selected months from January 1871 to December 2025. The 38 CMIP6 historical members each provide 1,980 months from January 1850 to December 2014. GFDL-CM4 spans nine chronological files. CDO bilinearly remaps SST to r144x73. The model uses latitudes from 60 degrees south to 60 degrees north on 49 by 144 grid cells. All SST outputs use the archived valid mask on this domain.

For OHC300, use the two physical heat-content products under Raw_dataset/Obs/OHC. The SODA file contains 1,044 months (1871-1957) of integrated 0-300 m heat content derived from temperature and salinity, and ORAS5 contains 816 months (1958-2025) of sohtc300 already remapped and renamed ohc300 on the same r144x73 grid. Because SODA and ORAS5 do not overlap and differ in mean and variance (Fig. S1, Table S1), each reanalysis is detrended and standardized separately by calendar month over its own record before concatenation at January 1958. This removes the 1958 baseline and spread discontinuity while retaining each product's physical mask (leaving the 94 coastal cells missing from ORAS5 throughout 1958-2025—76,704 cell-months—as NaN and recording the legacy archive discrepancy in the checks attribute).

For every predictor grid cell and calendar month (Jan-Dec) independently, OLS linear regression with an intercept removes both the calendar-month climatology and the full-record linear trend using valid years, and the detrended residuals are divided by their calendar-month population SD (ddof=0). This ensures zero mean, zero linear trend, and unit variance in every individual calendar month as well as in the combined dimensionless time series, even along sea-ice margins with strongly seasonal warming. A constant cell-month retains zero at valid dates. Training reads the prepared fields with the shared missing-value convention and pairs them with the existing root Data/Detrended target labels.

## Run on JASMIN

Use `worker.sbatch` and `run_jasmin_task.py` for all five-window studies. Run commands from the project root. Preserve the relative layout when transferring the following files. Git ignores the NetCDF trees and local untracked code needs to be included explicitly.

- Include `shared_core/` and the scripts and worker under `Five_Window_Full_Detrending/`.
- Include the 41 predictors in `Five_Window_Full_Detrending/Data/Prepared/{Obs,CMIP6}/` and all 40 labels in `Data/Detrended/`.
- For the five matched target-only reruns, also include the archived NOAA SST from `Data/Obs/SST/` and the ten CMIP6 SST files from `Data/CMIP6/SST/` listed in `CMIP6_10_MEMBERS` in `shared_core/experiment_registry.py`.

The worker defaults to the orchid account, partition and QoS. Set `ENSO_PYTORCH_ENV` before submission to override the virtual environment at `$HOME/nb_envs/pytorch`. The verification commands use the same environment. CDO and raw data are only needed to regenerate the predictors. The source and mask checks in verify_workflow.py require the raw and reference trees.

```bash
sbatch --export=ALL,TASK_SUITE=full_detrending_pilot --array=0 Five_Window_Full_Detrending/worker.sbatch
```

The isolated Pilot directory holds the NOAA 1996-2025 smoke study. Its default budget is two complete trials. After the pilot finishes, verify the search database, sampler state, best parameters, refit hashes, 336 lead-one dates, all 336 by 18 observed targets and the saved metrics.

```bash
source "${ENSO_PYTORCH_ENV:-$HOME/nb_envs/pytorch}/bin/activate"
TASK_SUITE=full_detrending_pilot python -B Five_Window_Full_Detrending/verify_results.py
```

Then submit the formal suites independently.

```bash
sbatch --export=ALL,TASK_SUITE=full_detrending_58 --array=0-57 Five_Window_Full_Detrending/worker.sbatch
sbatch --export=ALL,TASK_SUITE=dt01_noaa_tl_5 --array=0-4 Five_Window_Full_Detrending/worker.sbatch
```

Alternatively use full_detrending_50 with indices 0-49 and full_detrending_hadisst_8 with indices 0-7. These share the same studies as the combined array. Select one submission scheme. All transfer tasks apply the single sampled epoch count to each training stage and reset the optimizer and history at fine-tuning. Each array element owns one SQLite study and sampler_state.pkl. At the 22-hour boundary it yields between trials and the worker requeues that element. Preserve the whole study directory across allocations. The formal refit uses seed zero after 1,000 complete trials.

Run the checks after the jobs finish. A missing study, incomplete search or inconsistent result gives a nonzero exit status. The verifier only reads the study and refit files. Use the environment that produced them.

```bash
TASK_SUITE=full_detrending_58 python -B Five_Window_Full_Detrending/verify_results.py
TASK_SUITE=dt01_noaa_tl_5 python -B Five_Window_Full_Detrending/verify_results.py
```

## Interpretation

Each observational product and each CMIP6 member has its own monthly statistics and grid-cell trends. Fit these once over the complete record before splitting windows. For the target, use the archived Niño 3.4 series in degrees Celsius. Each series has a single linear slope estimated jointly with twelve month intercepts. After removing that slope, the 1981-2010 mean is zero for each calendar month. Missing predictors are set to zero at loading. Each continuous training period contributes its own sliding windows. With six input months and eighteen leads the project uses 360 - 6 - 18 = 336 samples per validation window.

For a matched transfer comparison, pair the NOAA transfer studies in Tuned and DT01_TL_Rerun by window (the DT01_TL_Rerun studies also replaced the active NOAA_10CMIP6_TL archive in Five_Window_Nino34_Target_Detrending on 2026-12-15; the retired pre-2026-12-15 DT01 archive used ten fixed pretraining epochs). The archived input fields were already detrended after standardization. The new pipeline removes the physical-unit trend before monthly standardization. The OHC comparison also involves a change in coastal coverage. Full-record preprocessing and reuse of the tuning window for evaluation limit conclusions to retrospective sensitivity.

## Outputs and plotting

Formal full-detrending studies and predictions are under Tuned/Optuna and Tuned/Predictions. Each prediction directory contains the window pickle, weights and refit manifest. Set ACTIVE_EXPERIMENT to "full_detrending" in Five_Window_Specific_Tuning_Plot_Scripts/A_basic_sources.py for the ten standard sources. The I_1 comparison reads the eight supplemental HadISST variants for the 1996-2025 window. The five target-only reruns are isolated under DT01_TL_Rerun. The validation period is used for retrospective hyperparameter tuning and refit evaluation.

The earlier fixed-parameter SST comparison uses train_sst_only.py and compare_with_target_detrended.py. The separate two-product search in run_tuned_experiment.py and its plot_i2_full_vs_target_detrended.py use SST_Only/Tuned. Their study configuration and refit manifest differ from those of the five-window arrays.
