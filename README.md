# Temporal and Training Sensitivities in Deep-Learning ENSO Forecasts (Chapter 1)

Code and reproducible summary tables for evaluating how historical evaluation windows and training-data choices affect convolutional neural network (HamCNN) Niño 3.4 forecasts across leads 1–18 months.

The active manuscript workflow evaluates **detrended Niño 3.4 targets** (`Five_Window_Nino34_Target_Detrending`) across five 30-year windows (`1876–1905`, `1906–1935`, `1935–1964`, `1966–1995`, `1996–2025`) and ten training configurations (50 window-specific Optuna TPE studies and seed-0 refits).

---

## Repository Structure

```text
Chapter1_Sensitivity/
├─ shared_core/                              Shared CNN model, data loaders, Optuna TPE search & provenance utils
│  ├─ models.py                              HamCNN architecture (3 Conv+Tanh blocks, 2 MaxPool, 2 Linear layers)
│  ├─ data_utils.py                          Sliding-window PyTorch Dataset and seeding utilities
│  ├─ read_data.py                           NetCDF SST/OHC/Niño 3.4 reader
│  ├─ training.py                            FP32 training/refit & transfer-learning (`same_as_finetuning`) helpers
│  ├─ optuna_tpe_search.py                   Resumable Optuna TPE search with persisted sampler checkpoints
│  └─ pipeline_utils.py                      Atomic JSON/pickle I/O, OS locks, and SHA-256 provenance helpers
├─ Five_Window_Nino34_Target_Detrending/     Active detrended-target experiment (verification, tables & JASMIN sync)
│  ├─ combined_config.py                     Paths, window definitions & archived provenance path resolver
│  ├─ verify_batch.py                        Standalone 50/50 Optuna & seed-0 refit integrity verifier
│  ├─ compare_archive.py                     Metrics compiler & optional paired comparison vs. original-target archive
│  ├─ plot_paired_lines.py                   Paired detrended vs. original-target diagnostic curves
│  ├─ sync_jasmin.py                         JASMIN Slurm artifact archiver
│  └─ tables/                                Lightweight summary & paper supplementary CSVs
├─ Five_Window_Full_Detrending/              Follow-up JASMIN experiment (full input + target detrending; next stage)
│  ├─ experiment_config.py                   Paths and settings for full-detrended SST preprocessing & Optuna
│  ├─ prepare_sst.py                         Regrid, remove seasonal cycle & linear trend, then monthly z-score
│  ├─ train_sst_only.py                      Fixed-parameter CUDA refit entry point
│  ├─ run_tuned_experiment.py                CUDA/JASMIN Optuna TPE search + refit entry point
│  ├─ compare_with_dt01.py                   Lead-by-lead comparison against target-detrended forecasts
│  └─ plot_i2_dt02_vs_dt01.py                Time-series and lead-skill comparison figure script
├─ Five_Window_Specific_Tuning_Plot_Scripts/ Manuscript figure & supplementary table scripts
│  ├─ A_basic_sources.py                     Central top-level configuration (`ACTIVE_EXPERIMENT` switch)
│  ├─ A_plot_cnn_architecture.py             Fig. 1 CNN architecture diagram generator
│  ├─ plot_all.py                            Batch runner for all available manuscript figures
│  └─ export_paper_tables.py                 Exporter for Tables S2, S3, and S4
├─ Data/                                     (Local, gitignored) Obs/, CMIP6/, NMME/, and shared Detrended/ labels
├─ shared_assets/A_CNN_architecture/         (Local, gitignored) Editable Fig. 1 PPTX/PDF/PNG assets
├─ archive/                                  (Local, gitignored) Historical original-target & legacy shared-param runs
└─ requirements.txt                          Pinned Python package dependencies
```

---

## Environment Setup

Install dependencies in a PyTorch-enabled Python environment (Python 3.10+):

```bash
pip install -r requirements.txt
```

Scripts follow a flat research-script style: adjust parameters in the top-level configuration block of each script and run directly with `python <script>.py` (no CLI flags required).

---

## Reproduction Paths

1. **Plot manuscript figures and export supplementary tables (from archived predictions)**
   ```bash
   python Five_Window_Specific_Tuning_Plot_Scripts/plot_all.py
   python Five_Window_Specific_Tuning_Plot_Scripts/export_paper_tables.py
   python Five_Window_Specific_Tuning_Plot_Scripts/A_plot_cnn_architecture.py
   ```
2. **Verify archived Optuna studies and seed-0 refit predictions**
   ```bash
   python Five_Window_Nino34_Target_Detrending/verify_batch.py
   python Five_Window_Nino34_Target_Detrending/compare_archive.py
   ```
   `verify_batch.py` checks all 50 detrended-target studies and predictions standalone without requiring local `archive/` baselines; `compare_archive.py` automatically includes paired original-target comparison tables when `archive/original_targets_five_window/Results/Predictions` is present locally.
3. **Switch active experiment across all plotting scripts**
   Edit one line at the top of `Five_Window_Specific_Tuning_Plot_Scripts/A_basic_sources.py`:
   ```python
   ACTIVE_EXPERIMENT = "target_detrending"  # "target_detrending", "full_detrending", or "original"
   ```

---

## Manuscript Figure & Table Index

| Manuscript Item | Script (`Five_Window_Specific_Tuning_Plot_Scripts/` unless noted) | Description |
| --- | --- | --- |
| **Fig. 1** | `A_plot_cnn_architecture.py` | Illustrative HamCNN architecture (6-month input → 18-month lead output; outputs to `shared_assets/A_CNN_architecture/`) |
| **Fig. 2** | `B_plot_lead_correlation.py` | Lead 1–18 Pearson correlation for 10 training variants (`1996–2025`) |
| **Fig. 3** | `C_plot_month_lead_correlation.py` | First-forecast-month × lead correlation heatmap (`1996–2025`; NOAA baseline + differences) |
| **Fig. 4** | `D_plot_enso_phase_mean_bias.py` | Conditional warm/cold month mean bias across leads 1–18 (`1996–2025`) |
| **Fig. 5** | `I_2_plot_nino34_variant_time_series.py` | Fixed-lead (lead 6 & 12) Niño 3.4 hindcast time series (`1996–2025`) |
| **Fig. 6** | `I_3_plot_target_month_correlation_and_std.py` | Target-calendar-month Pearson correlation and forecast standard deviation (lead 12, `1996–2025`) |
| **Fig. 7** | `G_plot_annual_contribution_heatmap.py` | Five-window observed Niño 3.4 index & annual covariance contribution (lead 6) |
| **Fig. 8** | `H_plot_enso_classification_metrics.py` | Five-class monthly ENSO confusion matrices, precision/recall/F1 (lead 6) |
| **Fig. 9** | `F_plot_window_comparison.py` | Four-window (`1876–1995`) and five-window lead 1–18 correlation overview |
| **Fig. 10** | `E_plot_nino34_std_seasonality.py` | Seasonal forecast standard deviation across target months and leads (`1996–2025`) |
| **Fig. S1 / Table S1** | `J_plot_ohc_data_consistency.py` | SODA (1871–1957) & ORAS5 (1958–2025) OHC300 splice consistency (`ddof=0` descriptive statistics) |
| **Fig. S2** | `A_1_plot_nino34_window_selection.py` | 126 overlapping 30-year NOAA Niño 3.4 SDs and five selected windows |
| **Fig. S3** | `K_plot_enso_category_support.py` | Full-window (360-month) NOAA ENSO category month counts (`classify_nino` symmetric ±0.5 / ±1.5 °C) |
| **Fig. S4** | `A_2_plot_NOAA_HadISST_nino34.py` | NOAA ERSSTv5 vs. HadISST1.1 detrended Niño 3.4 across the five windows |
| **Fig. S5–S20** | `B`, `C`, `C_plot_three_month_target_season_correlation.py`, `D`, `E`, `G`, `H`, `I_2`, `I_3` | Multi-window (1876–1995), 3-month target season, and annual covariance-minus-variance diagnostics |
| **Fig. S21** | `I_1_plot_NOAA_HadISST_20CMIP6_skill_gain.py` | 9-variant NOAA vs. HadISST skill comparison (`1996–2025`; pending completion of 8 supplemental HadISST JASMIN runs) |
| **Tables S2–S4** | `export_paper_tables.py` | Selected hyperparameters (50 tasks), lead-6/12/18 correlations (full + 3dp), and lead-6 observed ENSO class counts |
| **Table S5** | `export_paper_tables.py` (pending 8 HadISST runs) | 9-variant NOAA vs. HadISST summary table (`1996–2025`) |

---

## Methodological Notes

- **Retrospective sensitivity framing**: Each 30-year window is excluded from observational CNN training, used for Optuna TPE hyperparameter selection (1,000 trials, 100 startup), and then evaluated via a seed-0 refit on the same window. Scores quantify selection-dependent retrospective sensitivity rather than independent operational skill.
- **Model architecture**: `shared_core/models.py` (`HamCNN`) applies `Conv2d → Tanh → MaxPool2d` twice, `Conv2d → Tanh`, `Flatten`, and two linear layers (`Linear(flat, N_Num) → Linear(N_Num, 18)`) with no activation between the two fully connected layers.
- **Transfer learning**: `shared_core/training.py` supports both `pretrain_epoch_rule="same_as_finetuning"` (matching pretraining epochs to sampled `max_epochs` with optimizer/history reset) and legacy fixed `pretrain_epochs` for provenance compatibility with archived runs.
- **Sample counts**: With the default 6-month input window and 18-month forecast horizon, each 30-year window yields 336 matched forecast–observation pairs per lead (330 pairs for a 12-month input window).
- **Five-window NOAA Niño 3.4 SDs (detrended, 360 months, `ddof=1`)**: `1876–1905`: `0.9788 °C`, `1906–1935`: `0.8259 °C`, `1935–1964`: `0.7824 °C`, `1966–1995`: `0.8621 °C`, `1996–2025`: `0.8996 °C`.
