# Five-Window Manuscript Figure and Table Scripts

This directory contains all plotting and table-export scripts for the Chapter 1 manuscript. By default, it reads the 50 archived detrended-target predictions (10 configurations × 5 thirty-year windows) from [`Five_Window_Nino34_Target_Detrending`](../Five_Window_Nino34_Target_Detrending/README.md). Each window participates in its own hyperparameter selection, so all figures report retrospective sensitivity diagnostics.

## 1. Switching the Active Experiment (`A_basic_sources.py`)

Edit one constant at the top of [`A_basic_sources.py`](A_basic_sources.py) to switch the active data source across all scripts (`USE_DETRENDED_TARGETS` is derived automatically for backward compatibility):

```python
ACTIVE_EXPERIMENT = "target_detrending"  # "target_detrending" | "full_detrending" | "original"
```

- `"target_detrending"` (default): reads `Five_Window_Nino34_Target_Detrending/Predictions/` and `Data/Detrended/Obs/`, saving outputs to `Five_Window_Nino34_Target_Detrending/figures/` and `tables/five_window_tuning/`.
- `"full_detrending"`: reads `Five_Window_Full_Detrending/Tuned/` for the follow-up full-detrending experiment.
- `"original"`: reads local non-detrended archives under `archive/original_targets_five_window/` and `Data/Obs/ENSO/`.

Configured windows: `1876–1905`, `1906–1935`, `1935–1964`, `1966–1995`, and `1996–2025` (default 6-month input → 336 matched forecast–observation pairs per lead across leads 1–18).

## 2. Layout and Usage

- Top-level entry points: `A_basic_sources.py` (central configuration), `plot_all.py` (batch runner), `export_paper_tables.py` (Tables S2–S4 exporter).
- `lib/`: shared utilities (`plot_style.py`, `analysis_output.py`, `comparison_axes.py`, `enso_categories.py`, `annual_contributions.py`).
- `plots/`: 16 standalone figure scripts (`A`–`K`, including the Fig. 1 CNN architecture diagram).

Run directly with the project PyTorch environment from the repository root or this folder:

```bash
# Regenerate all available manuscript figures
python Five_Window_Specific_Tuning_Plot_Scripts/plot_all.py

# Export supplementary Tables S2, S3, and S4 to tables/paper_tables/
python Five_Window_Specific_Tuning_Plot_Scripts/export_paper_tables.py

# Regenerate Fig. 1 CNN schematic (outputs to shared_assets/A_CNN_architecture/)
python Five_Window_Specific_Tuning_Plot_Scripts/plots/A_plot_cnn_architecture.py

# Run a single figure script (example: Fig. 2)
python Five_Window_Specific_Tuning_Plot_Scripts/plots/B_plot_lead_correlation.py
```

| Script | Output | Manuscript Item |
| --- | --- | --- |
| `plots/A_plot_cnn_architecture.py` | HamCNN schematic (editable PPTX, PDF, PNG preview) | Fig. 1 |
| `plots/A_1_plot_nino34_window_selection.py` | 126 sliding 30-year NOAA Niño 3.4 SDs & 5 selected windows | Fig. S2 |
| `plots/A_2_plot_NOAA_HadISST_nino34.py` | Five-window NOAA vs. HadISST detrended indices | Fig. S4 |
| `plots/B_plot_lead_correlation.py` | Lead 1–18 Pearson correlation for 10 variants per window | Fig. 2 & SI |
| `plots/C_plot_month_lead_correlation.py` | First-forecast-month × lead correlation heatmap (NOAA + differences) | Fig. 3 & SI |
| `plots/C_plot_three_month_target_season_correlation.py` | Rolling 3-month target-season × lead correlation heatmap | SI |
| `plots/D_plot_enso_phase_mean_bias.py` | Conditional warm/cold month mean bias (prediction minus observation) | Fig. 4 & SI |
| `plots/E_plot_nino34_std_seasonality.py` | Seasonal forecast standard deviation across leads (`ddof=1`) | Fig. 10 & SI |
| `plots/F_plot_window_comparison.py` | Five-window overview and 2×2 four-window (`1876–1995`) comparison | Fig. 9 & SI |
| `plots/G_plot_annual_contribution_heatmap.py` | Five-window observed index + annual covariance contribution & difference | Fig. 7 & SI |
| `plots/H_plot_enso_classification_metrics.py` | Lead-6 five-class confusion matrices and precision/recall/F1 | Fig. 8 & SI |
| `plots/I_1_plot_NOAA_HadISST_20CMIP6_skill_gain.py` | 9-variant NOAA vs. HadISST comparison (pending 8 HadISST runs) | Fig. S21 |
| `plots/I_2_plot_nino34_variant_time_series.py` | Fixed-lead (6 & 12) Niño 3.4 hindcast time series + skill/spread | Fig. 5 & SI |
| `plots/I_3_plot_target_month_correlation_and_std.py` | Target-calendar-month correlation and standard deviation (lead 12) | Fig. 6 & SI |
| `plots/J_plot_ohc_data_consistency.py` | SODA (1871–1957) & ORAS5 (1958–2025) OHC300 splice diagnostics (`ddof=0`) | Fig. S1 / Table S1 |
| `plots/K_plot_enso_category_support.py` | Full 360-month NOAA ENSO category counts per window | Fig. S3 |
| `export_paper_tables.py` | Exports `Table_S2`, `Table_S3` (full + 3dp), and `Table_S4` (lead 6) | Tables S2–S4 |

## 3. Conventions

- **ENSO classification thresholds**: Both `lib/enso_categories.py` (`classify_nino`) and `plots/K_plot_enso_category_support.py` use symmetric inclusive thresholds: `Strong EN ≥ +1.5 °C`, `Weak EN [+0.5, +1.5) °C`, `Neutral (−0.5, +0.5) °C`, `Weak LN (−1.5, −0.5] °C`, and `Strong LN ≤ −1.5 °C`.
- **Export controls**: Edit `EXPORT_TABLES`, `OVERWRITE_OUTPUTS`, and `OUTPUT_FORMATS` at the top of `lib/analysis_output.py`.
