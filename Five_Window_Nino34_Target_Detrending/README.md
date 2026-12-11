# Five-Window Niño 3.4 Target Detrending

This directory consolidates the 50 verified detrended-target experiments (10 training configurations × 5 thirty-year windows across batches `DT01`, `DT01_Extended`, and `DT01_20CMIP6`), including Optuna TPE study verification, summary tables, paired baseline comparisons, and JASMIN artifact syncing.

## Coverage and Shared Layout

- **Verified archive**: 50/50 tasks (1,000 completed Optuna TPE trials + seed-0 refit weights and predictions each) pass full provenance and checksum verification. Eight supplemental `1996–2025` HadISST variants are being completed on JASMIN `orchid`.
- **Shared modules & data**:
  - Shared training, Optuna search, model, and provenance utilities live in [`shared_core/`](../shared_core/).
  - Detrended Niño 3.4 target labels (40 NetCDF files) live in the root `Data/Detrended/` directory and are resolved via `combined_config.py` without altering archived provenance keys or SHA-256 digests.
  - Historical non-detrended baseline predictions (used optionally by `compare_archive.py`) reside locally under `archive/original_targets_five_window/`.

## Usage

Run directly from the repository root or this directory using the project PyTorch environment:

```bash
# 1. Standalone 50/50 study & prediction integrity check (no legacy baseline required)
python Five_Window_Nino34_Target_Detrending/verify_batch.py

# 2. Compile lead metrics and (when local archive baselines exist) paired comparison tables
python Five_Window_Nino34_Target_Detrending/compare_archive.py

# 3. Plot paired detrended vs. original-target skill curves
python Five_Window_Nino34_Target_Detrending/plot_paired_lines.py

# 4. Sync newly completed runs from JASMIN
python Five_Window_Nino34_Target_Detrending/sync_jasmin.py
```

## Tracked Tables and Ignored Artifacts

| Path | Contents |
| --- | --- |
| `tables/task_coverage.csv` | Slurm status, trial counts, winning hyperparameters, and verification status for all 50 tasks |
| `tables/lead_metrics.csv` | Lead-by-lead correlation, RMSE, bias, and spread for detrended vs. original targets |
| `tables/lead_counts_r_gt_0p5.csv` | Count of leads (`1–18`) with `Pearson r > 0.5` per configuration and window |
| `tables/DT01_product_gaps.csv` | NOAA minus HadISST skill and RMSE differences across windows and leads |
| `tables/paper_tables/` | Manuscript supplementary tables (`Table_S2`, `Table_S3`, `Table_S4`) exported by `export_paper_tables.py` |
| `Optuna/`, `Predictions/`, `figures/`, `tables/paired_monthly.csv` | Large local artifacts excluded from GitHub via root `.gitignore` |
