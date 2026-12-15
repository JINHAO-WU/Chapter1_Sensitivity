# Five-Window Niño 3.4 Target Detrending

This directory contains 58 target-detrended experiments. The paired comparison covers 10 training configurations × 5 thirty-year windows. Eight supplemental HadISST configurations cover 1996–2025 only.

## NOAA transfer results updated on 2026-12-15

The active `NOAA_10CMIP6_TL` predictions and studies come from JASMIN array 15893970 under `Chapter1_Sensitivity/Five_Window_Full_Detrending/DT01_TL_Rerun`. Pretraining and fine-tuning share the sampled epoch count. The five selected counts in chronological window order are 10, 10, 10, 15 and 10. Each refit has a separate `*_refit_manifest.json`. The 40 remote checksums are recorded under `DT01_TL_Rerun` in `status/provenance.json`. The other 53 studies retain their original job and array indices.

The previous NOAA transfer run used 10 fixed pretraining epochs. The local backup is [DT01_TL_BACKUP_fixed_10_pretrain_epochs_2026-12-15](../archive/DT01_TL_BACKUP_fixed_10_pretrain_epochs_2026-12-15/BACKUP_INFO.md). It contains the old NOAA TL studies and predictions, the former figures and tables, and a SHA-256 inventory. The backup is excluded from Git.

## Coverage and Shared Layout

- **Verified archive**: Each task includes 1,000 completed Optuna TPE trials, seed-0 refit weights and predictions. The supplemental `DT01_HadISST` array (JASMIN job 13021675) is recorded in `status/jasmin_snapshot.json`. Its 56 remote file checksums are stored in `status/provenance.json` and checked by `verify_batch.py`.
- **Shared modules & data**:
  - Shared training, Optuna search, model, and provenance utilities live in [`shared_core/`](../shared_core/).
  - Detrended Niño 3.4 target labels (40 NetCDF files) live in the root `Data/Detrended/` directory and are resolved via `combined_config.py` without altering archived provenance keys or SHA-256 digests.
  - Historical non-detrended baseline predictions (used optionally by `compare_archive.py`) reside locally under `archive/original_targets_five_window/`.

## Usage

Run directly from the repository root or this directory using the project PyTorch environment:

```bash
# 1. Standalone integrity check for all 58 studies and predictions (no legacy baseline required)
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
| `tables/task_coverage.csv` | Slurm status, trial counts, winning hyperparameters, and verification status for the 50 five-window comparison tasks |
| `tables/lead_metrics.csv` | Lead-by-lead correlation, RMSE, bias, and spread for detrended vs. original targets |
| `tables/lead_counts_r_gt_0p5.csv` | Count of leads (`1–18`) with `Pearson r > 0.5` per configuration and window |
| `tables/target_detrended_product_gaps.csv` | NOAA minus HadISST skill and RMSE differences across windows and leads |
| `tables/paper_tables/` | Manuscript supplementary tables (`Table_S2`, `Table_S3`, `Table_S4`) exported by `export_paper_tables.py` |
| `Optuna/`, `Predictions/`, `figures/`, `tables/paired_monthly.csv` | Large local artifacts excluded from GitHub via root `.gitignore` |
