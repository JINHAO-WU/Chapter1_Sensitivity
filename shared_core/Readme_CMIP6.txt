# Shared CMIP6 Model Member Lists (Chapter 1)

These explicit CMIP6 historical member lists are shared across all experiments
(legacy shared-parameter runs, five-window target-detrending runs, and
five-window full-detrending runs).

Because `Data/CMIP6/` contains additional models beyond these subsets, scripts
must always select from these explicit lists (see also
`shared_core/experiment_registry.py`) rather than auto-discovering all files in
`Data/CMIP6/`.

## 20-Model CMIP6 Subset (`NOAA_20CMIP6`)

CMIP_MODELS = (
    "ACCESS-CM2_hist_r1", "BCC-ESM1_hist_r1",
    "CAMS-CSM1-0_hist_r1", "CanESM5_hist_r1",
    "CESM2_hist_r1", "CIESM_hist_r1",
    "CMCC-CM2-SR5_hist_r1", "EC-Earth3-AerChem_hist_r1",
    "EC-Earth3_hist_r1", "FGOALS-f3-L_hist_r1",
    "FIO-ESM-2-0_hist_r1", "GFDL-CM4_hist_r1",
    "GISS-E2-1-G_hist_r1", "MIROC6_hist_r1",
    "IPSL-CM6A-LR_hist_r1", "FGOALS-g3_hist_r1",
    "MPI-ESM-1-2-HAM_hist_r1", "MRI-ESM2-0_hist_r1",
    "NorCPM1_hist_r1", "NorESM2-LM_hist_r1",
)

## 10-Model CMIP6 Subset (`10CMIP6`, `NOAA_10CMIP6`, `NOAA_10CMIP6_TL`)

CMIP_MODELS = (
    "CanESM5_hist_r1",
    "CESM2_hist_r1",
    "CMCC-CM2-SR5_hist_r1",
    "EC-Earth3_hist_r1",
    "FGOALS-f3-L_hist_r1",
    "GFDL-CM4_hist_r1",
    "MIROC6_hist_r1",
    "CIESM_hist_r1",
    "MRI-ESM2-0_hist_r1",
    "NorCPM1_hist_r1",
)

## Single-Model Multi-Member Ensembles

- `NOAA_10MIROC6`: `MIROC6_hist_r1` .. `MIROC6_hist_r10`
- `NOAA_10MIROC6_10CanESM5`: `MIROC6_hist_r1` .. `MIROC6_hist_r10` + `CanESM5_hist_r1` .. `CanESM5_hist_r10`
