"""Check source files, task definitions, calendars, and the detrending calculation."""

import json

import numpy as np
from netCDF4 import Dataset, num2date

import experiment_config as cfg
from prepare_predictors import MEMBERS, OHC_FILES, OHC_REFERENCE, raw_member_files
from prepare_sst import standardize_after_detrending


# Configuration
CHECK_PREPARED = False
EXPECTED_SIZES = {"full_detrending_50": 50, "full_detrending_hadisst_8": 8,
                  "full_detrending_58": 58, "dt01_noaa_tl_5": 5, "full_detrending_pilot": 1}


def check_months(paths, variable, first, last, *, select=False):
    months = []
    for path in paths:
        with Dataset(path) as ds:
            field = ds[variable]
            time = ds[field.dimensions[0]]
            dates = num2date(time[:], time.units, getattr(time, "calendar", "standard"))
            months.extend(d.year * 12 + d.month - 1 for d in dates)
            assert field.shape[0] == len(dates), path
    expected = np.arange(first * 12, (last + 1) * 12)
    if select:
        months = [m for m in months if expected[0] <= m <= expected[-1]]
    np.testing.assert_array_equal(months, expected)


def check_transform():
    rng = np.random.default_rng(41)
    t = np.arange(240)[:, None, None]
    # Include strongly season-dependent linear warming (e.g., sea-ice margin) to verify zero post-z-score drift.
    month_idx = (np.arange(240) % 12)[:, None, None]
    seasonal_slope = np.where(month_idx < 6, 0.01, 0.12)
    field = rng.normal(size=(240, 3, 2)) + seasonal_slope * t + np.sin(t * np.pi / 6)
    field[::17, 0, 0] = np.nan
    field[:, 2, 1] = np.nan
    output, checks = standardize_after_detrending(field)
    np.testing.assert_array_equal(np.isfinite(output), np.isfinite(field))
    years = np.arange(20, dtype=np.float64)
    for month in range(12):
        subset = output[month::12].reshape(20, 6)[:, :5]
        np.testing.assert_allclose(np.nanmean(subset, axis=0), 0, atol=1e-6)
        np.testing.assert_allclose(np.nanstd(subset, axis=0, ddof=0), 1, atol=1e-6)
        for col in range(5):
            ok = np.isfinite(subset[:, col])
            y_c = years[ok] - years[ok].mean()
            slope = np.dot(y_c, subset[ok, col]) / np.dot(y_c, y_c)
            assert abs(slope) < 1e-6
    assert checks["max_abs_residual_slope_native_units_per_year"] < 1e-12
    assert checks["max_abs_standardized_slope_per_year"] < 1e-12


def check_prepared(reference, variable, physical_oras5=None):
    output = cfg.PREPARED_DIR / reference.relative_to(cfg.SHARED_DATA)
    with Dataset(output) as prepared, Dataset(reference) as archive:
        checks = json.loads(prepared.checks)
        assert checks["valid_mask_disagreements"] == 0
        use_lat = np.abs(archive["lat"][:]) <= 60
        np.testing.assert_array_equal(prepared["lat"][:], archive["lat"][use_lat])
        np.testing.assert_array_equal(prepared["lon"][:], archive["lon"][:])
        for start in range(0, len(prepared.dimensions["time"]), 12):
            chunk = slice(start, start + 12)
            ref = archive[variable][chunk, use_lat, :].filled(np.nan)
            if physical_oras5 is not None and start >= 1044:
                source_start = start - 1044
                ref = physical_oras5[variable][source_start:source_start + 12, use_lat, :].filled(np.nan)
            actual = prepared[variable][chunk].filled(np.nan)
            np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(ref))


def main():
    for suite, count in EXPECTED_SIZES.items():
        slots = cfg.task_slots(suite)
        assert len(slots) == len(set(slots)) == count
        for i, (name, year) in enumerate(slots):
            config = cfg.task_config(suite, i)
            if name.endswith("_TL"):
                assert (config["mode"], config["pretrain_epoch_rule"]) == ("transfer", "same_as_finetuning")
        print(suite, count)
    check_transform()
    for obs in cfg.PRODUCTS:
        check_months([cfg.RAW_SST[obs]], "sst", 1871, 2025, select=True)
        check_months([cfg.ARCHIVED_SST[obs]], "sst", 1871, 2025)
        check_months([cfg.target_detrended_paths(obs)["label"]], "sst", 1871, 2025)
    check_months(OHC_FILES, "ohc300", 1871, 2025)
    check_months([OHC_REFERENCE], "ohc300", 1871, 2025)
    assert len(MEMBERS) == 38
    for member in MEMBERS:
        check_months(raw_member_files(member), "tos", 1850, 2014)
        check_months([cfg.SHARED_DATA / "CMIP6/SST" / f"sst_{member}.nc"], "sst", 1850, 2014)
        check_months([cfg.SHARED_DATA / "Detrended/CMIP6" / f"{member}_Nino34.nc"], "sst", 1850, 2014)
    if CHECK_PREPARED:
        for reference in cfg.ARCHIVED_SST.values():
            check_prepared(reference, "sst")
        with Dataset(OHC_FILES[1]) as oras5:
            check_prepared(OHC_REFERENCE, "ohc300", oras5)
        for member in MEMBERS:
            check_prepared(cfg.SHARED_DATA / "CMIP6/SST" / f"sst_{member}.nc", "sst")
        print("Verified all 41 prepared files against the expected masks.")
    print("Verified two observed SST products, both OHC segments and 38 historical members.")


if __name__ == "__main__":
    main()

