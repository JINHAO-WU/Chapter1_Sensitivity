"""Regrid raw monthly SST, remove seasonality and trend, and then standardize X."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from netCDF4 import Dataset
import numpy as np
import pandas as pd
import xarray as xr

import experiment_config as cfg
from shared_core.pipeline_utils import file_hash, file_lock, replace_output


# Configuration
CDO = ("wsl.exe", "--exec", "cdo") if os.name == "nt" else ("cdo",)
CDO_GRID = "r144x73"
LAT = np.arange(-60, 62.5, 2.5)
LON = np.arange(0, 360, 2.5)
MONTHS = pd.period_range(f"{cfg.RECORD[0]}-01", f"{cfg.RECORD[1]}-12", freq="M")
MIN_RESIDUAL_SD = 1e-10


def cdo_path(path):
    path = str(Path(path).resolve())
    if os.name == "nt" and CDO[0].lower() == "wsl.exe":
        return subprocess.check_output(
            ["wsl.exe", "--exec", "wslpath", "-a", path], text=True, encoding="utf-8"
        ).strip()
    return path


def check_grid(sst):
    if sst.dims != ("time", "lat", "lon"):
        raise ValueError(f"Unexpected SST dimensions: {sst.dims}")
    np.testing.assert_array_equal(sst.lat.values, LAT)
    np.testing.assert_array_equal(sst.lon.values, LON)
    if not pd.DatetimeIndex(sst.time.values).to_period("M").equals(MONTHS):
        raise ValueError("Expected consecutive months from January 1871 to December 2025")


def standardize_after_detrending(sst):
    """Detrend and standardize each grid cell separately by calendar month (ddof=0).

    For every grid cell and calendar month (Jan-Dec), removes the full-record
    linear trend (OLS with intercept, which also removes the calendar-month
    climatology) using only valid years, then divides the residuals by their
    calendar-month population standard deviation. Missing values remain NaN.
    """
    if sst.ndim != 3 or sst.shape[0] % 12:
        raise ValueError("Input field must contain complete years starting in January")
    sst = np.asarray(sst, dtype=np.float64)
    n_years = sst.shape[0] // 12
    by_month = sst.reshape(n_years, 12, *sst.shape[1:])
    valid = np.isfinite(by_month)
    month_count = valid.sum(axis=0)
    safe_count = np.maximum(month_count, 1)

    # Per-calendar-month OLS with intercept against elapsed year index.
    years = np.arange(n_years, dtype=np.float64)[:, None, None, None]
    mean_year = (years * valid).sum(axis=0) / safe_count
    centered_year = np.where(valid, years - mean_year, 0.0)
    year_ss = (centered_year**2).sum(axis=0)

    mean_value = np.where(valid, by_month, 0.0).sum(axis=0) / safe_count
    centered_value = np.where(valid, by_month - mean_value, 0.0)
    slope = (centered_year * centered_value).sum(axis=0) / np.where(year_ss > 0, year_ss, 1.0)
    residuals = np.where(valid, centered_value - slope * centered_year, 0.0)

    residual_slope = (centered_year * residuals).sum(axis=0) / np.where(year_ss > 0, year_ss, 1.0)
    amplitude = np.maximum(1.0, np.abs(centered_value).max(axis=0))
    np.testing.assert_allclose(residual_slope / amplitude, 0.0, atol=1e-12, rtol=0.0)

    # Calendar-month population SD (ddof=0) on detrended residuals.
    monthly_sd = np.sqrt((residuals**2).sum(axis=0) / safe_count)
    usable = monthly_sd > MIN_RESIDUAL_SD
    # A constant cell-month has no standardized anomaly; keep its valid dates at zero.
    standardized = np.divide(residuals, monthly_sd, out=np.zeros_like(residuals), where=usable)
    std_slope = (centered_year * np.where(valid, standardized, 0.0)).sum(axis=0) / np.where(year_ss > 0, year_ss, 1.0)
    np.testing.assert_allclose(std_slope, 0.0, atol=1e-12, rtol=0.0)
    standardized = np.where(valid, standardized, np.nan)
    return standardized.reshape(sst.shape).astype(np.float32), {
        "max_abs_residual_slope_native_units_per_year": float(np.max(np.abs(residual_slope))),
        "max_abs_standardized_slope_per_year": float(np.max(np.abs(std_slope))),
        "grid_months_with_undefined_or_zero_sd": int(((~usable) & (month_count > 0)).sum()),
    }


def write_sst(path, sst, identity, checks):
    with Dataset(path, "w") as output:
        output.setncatts({"provenance": json.dumps(identity), "checks": json.dumps(checks)})
        for dimension in sst.dims:
            output.createDimension(dimension, sst.sizes[dimension])
        time = output.createVariable("time", "i4", ("time",))
        time.units = "days since 1871-01-01 00:00:00"
        time.calendar = "proleptic_gregorian"
        time[:] = (MONTHS.to_timestamp().to_numpy("datetime64[D]") - np.datetime64("1871-01-01")).astype("int32")
        for dimension, units in (("lat", "degrees_north"), ("lon", "degrees_east")):
            coordinate = output.createVariable(dimension, "f8", (dimension,))
            coordinate.units = units
            coordinate[:] = sst[dimension].values
        field = output.createVariable("sst", "f4", sst.dims, zlib=True, complevel=2, fill_value=np.nan)
        field.setncatts(sst.attrs)
        field[:] = sst.values


def prepare_product(product):
    raw = cfg.RAW_SST[product]
    archive = cfg.ARCHIVED_SST[product]
    output = cfg.prepared_sst(product)
    cdo_version = subprocess.check_output([*CDO, "-V"], stderr=subprocess.STDOUT, text=True).splitlines()[0]
    identity = {
        "experiment": cfg.EXPERIMENT,
        "product": product,
        "raw_filename": raw.name,
        "raw_sha256": file_hash(raw),
        "reference_sst_sha256": file_hash(archive),
        "recipe_sha256": file_hash(__file__),
        "cdo": cdo_version,
        "record": f"{cfg.RECORD[0]}–{cfg.RECORD[1]}",
        "processing": "bilinear regridding, target-detrended valid mask, per-calendar-month OLS detrend, per-calendar-month z-score (ddof=0)",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(output.with_suffix(".lock")):
        if output.is_file():
            with xr.open_dataset(output) as existing:
                check_grid(existing["sst"])
                previous = json.loads(existing.attrs["provenance"])
                if previous == identity:
                    print(f"{product}: using prepared SST {output}")
                    return output
                if previous["experiment"] != cfg.EXPERIMENT or previous["product"] != product:
                    raise ValueError(f"Existing file is not this full-detrending SST product: {output}")
            print(f"{product}: rebuilding prepared SST with changed provenance")

        with TemporaryDirectory(dir=output.parent, prefix="cdo_") as temporary:
            regridded = Path(temporary) / "regridded.nc"
            selected = Path(temporary) / "selected.nc"
            subprocess.run([*CDO, f"remapbil,{CDO_GRID}", cdo_path(raw), cdo_path(regridded)], check=True)
            first, last = cfg.RECORD
            subprocess.run(
                [*CDO, f"seldate,{first}-01-01,{last}-12-31", cdo_path(regridded), cdo_path(selected)],
                check=True,
            )
            with xr.open_dataset(selected) as dataset, xr.open_dataset(archive) as old:
                raw_sst = dataset["sst"].sel(lat=slice(LAT[0], LAT[-1]))
                old_sst = old["sst"].sel(lat=slice(LAT[0], LAT[-1]))
                check_grid(raw_sst)
                check_grid(old_sst)
                old_valid = np.isfinite(old_sst.values)
                raw_values = raw_sst.values
                raw_valid = np.isfinite(raw_values)
                if np.any(old_valid & ~raw_valid):
                    raise ValueError(f"{product}: regridded raw SST is missing where target-detrended SST was valid")
                values, checks = standardize_after_detrending(np.where(old_valid, raw_values, np.nan))
                new_valid = np.isfinite(values)
                checks["raw_values_excluded_by_reference_mask"] = int(np.count_nonzero(raw_valid & ~old_valid))
                checks["valid_sst_values"] = int(new_valid.sum())
                checks["reference_valid_sst_values"] = int(old_valid.sum())
                checks["valid_mask_disagreements"] = int(np.count_nonzero(old_valid != new_valid))
                if checks["valid_mask_disagreements"]:
                    raise ValueError(f"{product}: reference and full-detrending valid SST masks differ: {checks}")
                if not checks["valid_sst_values"]:
                    raise ValueError(f"{product}: no valid standardized SST")
                sst = xr.DataArray(
                    values, dims=raw_sst.dims, coords={dim: raw_sst[dim].values for dim in raw_sst.dims},
                    name="sst", attrs={"units": "1", "long_name": "Standardized detrended SST anomaly"},
                )
            staged = Path(temporary) / output.name
            write_sst(staged, sst, identity, checks)
            replace_output(staged, output)
    print(f"{product}: {checks}")
    return output


if __name__ == "__main__":
    for selected_product in cfg.PRODUCTS:
        prepare_product(selected_product)
