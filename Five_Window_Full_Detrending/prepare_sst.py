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
    """Return standardized SST, keeping the missing-data mask through all fits."""
    if sst.ndim != 3 or sst.shape[0] % 12:
        raise ValueError("SST must contain complete years starting in January")
    sst = np.asarray(sst, dtype=np.float64)
    valid = np.isfinite(sst)
    month_shape = (-1, 12, *sst.shape[1:])
    valid_by_month = valid.reshape(month_shape)
    month_count = valid_by_month.sum(axis=0)
    anomalies = np.empty_like(sst).reshape(month_shape)
    monthly_mean = np.where(valid, sst, 0).reshape(month_shape).sum(axis=0)
    monthly_mean /= np.maximum(month_count, 1)
    np.subtract(sst.reshape(month_shape), monthly_mean, out=anomalies)
    anomalies[~valid_by_month] = 0

    # OLS with an intercept, using each cell's valid dates and elapsed monthly time.
    time = np.arange(sst.shape[0], dtype=np.float64)[:, None, None]
    count = np.maximum(valid.sum(axis=0), 1)
    mean_time = (time * valid).sum(axis=0) / count
    centered_time = np.where(valid, time - mean_time, 0)
    time_ss = (centered_time**2).sum(axis=0)
    anomalies = anomalies.reshape(sst.shape)
    mean_anomaly = anomalies.sum(axis=0) / count
    slope = (centered_time * anomalies).sum(axis=0) / np.where(time_ss > 0, time_ss, 1)
    residuals = np.where(valid, anomalies - mean_anomaly - slope * centered_time, 0)
    residual_slope = (centered_time * residuals).sum(axis=0) / np.where(time_ss > 0, time_ss, 1)
    np.testing.assert_allclose(residual_slope, 0, atol=1e-12, rtol=0)

    # Use the post-detrending calendar-month mean and population SD at each cell.
    residuals = residuals.reshape(month_shape)
    mean_residual = residuals.sum(axis=0) / np.maximum(month_count, 1)
    centered = np.where(valid_by_month, residuals - mean_residual, 0)
    monthly_sd = np.sqrt((centered**2).sum(axis=0) / np.maximum(month_count, 1))
    usable = monthly_sd > MIN_RESIDUAL_SD
    # A constant month has no standardized anomaly. Keep its valid dates at zero.
    standardized = np.divide(centered, monthly_sd, out=np.zeros_like(centered), where=usable)
    standardized = np.where(valid_by_month, standardized, np.nan)
    return standardized.reshape(sst.shape).astype(np.float32), {
        "max_abs_residual_slope_C_per_month": float(np.max(np.abs(residual_slope))),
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
        "dt01_sst_sha256": file_hash(archive),
        "recipe_sha256": file_hash(__file__),
        "cdo": cdo_version,
        "record": f"{cfg.RECORD[0]}–{cfg.RECORD[1]}",
        "processing": "bilinear regridding, DT01 valid mask, calendar-month mean, OLS detrend, residual calendar-month z-score (ddof=0)",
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
                    raise ValueError(f"Existing file is not this DT02 SST product: {output}")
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
                    raise ValueError(f"{product}: regridded raw SST is missing where DT01 was valid")
                values, checks = standardize_after_detrending(np.where(old_valid, raw_values, np.nan))
                new_valid = np.isfinite(values)
                checks["raw_values_excluded_by_dt01_mask"] = int(np.count_nonzero(raw_valid & ~old_valid))
                checks["valid_sst_values"] = int(new_valid.sum())
                checks["dt01_valid_sst_values"] = int(old_valid.sum())
                checks["valid_mask_disagreements"] = int(np.count_nonzero(old_valid != new_valid))
                if checks["valid_mask_disagreements"]:
                    raise ValueError(f"{product}: DT01 and DT02 valid SST masks differ: {checks}")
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
