"""Prepare the gridded observational and model inputs for full detrending."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from netCDF4 import Dataset
import numpy as np
import xarray as xr

import experiment_config as cfg
from prepare_sst import CDO, CDO_GRID, LAT, LON, cdo_path, prepare_product, standardize_after_detrending
from shared_core.pipeline_utils import file_hash, file_lock, replace_output


# Configuration
MEMBERS = sorted(set(cfg.registry.CMIP6_20_MEMBERS + cfg.registry.CMIP6_10_MEMBERS
                     + cfg.registry.MIROC6_MEMBERS + cfg.registry.CANESM5_MEMBERS))
OHC_FILES = [cfg.RAW_ROOT / "Obs" / "OHC" / name for name in
             ("ohc300_SODA_1871-1957_cut.nc", "ohc300_ORAS5_1958-2025.nc")]
OHC_REFERENCE = cfg.SHARED_DATA / "Obs/OHC/ohc300_SODA_ORAS5_1871-2025.nc"


def raw_member_files(member):
    model, realization = member.split("_hist_")
    directory = cfg.RAW_ROOT / "CMIP6/Data"
    if model in ("CanESM5", "MIROC6", "GFDL-CM4"):
        directory /= model
    files = sorted(directory.glob(f"tos_Omon_{model}_historical_{realization}i1p1f1_gn_*.nc"))
    if not files:
        raise FileNotFoundError(member)
    return files


def month_numbers(field):
    return field.time.dt.year.values * 12 + field.time.dt.month.values - 1


def read_parts(files, variable, temporary):
    parts = []
    for i, path in enumerate(files):
        if variable == "sst":
            remapped = temporary / f"part_{i}.nc"
            # The IPSL archive removed its auxiliary area field before regridding.
            # Keep the native grid metadata intact for the other models.
            if path.name.startswith("tos_Omon_IPSL-CM6A-LR_"):
                selected = temporary / "ipsl_tos.nc"
                subprocess.run([*CDO, "delname,area", cdo_path(path), cdo_path(selected)], check=True)
                path = selected
            subprocess.run([*CDO, f"remapbil,{CDO_GRID}", cdo_path(path), cdo_path(remapped)], check=True)
            path = remapped
        with xr.open_dataset(path) as dataset:
            field = dataset["tos" if variable == "sst" else variable]
            if "time_counter" in field.dims:
                field = field.rename(time_counter="time")
            field = field.sel(lat=slice(-60, 60))
            np.testing.assert_array_equal(field.lat, LAT)
            np.testing.assert_array_equal(field.lon, LON)
            parts.append(field.transpose("time", "lat", "lon").load())
    return xr.concat(parts, dim="time", join="exact")


OHC_SODA_MONTHS = 87 * 12  # 1871-01 through 1957-12 (spliced with ORAS5 at 1958-01)


def prepare_field(files, reference, variable, first_year, years):
    output = cfg.PREPARED_DIR / reference.relative_to(cfg.SHARED_DATA)
    processing = (
        "Per-product (SODA 1871-1957, ORAS5 1958-2025) per-calendar-month OLS detrend and population z-score (ddof=0), spliced at 1958-01"
        if variable == "ohc300"
        else "Per-calendar-month OLS detrend and population z-score (ddof=0)"
    )
    identity = {
        "raw_sha256": {p.name: file_hash(p) for p in files},
        "reference_sha256": file_hash(reference),
        "recipe_sha256": [file_hash(__file__), file_hash(cfg.ROOT / "prepare_sst.py")],
        "processing": processing,
    }
    if variable == "sst":
        identity["cdo"] = subprocess.check_output([*CDO, "-V"], stderr=subprocess.STDOUT,
                                                   text=True).splitlines()[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(output.with_suffix(".lock")), TemporaryDirectory(dir=output.parent) as work:
        if output.exists():
            with xr.open_dataset(output) as existing:
                if json.loads(existing.attrs["provenance"]) == identity:
                    return
        field = read_parts(files, variable, Path(work))
        expected = np.arange(first_year * 12, (first_year + years) * 12)
        np.testing.assert_array_equal(month_numbers(field), expected)
        with xr.open_dataset(reference) as dataset:
            archived = dataset[variable].sel(lat=slice(-60, 60))
            np.testing.assert_array_equal(month_numbers(archived), expected)
            np.testing.assert_array_equal(archived.lat, LAT)
            np.testing.assert_array_equal(archived.lon, LON)
            mask = np.isfinite(archived.values)
            if variable == "ohc300":
                physical_mask = np.isfinite(field.values)
                np.testing.assert_array_equal(physical_mask[:OHC_SODA_MONTHS], mask[:OHC_SODA_MONTHS])
                legacy_cells = mask[OHC_SODA_MONTHS:] & ~physical_mask[OHC_SODA_MONTHS:]
                legacy_missing = int(legacy_cells.sum())
                if (legacy_missing != 76704 or legacy_cells.any(axis=0).sum() != 94
                        or np.any(physical_mask & ~mask)):
                    raise ValueError("Unexpected change in the archived OHC mask")
                mask = physical_mask
                # Detrend and standardize SODA (1871-1957) and ORAS5 (1958-2025) separately before splicing.
                soda_values, soda_checks = standardize_after_detrending(field.values[:OHC_SODA_MONTHS])
                oras5_values, oras5_checks = standardize_after_detrending(field.values[OHC_SODA_MONTHS:])
                values = np.concatenate([soda_values, oras5_values], axis=0)
                checks = {
                    "splice_month": "1958-01",
                    "soda_1871_1957": soda_checks,
                    "oras5_1958_2025": oras5_checks,
                    "legacy_oras5_finite_at_missing": legacy_missing,
                    "soda_reference_mask_disagreements": 0,
                    "oras5_raw_mask_disagreements": 0,
                }
            else:
                if not mask.any() or not np.isfinite(field.values[mask]).all():
                    raise ValueError(f"Raw coverage differs from the valid reference grid: {reference}")
                values, checks = standardize_after_detrending(np.where(mask, field.values, np.nan))
            np.testing.assert_array_equal(np.isfinite(values), mask)
            checks.update(valid_mask_disagreements=0, valid_values=int(mask.sum()))
            staged = Path(work) / output.name
            with Dataset(staged, "w") as output_file, Dataset(reference) as source:
                output_file.setncatts(dict(provenance=json.dumps(identity), checks=json.dumps(checks)))
                for dim in archived.dims:
                    output_file.createDimension(dim, archived.sizes[dim])
                    original = source[dim]
                    coord = output_file.createVariable(dim, original.dtype, (dim,))
                    for attr in ("units", "calendar", "axis", "standard_name"):
                        if attr in original.ncattrs():
                            coord.setncattr(attr, original.getncattr(attr))
                    coord[:] = original[:] if dim == "time" else archived[dim].values
                output_var = output_file.createVariable(variable, "f4", archived.dims,
                                                        zlib=True, complevel=2, fill_value=np.nan)
                output_var.units = "1"
                output_var[:] = values
        replace_output(staged, output)
        print(output, checks, flush=True)


if __name__ == "__main__":
    for product in cfg.PRODUCTS:
        prepare_product(product)
    prepare_field(OHC_FILES, OHC_REFERENCE, "ohc300", 1871, 155)
    for member in MEMBERS:
        reference = cfg.SHARED_DATA / "CMIP6/SST" / f"sst_{member}.nc"
        prepare_field(raw_member_files(member), reference, "sst", 1850, 165)

