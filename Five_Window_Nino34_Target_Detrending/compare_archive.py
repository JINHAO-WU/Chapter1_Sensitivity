"""Compile verified target-detrended refits and paired original-target lead metrics."""

import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
for _path in (_HERE.parent, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from combined_config import BASELINE_PREDICTIONS, BATCH_CASES, INPUT_MONTHS, LEADS, STATUS, TABLES, WINDOWS
from shared_core.pipeline_utils import atomic_json, file_hash, read_json


# Configuration
GROUPS = ["batch", "configuration", "observation", "start_year", "end_year", "lead"]
SAMPLES_PER_WINDOW = 30 * 12 - INPUT_MONTHS - LEADS
CORRELATION_THRESHOLD = 0.5
SCORE_INPUTS = {
    "chapter1": ("chapter1_prediction_C", "original_observation_C"),
    "target_detrended_native": ("target_detrended_prediction_native_C", "target_detrended_observation_native_C"),
}


def calculate_scores(predicted, observed):
    predicted = predicted.to_numpy(dtype=float)
    observed = observed.to_numpy(dtype=float)
    error = predicted - observed
    return {
        "pearson_r": float(np.corrcoef(predicted, observed)[0, 1]) if np.ptp(predicted) and np.ptp(observed) else np.nan,
        "rmse_C": float(np.sqrt(np.mean(error**2))),
        "bias_C": float(np.mean(error)),
        "forecast_sd_C": float(np.std(predicted, ddof=1)),
        "observed_sd_C": float(np.std(observed, ddof=1)),
    }


def lead_scores(monthly):
    rows = []
    for group, pairs in monthly.groupby(GROUPS, sort=False):
        if len(pairs) != SAMPLES_PER_WINDOW or pairs.target_month.nunique() != SAMPLES_PER_WINDOW:
            raise ValueError(f"Invalid paired target month count for {group}")
        expected_dates = pd.date_range(f"{group[3]}-01-01", periods=SAMPLES_PER_WINDOW, freq="MS")
        expected_dates += pd.offsets.MonthBegin(INPUT_MONTHS + group[-1] - 1)
        if not np.array_equal(np.sort(pairs.target_month.to_numpy()), expected_dates.to_numpy()):
            raise ValueError(f"Wrong paired target months for {group}")
        row = dict(zip(GROUPS, group))
        row["n_months"] = len(pairs)
        measures = {scale: calculate_scores(pairs[predicted], pairs[observed])
                    for scale, (predicted, observed) in SCORE_INPUTS.items()}
        for scale, scores in measures.items():
            row.update({f"{scale}_{metric}": value for metric, value in scores.items()})
        row.update({f"target_detrended_change_{metric}": value - measures["chapter1"][metric]
                    for metric, value in measures["target_detrended_native"].items()})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["start_year", "configuration", "lead"], ignore_index=True)


def check_legacy_reference(metrics, provenance):
    # Cross-check against the frozen historical JASMIN reference table (legacy "DT01" column names).
    original = STATUS / "DT01_reference_lead_metrics.csv"
    if provenance["reference_lead_metrics_sha256"] != file_hash(original):
        raise ValueError("JASMIN's reference metric table checksum differs from its manifest")
    keys = ["configuration", "start_year", "end_year", "lead"]
    ours = metrics.loc[metrics.batch == "DT01"].set_index(keys).sort_index()
    comparable = ["n_months", *[column for column in ours.columns if column.startswith(("chapter1_", "target_detrended_native_"))]]
    reference_columns = [col.replace("target_detrended_native_", "DT01_native_") for col in comparable]
    reference = pd.read_csv(original, usecols=["product", *keys[1:], *reference_columns])
    reference = reference.rename(columns={
        "product": "configuration",
        **{old: new for old, new in zip(reference_columns, comparable)},
    }).set_index(keys).sort_index()
    if not len(ours) or not ours.index.isin(reference.index).all() or not reference.index.is_unique:
        raise ValueError("Merged target-detrended results do not match the reference task identities")
    pd.testing.assert_frame_equal(ours[comparable], reference.loc[ours.index, comparable],
                                  check_exact=False, atol=1e-12, rtol=1e-10)
    return len(ours)


def count_leads_above_threshold(metrics, tasks):
    keys = ["configuration", "start_year", "end_year"]
    counts = metrics.assign(
        chapter1_leads=metrics.chapter1_pearson_r.gt(CORRELATION_THRESHOLD),
        detrended_leads=metrics.target_detrended_native_pearson_r.gt(CORRELATION_THRESHOLD),
    ).groupby(keys, as_index=False).agg(
        available_leads=("lead", "size"),
        chapter1_leads=("chapter1_leads", "sum"),
        detrended_leads=("detrended_leads", "sum"),
    )
    result = tasks[keys + ["result_status"]].merge(counts, on=keys, how="left", validate="one_to_one")
    for column in ("available_leads", "chapter1_leads", "detrended_leads"):
        result[column] = result[column].astype("Int64")
    result["change_in_leads"] = result.detrended_leads - result.chapter1_leads
    return result.assign(r_threshold=CORRELATION_THRESHOLD)


def observation_product_gaps(metrics):
    keys = ["start_year", "end_year", "lead"]
    measures = ("pearson_r", "rmse_C")
    score_columns = [f"{variant}_{measure}" for variant in SCORE_INPUTS for measure in measures]
    noaa = metrics.loc[metrics.configuration.eq("NOAA"), keys + score_columns]
    hadisst = metrics.loc[metrics.configuration.eq("HadISST"), keys + score_columns]
    pairs = noaa.merge(hadisst, on=keys, suffixes=("_NOAA", "_HadISST"), validate="one_to_one")
    result = pairs[keys].copy()
    for measure in measures:
        for variant in SCORE_INPUTS:
            score = f"{variant}_{measure}"
            result[f"{score}_NOAA_minus_HadISST"] = pairs[f"{score}_NOAA"] - pairs[f"{score}_HadISST"]
        result[f"target_detrended_gap_change_{measure}"] = (
            result[f"target_detrended_native_{measure}_NOAA_minus_HadISST"]
            - result[f"chapter1_{measure}_NOAA_minus_HadISST"]
        )
    return result


def write_csv(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    data.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def main():
    from verify_batch import collect_results

    STATUS.mkdir(exist_ok=True)
    snapshot = read_json(STATUS / "jasmin_snapshot.json")
    provenance = read_json(STATUS / "provenance.json")
    has_baseline = BASELINE_PREDICTIONS.is_dir()
    rows, parts = collect_results(snapshot, provenance, include_baseline=has_baseline)

    tasks = pd.DataFrame(rows).sort_values(["start_year", "configuration"], ignore_index=True)
    count = int((tasks.result_status == "verified").sum())
    expected_task_count = sum(len(cases) for cases in BATCH_CASES.values()) * len(WINDOWS)
    if len(tasks) != expected_task_count or tasks.duplicated(["configuration", "start_year", "end_year"]).any():
        raise ValueError("Invalid unified task inventory")
    write_csv(TABLES / "task_coverage.csv", tasks)
    if not count:
        raise ValueError("No verified target-detrended refits. See task_coverage.csv for details.")
    if not has_baseline:
        print(
            f"Verified {count}/{len(tasks)} target-detrended refits (skipped paired original-target baseline tables "
            f"because {BASELINE_PREDICTIONS} is not present locally)."
        )
        return

    # Keep the original window and source order when the NOAA TL slot moves to its own job.
    from combined_config import TL_BATCH
    group_order = {name: i for i, name in enumerate(BATCH_CASES)}
    group_order[TL_BATCH] = group_order["DT01_Extended"]
    parts.sort(key=lambda part: (group_order[part.batch.iat[0]], part.start_year.iat[0]))
    monthly = pd.concat(parts, ignore_index=True)
    metrics = lead_scores(monthly)
    if (len(monthly), len(metrics)) != (count * LEADS * SAMPLES_PER_WINDOW, count * LEADS):
        raise ValueError("The output is incomplete or has duplicate leads")
    matched = check_legacy_reference(metrics, provenance)
    threshold_filename = "lead_counts_r_gt_0p5.csv"
    gap_filename = "target_detrended_product_gaps.csv"
    write_csv(TABLES / "paired_monthly.csv", monthly)
    write_csv(TABLES / "lead_metrics.csv", metrics)
    write_csv(TABLES / threshold_filename, count_leads_above_threshold(metrics, tasks))
    write_csv(TABLES / gap_filename, observation_product_gaps(metrics))
    atomic_json(STATUS / "comparison_summary.json", {
        "jasmin_checked_at_utc": max(snapshot["batches"][batch].get("checked_at_utc", snapshot["checked_at_utc"])
                                     for batch in BATCH_CASES), "verified_refits": count,
        "task_total": len(tasks), "lead_rows": len(metrics), "paired_month_rows": len(monthly),
        "legacy_reference_lead_rows_reproduced": matched,
        "detrended_score_scale": "native",
        "output_sha256": {name: file_hash(TABLES / name)
                          for name in ("task_coverage.csv", "paired_monthly.csv", "lead_metrics.csv",
                                       threshold_filename, gap_filename)},
    })
    print(f"Verified {count}/{len(tasks)} refits and reproduced {matched} legacy reference lead scores.")


if __name__ == "__main__":
    main()
