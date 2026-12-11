"""Monthly and annual variance/covariance contributions.

Every source/window/lead keeps its own complete evaluation-sample means and N.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from A_basic_sources import SELECTED_WINDOWS, get_dl_sources, load_forecasts


# =============================================================================
# User configuration
# =============================================================================
DEFAULT_LEADS = (6,)
MIN_MONTHS = 3


def centered_monthly_contributions(monthly):
    """Retain the original I formulas, including population normalization by N."""
    if monthly.target_date.duplicated().any():
        raise ValueError("Annual contributions require unique target months within one window and lead.")
    if len(monthly) < MIN_MONTHS:
        raise ValueError(f"Only {len(monthly)} paired evaluation months are available.")
    values = monthly[["target_date", "pred", "real"]].copy()
    if not np.isfinite(values[["pred", "real"]].to_numpy()).all():
        raise ValueError("Annual contributions require finite paired predictions and observations.")
    count = len(values)
    mean_observation = float(values.real.mean())
    mean_prediction = float(values.pred.mean())
    observation_anomaly = values.real.to_numpy() - mean_observation
    prediction_anomaly = values.pred.to_numpy() - mean_prediction
    values["year"] = pd.DatetimeIndex(values.target_date).year
    values["observation_variance_contribution"] = observation_anomaly ** 2 / count
    values["prediction_observation_covariance_contribution"] = prediction_anomaly * observation_anomaly / count
    observation_variance = float(np.mean(observation_anomaly ** 2))
    prediction_variance = float(np.mean(prediction_anomaly ** 2))
    covariance = float(np.mean(prediction_anomaly * observation_anomaly))
    denominator = np.sqrt(observation_variance * prediction_variance)
    totals = {"n_target_months": count, "evaluation_observation_mean": mean_observation,
              "evaluation_prediction_mean": mean_prediction, "observation_variance": observation_variance,
              "prediction_variance": prediction_variance, "prediction_observation_covariance": covariance,
              "pearson_r": covariance / denominator if denominator else np.nan,
              "first_target_month": str(values.target_date.min())[:10],
              "last_target_month": str(values.target_date.max())[:10]}
    return values, totals


def annual_contributions(monthly):
    """Return original annual sums and their complete-window totals."""
    values, totals = centered_monthly_contributions(monthly)
    annual = values.groupby("year", as_index=False).agg(
        observation_variance_contribution=("observation_variance_contribution", "sum"),
        prediction_observation_covariance_contribution=("prediction_observation_covariance_contribution", "sum"),
        n_target_months=("target_date", "size"))
    if not np.isclose(annual.observation_variance_contribution.sum(), totals["observation_variance"],
                      rtol=1e-10, atol=1e-12):
        raise ValueError("Annual observation contributions do not sum to within-window variance.")
    if not np.isclose(annual.prediction_observation_covariance_contribution.sum(),
                      totals["prediction_observation_covariance"], rtol=1e-10, atol=1e-12):
        raise ValueError("Annual covariance contributions do not sum to within-window covariance.")
    annual["covariance_minus_observation_variance_contribution"] = (
        annual.prediction_observation_covariance_contribution - annual.observation_variance_contribution)
    return annual, totals


def _identity(monthly, source):
    return {"source_id": source["id"], "label": source["label"],
                "window_id": monthly.window_id.iloc[0], "lead": int(monthly.lead.iloc[0]),
                "window_start": int(monthly.window_start.iloc[0]), "window_end": int(monthly.window_end.iloc[0])}


def compute_all_contributions(windows=None, leads=None, sources=None):
    """Preserve the annual, totals API while keeping all identities separate."""
    selected_windows = SELECTED_WINDOWS if windows is None else windows
    selected_leads = DEFAULT_LEADS if leads is None else leads
    selected_sources = get_dl_sources() if sources is None else list(sources)
    source_lookup = {source["id"]: source for source in selected_sources}
    forecasts = load_forecasts(windows=selected_windows, leads=selected_leads,
                               sources=selected_sources, common_months=True)
    annual_tables, total_records = [], []
    for (source_id, window_id, lead), monthly in forecasts.groupby(["source_id", "window_id", "lead"], sort=False):
        annual, totals = annual_contributions(monthly.sort_values("target_date"))
        identity = _identity(monthly, source_lookup[source_id])
        for key, value in identity.items():
            annual[key] = value
        annual["normalizing_evaluation_months"] = totals["n_target_months"]
        annual_tables.append(annual)
        total_records.append({**identity, **totals})
    return pd.concat(annual_tables, ignore_index=True), pd.DataFrame(total_records)
