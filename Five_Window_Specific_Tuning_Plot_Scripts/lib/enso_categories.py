"""Shared monthly ENSO classes and globally identified observed event segments.

Events are continuous same-phase runs, with no minimum-duration rule. These
segments are bookkeeping units, not a claim of statistical independence.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import xarray as xr

from A_basic_sources import OBSERVATION_PATHS


# =============================================================================
# User configuration
# =============================================================================
OBSERVATION_FIELD = "sst"
OBSERVATION_TOLERANCE = 1e-5  # Allow the prediction pickle's float32 conversion.
# Explicit verification-index mapping, including the CMIP6-only experiment.
SOURCE_OBSERVATIONS = {
    "source_1": "NOAA", "source_2": "HadI", "source_3": "NOAA",
    "source_4": "NOAA", "source_5": "NOAA", "source_6": "NOAA",
    "source_7": "NOAA", "source_8": "NOAA", "source_9": "NOAA",
    "source_10": "NOAA",
}
ENSO_CLASS_ORDER = {
    3: ("EN", "N", "LN"),
    5: ("Strong EN", "Weak EN", "N", "Weak LN", "Strong LN"),
}
PHASE_THRESHOLD_C = 0.5
STRONG_THRESHOLD_C = 1.5
EVENT_COLUMNS = [
    "event_id", "observation", "event_start", "event_end", "duration_months",
    "phase", "peak_month", "peak_degC", "event_class_3", "event_class_5",
    "record_start_censored", "record_end_censored",
]


def event_order(n_type=5):
    """Return the warm-to-cold class order for figures and tables."""
    if n_type not in ENSO_CLASS_ORDER:
        raise ValueError("The five-window figures support three or five classes.")
    return list(ENSO_CLASS_ORDER[n_type])


def classify_nino(value, n_type=5):
    """Classify a monthly anomaly with inclusive warm and cold thresholds."""
    if not np.isfinite(value):
        return None
    event_order(n_type)
    if abs(value) < PHASE_THRESHOLD_C:
        return "N"
    phase = "EN" if value > 0 else "LN"
    if n_type == 3:
        return phase
    intensity = "Strong" if abs(value) >= STRONG_THRESHOLD_C else "Weak"
    return f"{intensity} {phase}"


@lru_cache(maxsize=4)
def _read_observation(path, field):
    with xr.open_dataset(path) as dataset:
        values = dataset[field].squeeze(drop=True).load()
    if values.dims != ("time",):
        raise ValueError(f"Expected a one-dimensional monthly observation: {values.dims}")
    months = pd.DatetimeIndex(values.time.values).to_period("M")
    series = pd.Series(np.asarray(values.values, dtype=float), index=months,
                       name="observed_nino34")
    expected = pd.period_range(months[0], months[-1], freq="M")
    if not months.equals(expected) or not np.isfinite(series.to_numpy()).all():
        raise ValueError("The full observed index must be ordered, unique, finite and continuous.")
    return series


def load_observed_index(source):
    """Load the full verification index belonging to this explicit source."""
    source_id = source if isinstance(source, str) else source["id"]
    if source_id not in SOURCE_OBSERVATIONS:
        raise KeyError(f"No verification-index mapping for {source_id!r}")
    observation = SOURCE_OBSERVATIONS[source_id]
    return _read_observation(str(OBSERVATION_PATHS[observation]), OBSERVATION_FIELD).copy()


def identify_event_segments(index, observation="observed"):
    """Identify global same-phase runs and classify each by its full-run peak."""
    if not isinstance(index.index, pd.PeriodIndex):
        index = index.copy()
        index.index = pd.DatetimeIndex(index.index).to_period("M")
    if not index.index.equals(pd.period_range(index.index[0], index.index[-1], freq="M")):
        raise ValueError("Event identification requires the continuous full observed record.")
    if not np.isfinite(index.to_numpy()).all():
        raise ValueError("Event identification cannot bridge missing observations.")
    monthly_classes = index.map(lambda value: classify_nino(value, 3))
    phases = monthly_classes.map({"EN": 1, "N": 0, "LN": -1}).to_numpy()
    boundaries = np.flatnonzero(np.r_[True, phases[1:] != phases[:-1], True])
    records = []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        phase = int(phases[start])
        if phase == 0:
            continue
        segment = index.iloc[start:stop]
        peak_month = segment.idxmax() if phase > 0 else segment.idxmin()
        peak_value = float(segment.loc[peak_month])
        records.append({
            "event_id": f"{observation}_{'EN' if phase > 0 else 'LN'}_{segment.index[0].strftime('%Y%m')}",
            "observation": observation, "event_start": segment.index[0],
            "event_end": segment.index[-1], "duration_months": len(segment),
            "phase": phase, "peak_month": peak_month, "peak_degC": peak_value,
            "event_class_3": classify_nino(peak_value, 3),
            "event_class_5": classify_nino(peak_value, 5),
            "record_start_censored": bool(start == 0),
            "record_end_censored": bool(stop == len(index)),
        })
    return pd.DataFrame(records, columns=EVENT_COLUMNS)


def source_event_catalog(source):
    """Return the source's observed series and its full-record event catalog."""
    source_id = source if isinstance(source, str) else source["id"]
    index = load_observed_index(source)
    return index, identify_event_segments(index, SOURCE_OBSERVATIONS[source_id])


def validate_observed_months(monthly, index):
    """Check prediction verification values against the corresponding full index."""
    months = pd.DatetimeIndex(monthly["target_date"]).to_period("M")
    reference = index.reindex(months).to_numpy()
    actual = monthly["real"].to_numpy(dtype=float)
    if not np.isfinite(reference).all():
        raise ValueError("Prediction target months extend outside the full observed index.")
    if not np.allclose(actual, reference, rtol=0, atol=OBSERVATION_TOLERANCE):
        difference = float(np.max(np.abs(actual - reference)))
        raise ValueError(f"Prediction verification values disagree with their observed index ({difference:.3g}).")


def sampled_event_segments(monthly, index, events):
    """Return each sampled global event once, with evaluation-coverage flags."""
    validate_observed_months(monthly, index)
    months = pd.DatetimeIndex(monthly["target_date"]).to_period("M")
    if months.has_duplicates:
        raise ValueError("Event counts require unique target months within the evaluated sample.")
    month_set = set(months)
    records = []
    for event in events.to_dict("records"):
        full_months = pd.period_range(event["event_start"], event["event_end"], freq="M")
        sampled = [month for month in full_months if month in month_set]
        if not sampled:
            continue
        records.append({**event, "sampled_months": len(sampled),
                        "evaluation_start": months.min(), "evaluation_end": months.max(),
                        "event_fully_sampled": len(sampled) == len(full_months),
                        "peak_sampled": event["peak_month"] in month_set,
                        "starts_before_evaluation": event["event_start"] < months.min(),
                        "ends_after_evaluation": event["event_end"] > months.max()})
    columns = EVENT_COLUMNS + ["sampled_months", "evaluation_start", "evaluation_end",
                               "event_fully_sampled", "peak_sampled",
                               "starts_before_evaluation", "ends_after_evaluation"]
    return pd.DataFrame(records, columns=columns)


def classification_counts(monthly, n_type=5):
    """Build raw monthly confusion counts without converting missing classes to zero skill."""
    order = event_order(n_type)
    real_classes = monthly["real"].map(lambda value: classify_nino(value, n_type))
    pred_classes = monthly["pred"].map(lambda value: classify_nino(value, n_type))
    raw = np.zeros((len(order), len(order)), dtype=int)
    lookup = {label: position for position, label in enumerate(order)}
    for actual, predicted in zip(real_classes, pred_classes):
        if actual is None or predicted is None:
            raise ValueError("Classification requires finite paired predictions and observations.")
        raw[lookup[actual], lookup[predicted]] += 1
    return raw


def class_metric_table(raw, n_type=5):
    """Return count-based precision/recall/F1 with explicit undefined denominators."""
    records = []
    for position, label in enumerate(event_order(n_type)):
        actual = int(raw[position, :].sum())
        predicted = int(raw[:, position].sum())
        true_positive = int(raw[position, position])
        records.append({"class": label, "observed_months": actual,
                        "predicted_months": predicted, "true_positive_months": true_positive,
                        "precision": true_positive / predicted if predicted else np.nan,
                        "recall": true_positive / actual if actual else np.nan,
                        "f1": 2 * true_positive / (actual + predicted) if actual else np.nan})
    return pd.DataFrame(records)
