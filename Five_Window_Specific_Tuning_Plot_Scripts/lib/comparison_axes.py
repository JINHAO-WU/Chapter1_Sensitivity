"""Common scales and calendar positions for comparisons across five windows."""

from __future__ import annotations

import numpy as np

# =============================================================================
# User configuration: baseline ranges expand outwards, never separately by window.
# =============================================================================
CORRELATION_LIMITS = (-0.2, 1.0)
CORRELATION_TICK_STEP = 0.2
YEAR_TICK_OFFSETS = (0, 5, 10, 15, 20, 25, 29)


def expanded_limits(values, baseline, step, *, symmetric=False):
    """Enclose all finite values on a shared grid, retaining the baseline range."""
    finite = np.asarray(values, dtype=float).ravel()
    finite = finite[np.isfinite(finite)]
    low, high = map(float, baseline)
    if len(finite):
        low = min(low, float(finite.min()))
        high = max(high, float(finite.max()))
    if symmetric:
        bound = np.ceil(max(abs(low), abs(high)) / step - 1e-10) * step
        low, high = -bound, bound
    else:
        low = np.floor(low / step + 1e-10) * step
        high = np.ceil(high / step - 1e-10) * step
    return round(float(low), 12), round(float(high), 12)


def axis_ticks(limits, step):
    """Use explicit tick positions rather than per-panel automatic locators."""
    first = np.ceil(limits[0] / step - 1e-10) * step
    return np.round(np.arange(first, limits[1] + step * 1e-8, step), 12)


def correlation_limits(metrics):
    return expanded_limits(metrics["r"], CORRELATION_LIMITS, CORRELATION_TICK_STEP)


def window_year_axis(window_id):
    """Return full 30-year bins and matching relative tick positions in real years."""
    start, end = map(int, window_id.split("_"))
    if end - start != 29:
        raise ValueError(f"Expected a 30-year window, got {window_id}")
    return np.arange(start, end + 1), np.asarray(YEAR_TICK_OFFSETS) + start
