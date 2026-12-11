"""Plot the window selection and diagnostics for the five-window analysis."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_HERE = Path(__file__).resolve().parent
_PLOTS_DIR = _HERE / "plots"
for _path in (_HERE, _PLOTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import A_basic_sources as settings

# =============================================================================
# User configuration: active experiment and output paths are in A_basic_sources.py.
# =============================================================================
PLOT_MODULES = (
    "A_1_plot_nino34_window_selection",
    "A_2_plot_NOAA_HadISST_nino34",
    "B_plot_lead_correlation",
    "C_plot_month_lead_correlation",
    "C_plot_three_month_target_season_correlation",
    "D_plot_enso_phase_mean_bias",
    "E_plot_nino34_std_seasonality",
    "F_plot_window_comparison",
    "G_plot_annual_contribution_heatmap",
    "H_plot_enso_classification_metrics",
    "J_plot_ohc_data_consistency",
    "K_plot_enso_category_support",
)
DETRENDING_DIAGNOSTICS = (
    "I_2_plot_nino34_variant_time_series",
    "I_3_plot_target_month_correlation_and_std",
)
OPTIONAL_HADISST_COMPARISON = ("I_1_plot_NOAA_HadISST_20CMIP6_skill_gain",)
CONTINUE_AFTER_FAILURE = True


def main():
    """Run the configured plots using the observations and window-specific results."""
    settings.validate_configuration()
    settings.validate_pickle_source_dirs(settings.get_dl_sources())

    records = []
    modules = list(PLOT_MODULES)
    if settings.USE_DETRENDED_TARGETS:
        modules += list(DETRENDING_DIAGNOSTICS)
    modules += list(OPTIONAL_HADISST_COMPARISON)
    for module_name in modules:
        print(f"\nPlotting: {module_name}", flush=True)
        try:
            # Rebind source settings if this entry point is used interactively.
            module = (importlib.reload(sys.modules[module_name]) if module_name in sys.modules
                      else importlib.import_module(module_name))
            module.main()
        except Exception as error:
            records.append({"module": module_name, "status": "failed",
                            "error": f"{type(error).__name__}: {error}"})
            traceback.print_exc()
            if not CONTINUE_AFTER_FAILURE:
                break
        else:
            records.append({"module": module_name, "status": "passed", "error": ""})
        finally:
            plt.close("all")
    summary = pd.DataFrame(records)
    print("\nWindow-specific plotting summary:")
    print(summary.to_string(index=False))
    if summary.status.ne("passed").any():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
