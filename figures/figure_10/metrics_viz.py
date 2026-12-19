from __future__ import annotations

from typing import Iterable

import matplotlib as mpl
import numpy as np
import pandas as pd


mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman"],
        "axes.unicode_minus": False,
        # Larger default font sizes for clearer figures
        "font.size": 14,
        "axes.titlesize": 18,
        "axes.labelsize": 14,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 13,
        "legend.title_fontsize": 14,
    }
)


METRIC_PALETTE = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#76B7B2", "#EDC948"]
METRIC_THEORETICAL_BOUNDS = {
    "R": (0, 1.0, True),
    "NSE": (0, 1.0, True),
    "KGE": (0, 1.0, True),
    "RMSE": (0.0, None, False),
    "MAE": (0.0, None, False),
    "MAPE": (0.0, None, False),
}


def normalize_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Scale each metric to 0-1 for consistent radial rendering."""
    normalized = frame.copy()
    for metric in [column for column in frame.columns if column != "Model"]:
        values = normalized[metric].astype(float)
        if values.dropna().empty:
            normalized[metric] = 0.0
            continue

        theoretical_min, theoretical_max, higher_is_better = METRIC_THEORETICAL_BOUNDS.get(
            metric,
            (None, None, True),
        )
        metric_min = values.min(skipna=True) if theoretical_min is None else theoretical_min
        metric_max = values.max(skipna=True) if theoretical_max is None else theoretical_max

        if pd.isna(metric_min) or pd.isna(metric_max) or np.isclose(metric_min, metric_max):
            normalized[metric] = 1.0
        else:
            scaled = (values - metric_min) / (metric_max - metric_min)
            if not higher_is_better:
                scaled = 1.0 - scaled
            normalized[metric] = scaled.clip(0.0, 1.0)
    return normalized


def build_color_list(count: int) -> Iterable[str]:
    for index in range(count):
        yield METRIC_PALETTE[index % len(METRIC_PALETTE)]
