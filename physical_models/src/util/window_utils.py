from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .metrics import CalculateIndex


def _as_datetime_array(time_values) -> pd.DatetimeIndex:
    return pd.to_datetime(np.asarray(time_values).reshape(-1), errors="coerce")


def slice_window_series(
    time_values,
    observed,
    simulated,
    start_date: str,
    end_date: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dates = _as_datetime_array(time_values)
    observed_np = np.asarray(observed, dtype=float).reshape(-1)
    simulated_np = np.asarray(simulated, dtype=float).reshape(-1)

    start = pd.to_datetime(start_date, format="%Y%m%d")
    end = pd.to_datetime(end_date, format="%Y%m%d")
    mask = (dates >= start) & (dates <= end)
    return np.asarray(dates[mask].strftime("%Y-%m-%d")), observed_np[mask], simulated_np[mask]


def concat_window_series(
    time_values,
    observed,
    simulated,
    windows: Sequence[Tuple[str, str]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    time_chunks: List[np.ndarray] = []
    obs_chunks: List[np.ndarray] = []
    sim_chunks: List[np.ndarray] = []

    for start_date, end_date in windows:
        window_time, window_obs, window_sim = slice_window_series(
            time_values,
            observed,
            simulated,
            start_date,
            end_date,
        )
        if window_obs.size == 0:
            continue
        time_chunks.append(np.asarray(window_time))
        obs_chunks.append(np.asarray(window_obs, dtype=float))
        sim_chunks.append(np.asarray(window_sim, dtype=float))

    if not obs_chunks:
        empty_time = np.asarray([], dtype=str)
        empty_values = np.asarray([], dtype=float)
        return empty_time, empty_values, empty_values

    return (
        np.concatenate(time_chunks),
        np.concatenate(obs_chunks),
        np.concatenate(sim_chunks),
    )


def window_metrics(
    time_values,
    observed,
    simulated,
    windows: Sequence[Tuple[str, str]],
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for idx, (start_date, end_date) in enumerate(windows, start=1):
        _, window_obs, window_sim = slice_window_series(
            time_values,
            observed,
            simulated,
            start_date,
            end_date,
        )
        metrics = CalculateIndex(window_obs, window_sim)
        rows.append(
            {
                "window": idx,
                "start_date": start_date,
                "end_date": end_date,
                **{key: float(value) for key, value in metrics.items()},
            }
        )
    return rows


def concatenated_metrics(
    time_values,
    observed,
    simulated,
    windows: Sequence[Tuple[str, str]],
) -> Dict[str, float]:
    _, concat_obs, concat_sim = concat_window_series(time_values, observed, simulated, windows)
    return {key: float(value) for key, value in CalculateIndex(concat_obs, concat_sim).items()}