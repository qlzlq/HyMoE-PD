#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Preprocess level.xlsx:
- Expect columns: DATE, precip, temp, tempM, tempN, level
- Check date continuity (daily). Reindex to complete daily range.
- Check basic value ranges and summarize.
- Locally linearly interpolate missing numeric values (time-based, inside only).
- Save processed data to 2preprocess.xlsx (sheet 'data') and a summary (sheet 'report').
"""

import os
import pandas as pd


EXPECTED_COLS = ["DATE", "precip", "temp", "tempM", "tempN"]
NUMERIC_COLS = ["precip", "temp", "tempM", "tempN"]


def load_level_excel(path: str = "level.xlsx", sheet: str = "Sheet2") -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet)
    # Keep only expected columns if present
    cols = [c for c in EXPECTED_COLS if c in df.columns]
    df = df[cols]
    # Parse dates and sort
    df["DATE"] = pd.to_datetime(df["DATE"])  # may raise if completely invalid
    df = df.sort_values("DATE")
    return df


def ensure_daily_continuity(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Ensure daily continuity by reindexing to daily date range; report gaps and duplicates."""
    report = {}

    # Duplicates by DATE
    dup_count = df["DATE"].duplicated().sum()
    report["duplicate_dates"] = int(dup_count)
    if dup_count:
        df = df.drop_duplicates(subset=["DATE"], keep="first")

    # Reindex to full daily range
    start, end = df["DATE"].min(), df["DATE"].max()
    full_range = pd.date_range(start, end, freq="D")
    df = df.set_index("DATE").reindex(full_range)
    df.index.name = "DATE"

    # Missing dates count
    missing_dates = df.index[df[NUMERIC_COLS].isna().all(axis=1)]
    report["missing_dates_count"] = int(len(missing_dates))
    return df, report


def basic_range_checks(df: pd.DataFrame) -> dict:
    """Compute simple plausibility checks and return counts of out-of-range."""
    rep = {}
    # precip >= 0 and <= 500 mm/day (very large events treated as suspect)
    if "precip" in df:
        # df["precip"] = df["precip"]
        mask_precip = (df["precip"] < 0.0001) | (df["precip"] > 500)
        rep["precip_out_of_range_count"] = int(mask_precip.sum(skipna=True))
        if mask_precip.any():
            df.loc[mask_precip, "precip"] = 0
    # temps in [-50, 60]
    for c in ["temp", "tempM", "tempN"]:
        if c in df:
            mask = (df[c] < -50) | (df[c] > 60)
            rep[f"{c}_out_of_range_count"] = int(mask.sum(skipna=True))
    # tempM >= tempN violations
    if set(["tempM", "tempN"]).issubset(df.columns):
        mask = (df["tempM"] < df["tempN"]) & df[["tempM", "tempN"]].notna().all(axis=1)
        rep["tempM_lt_tempN_count"] = int(mask.sum())
    # level >= 0 (if negative treated as suspect)
    if "level" in df:
        mask = df["level"] < 0
        rep["level_negative_count"] = int(mask.sum(skipna=True))
    return rep


def interpolate_locally(df: pd.DataFrame) -> pd.DataFrame:
    """Time-based linear interpolation only inside gaps (no extrapolation)."""
    d = df.copy()
    d[NUMERIC_COLS] = d[NUMERIC_COLS].interpolate(method="time", limit_area="inside")
    return d


def save_preprocess_only_values(pre_df: pd.DataFrame, out_path: str = "2preprocess.xlsx") -> None:
    """Save only the processed numeric data (with DATE), no metrics/report sheets."""
    pre_df.reset_index().to_excel(out_path, sheet_name="data", index=False)


def main():
    src = r"data.xlsx"
    sheet='data'
    out = "2preprocess.xlsx"
    df = load_level_excel(src,sheet)
    df_cont, _ = ensure_daily_continuity(df)
    _ = basic_range_checks(df_cont)  # checks performed but not saved
    pre_df = interpolate_locally(df_cont)
    save_preprocess_only_values(pre_df, out)
    print(f"Saved: {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
