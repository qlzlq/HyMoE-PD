#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""使用 Hargreaves 方程计算每日 ET0（mm/day）。

ET0 = 0.0023 × Ra × (Tmean + 17.8) × sqrt(Tmax − Tmin)
其中 Ra（MJ/m²/day）按 FAO-56 公式，依赖纬度与年内序号。

输入文件默认列名：date、temp、tempM、tempN。
"""

import argparse
import math
import os

import pandas as pd

PI = math.pi
GSC = 0.0820  # MJ m^-2 min^-1 太阳常数


def ra_MJ_m2_day(latitude_deg: float, doy: int) -> float:
    """地外辐射 Ra（MJ/m²/day），FAO-56 公式。"""
    phi = latitude_deg * PI / 180.0
    dr = 1.0 + 0.033 * math.cos(2.0 * PI * doy / 365.0)
    delta = 0.409 * math.sin(2.0 * PI * doy / 365.0 - 1.39)
    cos_omega = -math.tan(phi) * math.tan(delta)
    cos_omega = min(1.0, max(-1.0, cos_omega))
    omega_s = math.acos(cos_omega)
    return 0.408 * (24.0 * 60.0 / PI) * GSC * dr * (
        omega_s * math.sin(phi) * math.sin(delta)
        + math.cos(phi) * math.cos(delta) * math.sin(omega_s)
    )


def et0_hargreaves(tmean: float, tmax: float, tmin: float, ra: float) -> float:
    """Hargreaves ET0（mm/day）。简洁实现，日较差为负则按 0 处理。"""
    td = max(tmax - tmin, 0.0)
    return 0.0023 * ra * (tmean + 17.8) * math.sqrt(td)


def compute_et0(df: pd.DataFrame, latitude: float,
                date_col: str = "date", tmean_col: str = "temp",
                tmax_col: str = "tempM", tmin_col: str = "tempN",
                out_col: str = "ET0") -> pd.DataFrame:
    """对 DataFrame 计算 ET0 并返回带有新列的副本。"""
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    doy = d[date_col].dt.dayofyear
    d["_Ra"] = doy.apply(lambda j: ra_MJ_m2_day(latitude, int(j)))
    d[out_col] = [
        et0_hargreaves(tmean, tmax, tmin, ra)
        for tmean, tmax, tmin, ra in zip(d[tmean_col], d[tmax_col], d[tmin_col], d["_Ra"])
    ]
    return d.drop(columns=["_Ra"])


def main():
    parser = argparse.ArgumentParser(description="计算每日 ET0（Hargreaves，FAO-56 Ra）")
    parser.add_argument("--input", default=r"2preprocess.xlsx", help="输入 CSV/Excel 文件路径")
    parser.add_argument("--output", default="et0.csv", help="输出 CSV 文件路径")
    parser.add_argument("--lat", type=float, default=24.8, help="纬度（度）")
    parser.add_argument("--date-col", default="DATE")
    parser.add_argument("--tmean-col", default="temp")
    parser.add_argument("--tmax-col", default="tempM")
    parser.add_argument("--tmin-col", default="tempN")
    parser.add_argument("--out-col", default="ET0")
    args = parser.parse_args()

    ext = os.path.splitext(args.input)[1].lower()
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(args.input,sheet_name='data')
    else:
        df = pd.read_csv(args.input)

    out_df = compute_et0(
        df,
        latitude=args.lat,
        date_col=args.date_col,
        tmean_col=args.tmean_col,
        tmax_col=args.tmax_col,
        tmin_col=args.tmin_col,
        out_col=args.out_col,
    )

    out_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
