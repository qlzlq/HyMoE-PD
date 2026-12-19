# -*- coding: utf-8 -*-
"""
梯度(ΔQ)指标统计
================================================================
数据源 : ExpertsResult.xlsx 的 "experts" 表 (2017-01-01 ~ 2021-12-31 逐日流量)
口径   :
  - 梯度 ΔQ(t) = Q(t) - Q(t-1)，逐日变化
  - 模型列预热期 0 值置空（与绘图脚本一致），diff 后首点为 NaN
  - DIC  = 模拟与观测梯度符号相反的时间点数（sim>0&obs<0 或 sim<0&obs>0）
  - DIR  = DIC / 总梯度区间数（总天数 - 1 = 1825）
  - MGM / MaxGM / MinGM 分模拟/观测报告，基于全部非 NaN 梯度绝对值
"""
import numpy as np
import pandas as pd

DATA_PATH = "figure_5/ExpertsResult.xlsx"
df = pd.read_excel(DATA_PATH, sheet_name="experts")
df["Date"] = pd.to_datetime(df["Date"])

EXPERTS = [
    ("XajFlood",    "Xin'anjiang Flood Expert"),
    ("XajNonFlood", "Xin'anjiang Non-flood Expert"),
    ("HbvFlood",    "HBV Flood Expert"),
    ("HbvNonFlood", "HBV Non-flood Expert"),
]

for col, _ in EXPERTS:
    df[col] = df[col].mask(df[col] == 0)          # 预热期 0 值置空

dQ_obs = df["Observed"].diff()
total_grad = len(df) - 1                          # 总梯度区间数（首点 NaN）

rows = []
for col, name in EXPERTS:
    s = dQ_sim = df[col].diff()
    both = dQ_obs.notna() & s.notna()
    sign_opp = ((dQ_obs[both] > 0) & (s[both] < 0)) | ((dQ_obs[both] < 0) & (s[both] > 0))
    dic = int(sign_opp.sum())
    rows.append({
        "Expert": name,
        "DIC": dic,
        "DIR": dic / total_grad,
        "MGM_obs": np.nanmean(dQ_obs.abs()),
        "MGM_sim": np.nanmean(s.abs()),
        "MaxGM_obs": np.nanmax(dQ_obs.abs()),
        "MaxGM_sim": np.nanmax(s.abs()),
        "MinGM_obs": np.nanmin(dQ_obs.abs()),
        "MinGM_sim": np.nanmin(s.abs()),
        "valid_obs": int(dQ_obs.notna().sum()),
        "valid_sim": int(s.notna().sum()),
    })

res = pd.DataFrame(rows)
print(f"总时段: {len(df)} 天 -> 梯度区间数 {total_grad}")
print(f"观测有效梯度点数: {int(dQ_obs.notna().sum())}")
print()
print("=== 方向类指标 ===")
print(res[["Expert", "DIC", "DIR"]].to_string(index=False, float_format=lambda v: f"{v:.6f}"))
print()
print("=== 幅度类指标（分模拟/观测） ===")
print(res[["Expert", "MGM_obs", "MGM_sim", "MaxGM_obs", "MaxGM_sim", "MinGM_obs", "MinGM_sim"]]
      .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print()
print("=== 有效点数核对 ===")
print(res[["Expert", "valid_obs", "valid_sim"]].to_string(index=False))

out = DATA_PATH.replace(".xlsx", "_gradient_metrics.csv")
res.to_csv(out, index=False)
print()
print("已保存 ->", out)
