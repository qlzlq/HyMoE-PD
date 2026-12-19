# -*- coding: utf-8 -*-
"""
科研写作图（第 5 组 v3）：专家权重 云雨图(1:1) + 权重与输入自变量关系热力图（合并单图）
====================================================================
数据源 :
  top2_fold1_test.csv ~ top2_fold4_test.csv
                         —— top2 策略四折测试期 2021 年权重 (每折 361 天)
  MOEData.xlsx (training 表) —— 2021 年逐日 降雨(Precip)、温度(Temp)、蒸发量(ET0)、
                                4 个物理模型输出(Hbv410x-0/1, Xaj410x-2/3)、观测流量(FlowObs)
产出   :
  fig_combined_raincloud_heatmap.png
    左图 (a) 4 个专家权重的云雨图 (半小提琴 + 箱线 + 散点雨), 面板比例 1:1
    右图 (b) 权重与输入自变量（降雨、温度、蒸发量、4 个物理模型输出、观测流量）
            相关系数热力图
    两图等高对齐, 无图名
说明   : "权重" = 各专家每日的归一化权重 (当日 4 个权重之和 = 1)
         物理模型输出 = 4 个专家 (HBV/新安江 × 汛期/非汛期) 的逐日预测流量
         ET0 = 参考作物蒸散发 (蒸发量)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import gaussian_kde

# ================= 可调参数 =================, 2, 3, 4
TOP_K      = 2
FOLDS      = (1, 2, 3, 4)
CSV_PATHS  = [f"figure_9/top{TOP_K}_fold{fold}_test.csv" for fold in FOLDS]
# CSV_PATHS  = [f"figure_9/top{TOP_K}_fold{3}_test.csv"]
MOEDATA_PATH = "figure_9/MOEData.xlsx"
OUT_DIR    = "figure_9"
DPI        = 300

EXPERT_KEYS = ["Xaj410fx-3", "Xaj410x-2", "Hbv410fx-1", "Hbv410x-0"]
EXPERT_NAMES = {"Hbv410x-0": "HBV non-flood",
                "Hbv410fx-1": "HBV flood",
                "Xaj410x-2": "XAJ non-flood",
                "Xaj410fx-3": "XAJ flood"}
EXPERT_COLORS = {"Hbv410x-0": "#1f77b4", "Hbv410fx-1": "#ff7f0e",
                 "Xaj410x-2": "#2ca02c", "Xaj410fx-3": "#d62728"}
WGT_COLS  = [f"{k}_weight" for k in EXPERT_KEYS]
PRED_COLS = [f"{k}_prediction" for k in EXPERT_KEYS]

plt.rcParams.update({
    "font.family": "Times New Roman",
    "axes.unicode_minus": False,
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "savefig.dpi": DPI,
})

# ================= 读取与合并数据 =================
fold_dfs = [pd.read_csv(path) for path in CSV_PATHS]
for fold, fold_df in zip(FOLDS, fold_dfs):
    assert fold_df["fold"].nunique() == 1 and int(fold_df["fold"].iloc[0]) == fold
    assert (fold_df["split"] == "test").all() and len(fold_df) == 361

# 四折使用相同的测试日期和专家预测，只将每日权重取四折均值。
df = fold_dfs[0].copy()
df["forecast_time"] = pd.to_datetime(df["forecast_time"])
for fold_df in fold_dfs[1:]:
    assert np.array_equal(
        df["forecast_time"].to_numpy(),
        pd.to_datetime(fold_df["forecast_time"]).to_numpy(),
    ), "四折 forecast_time 不一致"
    assert np.allclose(
        df[PRED_COLS].to_numpy(),
        fold_df[PRED_COLS].to_numpy(),
    ), "四折专家预测不一致"
    assert np.allclose(
        df["observed_flow"].to_numpy(),
        fold_df["observed_flow"].to_numpy(),
    ), "四折观测流量不一致"

df[WGT_COLS] = sum(fold_df[WGT_COLS] for fold_df in fold_dfs) / len(fold_dfs)
df["date"] = df["forecast_time"].dt.strftime("%Y-%m-%d")

moe = pd.read_excel(MOEDATA_PATH, sheet_name="training")
moe["Date"] = pd.to_datetime(moe["Date"])
moe["date"] = moe["Date"].dt.strftime("%Y-%m-%d")
moe_cols = ["date", "Precip", "Temp", "ET0"] + EXPERT_KEYS + ["FlowObs"]
df = df.merge(moe[moe_cols], on="date", how="inner", validate="one_to_one")
assert len(df) == 361, f"合并后应为 361 行, 实际 {len(df)}"

# 数值对齐校验: 专家输出/观测流量 与 CSV 预测列一致
for a, b in zip(EXPERT_KEYS, PRED_COLS):
    assert np.abs(df[a] - df[b]).max() < 0.01, f"{a} 与 CSV 不一致"
assert np.abs(df["FlowObs"] - df["observed_flow"]).max() < 0.01, "观测流量不一致"

W = df[WGT_COLS].to_numpy()                 # (361, 4) 每日权重
names = [EXPERT_NAMES[k] for k in EXPERT_KEYS]
colors = [EXPERT_COLORS[k] for k in EXPERT_KEYS]

# 输入自变量 (降雨、温度、蒸发量、4 物理模型输出、观测流量)
INPUT_COLS = ["Precip", "Temp", "ET0"] + EXPERT_KEYS + ["FlowObs"]
INPUT_NAMES = ["Precipitation", "Temperature", "Evaporation"] + names + ["Observed Discharge"]

# 热力图纵坐标标注: Expert1~Expert4 Weight（按 EXPERT_KEYS 顺序）
EXPERT_WGT_LABELS = [f"Expert{i + 1} Weight" for i in range(4)]

# ================= (a) 专家权重云雨图 (1:1) =================
def plot_raincloud(ax):
    pos = np.arange(1, 5)
    for i, k in enumerate(EXPERT_KEYS):
        w = W[:, i]
        # 1) 半小提琴（右侧, 分布形状）
        try:
            kde = gaussian_kde(w)
            grid = np.linspace(w.min(), w.max(), 300)
            dens = kde(grid)
            dens = dens / dens.max() * 0.30          # 缩放到槽位内
            ax.fill_betweenx(grid, pos[i] + 0.10, pos[i] + 0.10 + dens,
                             color=colors[i], alpha=0.40, zorder=2)
        except Exception:
            pass
        # 2) 箱线图（中部）
        ax.boxplot([w], positions=[pos[i]], widths=0.18, patch_artist=True,
                   boxprops=dict(facecolor=colors[i], alpha=0.75,
                                 edgecolor="black", lw=0.8),
                   medianprops=dict(color="black", lw=1.2),
                   whiskerprops=dict(color="0.2", lw=0.8),
                   capprops=dict(color="0.2", lw=0.8),
                   flierprops=dict(marker=".", markersize=2, alpha=0.3,
                                   markerfacecolor=colors[i],
                                   markeredgecolor=colors[i]))
        # 3) 散点雨（左侧抖动）
        jit = pos[i] - 0.10 - np.random.default_rng(i).uniform(0, 0.30, len(w))
        ax.scatter(jit, w, s=4, alpha=0.22, color=colors[i], zorder=1,
                   edgecolors="none")
    ax.set_xticks(pos)
    ax.set_xticklabels(names, rotation=45, ha="right")   # 专家名斜着放
    ax.set_xlim(0.3, 4.9)
    # y 轴跨度：数据驱动，完整显示全部权重分布（小提琴/箱线/散点雨不被裁切）
    wmin, wmax = float(W.min()), float(W.max())
    pad = (wmax - wmin) * 0.08
    ax.set_ylim(wmin - pad, wmax + pad)
    ax.set_ylabel("Weight")
    # 编号标注：图内左上角（白底防遮挡）
    ax.text(0.03, 0.95, "(a)", transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="top", ha="left",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.set_box_aspect(1)                              # 面板比例 1:1

# ================= (b) 权重与输入自变量关系热力图（标注逆时针旋转 90°） =================
def plot_heatmap(ax):
    corr = df[WGT_COLS + INPUT_COLS].corr().loc[WGT_COLS, INPUT_COLS].to_numpy()
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(INPUT_COLS)))
    ax.set_xticklabels(INPUT_NAMES, rotation=45, ha="right")   # x 轴标注斜着放
    ax.set_yticks(range(4))
    ax.set_yticklabels([])                                     # 隐藏默认刻度标签
    from matplotlib.transforms import blended_transform_factory
    tr_y = blended_transform_factory(ax.transAxes, ax.transData)
    for i, lab in enumerate(EXPERT_WGT_LABELS):                # 手动斜放标签：紧贴轴外左侧, 45° 逆时针倾斜, 锚点=行中心（12pt 避免遮挡）
        ax.text(-0.02, i, lab, rotation=45, ha="right", va="center",
                transform=tr_y, fontsize=12)
    for i in range(4):
        for j in range(len(INPUT_COLS)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                    fontsize=13,
                    color="white" if abs(corr[i, j]) > 0.55 else "black")
    # 编号 (b)：图内左上角，与 (a) 同一位置对齐（白底防遮挡）
    ax.text(0.03, 0.95, "(b)", transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="top", ha="left",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="3.5%", pad=0.10)
    fig.colorbar(im, cax=cax, label="Pearson Correlation Coefficient")

# ================= 生成合并图（两图等高对齐, 无图名） =================
# 行高 = 0.77 * 图高; 左面板方形边长 = 左轴宽 ≈ 0.2135 * 图宽(18.5) ≈ 3.95 in
# 令 0.77 * 图高 = 3.95 -> 图高 ≈ 5.13 in, 两轴盒即等高对齐
fig = plt.figure(figsize=(18.5, 5.13))
gs = GridSpec(1, 2, width_ratios=[1.2, 2.3], wspace=0.15)   # 两图间距容纳斜放左纵坐标标签
axa = fig.add_subplot(gs[0])
axb = fig.add_subplot(gs[1])
plot_raincloud(axa)
plot_heatmap(axb)

# 对齐校验: 两轴盒顶/底边应一致
fig.canvas.draw()
pa, pb = axa.get_position(), axb.get_position()
assert abs(pa.y0 - pb.y0) < 1e-4 and abs(pa.y1 - pb.y1) < 1e-4, \
    f"两图未对齐: left y=({pa.y0:.4f},{pa.y1:.4f}) right y=({pb.y0:.4f},{pb.y1:.4f})"
print(f"对齐校验通过: 左/右面板 y=({pa.y0:.4f},{pa.y1:.4f}), "
      f"左面板宽x高 = {pa.width:.4f}x{pa.height:.4f} (图宽比例)")

fig.savefig(f"{OUT_DIR}/fig_combined_raincloud_heatmap.png",
            bbox_inches="tight")
plt.close(fig)

# ================= 核对信息 =================
print("=== 合并后行数 ===")
print(len(df))
print()
print("=== 各专家权重统计 (测试期 361 天) ===")
wdf = pd.DataFrame(W, columns=names)
print(wdf.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(4).to_string())
print()
print("=== 输入自变量统计 ===")
print(df[INPUT_COLS].describe().T[["mean", "std", "min", "max"]].round(3).to_string())
print()
print("=== 权重-输入自变量相关系数矩阵 ===")
corr_chk = df[WGT_COLS + INPUT_COLS].corr().loc[WGT_COLS, INPUT_COLS].to_numpy()
print(pd.DataFrame(corr_chk, index=names, columns=INPUT_NAMES).round(3).to_string())
print()
print("合并图已生成 ->", f"{OUT_DIR}/fig_combined_raincloud_heatmap.png")
#（注：内容由AI生成）
