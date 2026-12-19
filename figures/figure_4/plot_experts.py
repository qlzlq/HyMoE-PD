# -*- coding: utf-8 -*-
"""
科研写作图：新安江 / HBV 汛期与非汛期专家模型 日流量模拟结果对比（组合大图 5行×2列）
================================================================
数据源 : ExpertsResult.xlsx
  - "experts"     表 : 逐日 观测流量 + 4 个专家模型的模拟流量 (2017-01-01 ~ 2021-12-31)
  - "metricesVal" 表 : 验证期评价指标 (KGE / RMSE 等)
产出   : 单张组合 PNG（五行两列）：
        第1~4行 = (a)(b)(c)(d) 四张专家时序图（各跨两列）
        第5行   = (e) 验证期散点图（每个专家各一条同色线性趋势线） | (f) 验证期评价指标柱状图
口径   :
  - training period : 2017-01-01 ~ 2019-12-31 ; validation period : 2020-01-01 ~ 2021-12-31
  - 汛期   : 每年 4月15日 ~ 10月15日 (含两端)，其余为非汛期
  - 模型列开头的 10 天模拟值为 0 (模型预热期)，绘图时置为 NaN 以免误导
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ================= 全局绘图样式（字体大小等相关参数，置于代码开头） =================
plt.rcParams.update({
    "font.family": "Times New Roman",
    "axes.unicode_minus": False,
    "font.size": 13,            # 全局正文字号
    "axes.labelsize": 14,       # 坐标轴标签字号
    "axes.titlesize": 15,       # 标题字号（本图不使用图内标题）
    "legend.fontsize": 12,      # 图例字号
    "xtick.labelsize": 12,      # x 轴刻度字号
    "ytick.labelsize": 12,      # y 轴刻度字号
    "axes.linewidth": 0.8,      # 坐标轴线宽
    "savefig.dpi": 300,         # 输出分辨率
})

# ================= 可调参数 =================
DATA_PATH = "figure_4/ExpertsResult.xlsx"
OUT_DIR   = "figure_4"
CALIB_END = "2019-12-31"   # training period last day (validation starts the next day)
FLOOD_S   = (4, 15)        # 汛期开始（月, 日）
FLOOD_E   = (10, 15)       # 汛期结束（月, 日）

# (column name, English label, legend letter, color)
EXPERTS = [
    ("XajFlood",    "Xin'anjiang Flood Expert",     "a", "#1f77b4"),
    ("XajNonFlood", "Xin'anjiang Non-flood Expert", "b", "#ff7f0e"),
    ("HbvFlood",    "HBV Flood Expert",             "c", "#2ca02c"),
    ("HbvNonFlood", "HBV Non-flood Expert",         "d", "#d62728"),
]
OBS_COLOR, OBS_LABEL = "black", "Observed Discharge"
SIM_LABEL            = "Simulated Discharge"
FLOOD_COLOR          = "skyblue"   # flood-season background
METRIC_PERIODS = {
    # 优化参数评价指标的计算时间段：flood 模型用汛期数据，non-flood 模型只用非汛期数据
    "XajFlood": "metrics: flood season (Apr 15-Oct 15) only",
    "XajNonFlood": "metrics: non-flood season only",
    "HbvFlood": "metrics: flood season (Apr 15-Oct 15) only",
    "HbvNonFlood": "metrics: non-flood season only",
}

# ================= 读取数据 =================
df = pd.read_excel(DATA_PATH, sheet_name="experts")
df["Date"] = pd.to_datetime(df["Date"])
# 模型预热期 (2017-01-01~10) 模拟值为 0，置空避免在图上出现假性骤降
for col, _, _, _ in EXPERTS:
    df[col] = df[col].mask(df[col] == 0)

m = df["Date"].dt
flood_mask = ((m.month == FLOOD_S[0]) & (m.day >= FLOOD_S[1])) | \
             ((m.month >  FLOOD_S[0]) & (m.month <  FLOOD_E[0])) | \
             ((m.month == FLOOD_E[0]) & (m.day <= FLOOD_E[1]))
calib_mask = df["Date"] <= pd.Timestamp(CALIB_END)
valid_mask = ~calib_mask

# 时序图 x 轴使用“日期在序列中的索引”为坐标（规避日期→matplotlib数值转换的时区偏移问题），
# 再在每年 1 月 1 日处手动放置年份刻度
x = np.arange(len(df))
year_starts = df.index[(m.month == 1) & (m.day == 1)].to_numpy()   # 每年 1月1日 的索引
year_labels = [df["Date"].iloc[i].year for i in year_starts]
split_idx   = int(np.argmax(~calib_mask.to_numpy()))               # 验证期首日索引 (=1095)

# ================= a~d 时序图 =================
def draw_timeseries(ax, letter, col, name, color, show_x=True):
    years = np.unique(df["Date"].dt.year)

    # 汛期底色 + 汛期/非汛期边界虚线（每年 4/15、10/15）
    for y in years:
        s_idx = df.index[(m.year == y) & (m.month == FLOOD_S[0]) & (m.day == FLOOD_S[1])][0]
        e_idx = df.index[(m.year == y) & (m.month == FLOOD_E[0]) & (m.day == FLOOD_E[1])][0]
        ax.axvspan(s_idx, e_idx + 1, color=FLOOD_COLOR, alpha=0.18, zorder=0)  # 含 10/15 全天
        ax.axvline(s_idx, ls=":", lw=0.7, color="0.45", zorder=1)
        ax.axvline(e_idx, ls=":", lw=0.7, color="0.45", zorder=1)

    # training / validation split: 2019-12-31 ends training, 2020-01-01 starts validation
    # 标注放在面板内部 y=0.78（位于顶部模型名标注与图例下方），带白色半透明底，既在图内又不被遮挡
    ax.axvline(split_idx, ls="--", lw=1.2, color="0.15", zorder=2)
    ax.text((0 + split_idx) / 2, 0.78, "Training Period", transform=ax.get_xaxis_transform(),
        ha="center", va="center", fontsize=12, color="0.15",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=3))
    ax.text((split_idx + len(df) - 1) / 2, 0.78, "Validation Period", transform=ax.get_xaxis_transform(),
        ha="center", va="center", fontsize=12, color="0.15",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=3))

    obs = ax.plot(x, df["Observed"], color=OBS_COLOR, lw=0.7,
                  alpha=0.95, label=OBS_LABEL, zorder=4)
    sim = ax.plot(x, df[col], color=color, lw=0.8, label=SIM_LABEL, zorder=3)
    flood_patch = Patch(facecolor=FLOOD_COLOR, alpha=0.45, label="Flood Season (Apr 15-Oct 15)")

    ax.set_xlim(-10, len(df) + 5)
    ax.set_xticks(year_starts)
    ax.set_xticklabels(year_labels)
    ax.set_ylabel("Discharge (m³/s)")
    if show_x:
        ax.set_xlabel("Date(year)", labelpad=9)
    else:
        ax.tick_params(axis="x", labelbottom=False)
    ax.grid(axis="y", ls=":", alpha=0.35, zorder=0)
    ax.legend(handles=[obs[0], sim[0], flood_patch], loc="upper right",
              framealpha=0.9, ncol=3)
    ax.text(0.006, 0.97, f"({letter}) {name} [{METRIC_PERIODS[col]}]",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=13, fontweight="bold")

# ================= e 验证期散点图（每个专家各一条线性趋势线） =================
def draw_scatter(ax, letter):
    sel = valid_mask & flood_mask          # 验证期 4/15–10/15
    lim = 0.0
    data = []
    for col, name, _, color in EXPERTS:
        xv = df.loc[sel, "Observed"]
        yv = df.loc[sel, col]
        ok = xv.notna() & yv.notna()
        xv, yv = xv[ok], yv[ok]
        data.append((xv, yv, name, color))
        lim = max(lim, xv.max(), yv.max())
    lim = np.ceil(lim / 100) * 100

    handles, trend_eqs = [], []
    for xv, yv, name, color in data:
        r2 = 1 - np.sum((yv - xv) ** 2) / np.sum((xv - xv.mean()) ** 2)
        r = np.sqrt(r2)                     # 相关系数 r（趋势线斜率均为正，取正根）
        ax.scatter(xv, yv, s=12, c=color, alpha=0.55, edgecolors="none", zorder=3)
        # 每个专家自己的线性趋势线（与散点同色）
        slope, intercept = np.polyfit(xv, yv, 1)
        trend_eqs.append((name, slope, intercept, color, r))
        ax.plot([0, lim], [intercept, slope * lim + intercept], color=color,
                lw=1.2, zorder=2.5)
        # 图例句柄：圆点=散点，横线=该专家趋势线
        handles.append(Line2D([0], [0], marker="o", linestyle="-", color=color,
                              markerfacecolor=color, markersize=5, lw=1.2,
                              label=f"{name} (r={r:.3f})"))

    ax.plot([0, lim], [0, lim], "k--", lw=1.0, label="1:1", zorder=2)
    handles.append(Line2D([0], [0], color="k", ls="--", lw=1.0, label="1:1"))

    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Observed Discharge (m³/s)")
    ax.set_ylabel("Simulated Discharge (m³/s)")
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.90),
              framealpha=0.9, fontsize=8.5, markerscale=1.5)
    ax.grid(ls=":", alpha=0.35)
    ax.text(0.006, 0.97, f"({letter})", transform=ax.transAxes, ha="left", va="top",
            fontsize=13, fontweight="bold")
    return trend_eqs

# ================= f 评价指标双轴柱状图 =================
def draw_metrics(ax1, letter):
    mv = pd.read_excel(DATA_PATH, sheet_name="metricesVal").set_index("Unnamed: 0")
    kge  = mv.loc["KGE"]                    # 左轴, 无量纲
    rmse = mv.loc["RMSE"]                   # 右轴, m³/s

    xpos = np.arange(len(kge))
    w = 0.36
    b1 = ax1.bar(xpos - w / 2, kge.values, w, color="#2E86AB",
                 label="KGE", zorder=3)
    ax1.set_ylabel("KGE (-)")
    ax1.set_ylim(0, 1.15)
    ax1.set_xticks(xpos)
    ax1.set_xticklabels([n for _, n, _, _ in EXPERTS], fontsize=10.5)  # 不旋转，水平横排
    ax1.set_xlabel("Experts", labelpad=9)
    for i, v in enumerate(kge.values):
        ax1.text(xpos[i] - w / 2, v + 0.02, f"{v:.3f}",
                 ha="center", fontsize=12, color="#2E86AB")

    ax2 = ax1.twinx()
    b2 = ax2.bar(xpos + w / 2, rmse.values, w, color="#E67E22",
                 label="RMSE", zorder=3)
    ax2.set_ylabel("RMSE(m3/s)", labelpad=6)
    ax2.set_ylim(0, 300)
    for i, v in enumerate(rmse.values):
        ax2.text(xpos[i] + w / 2, v + 6, f"{v:.1f}",
                 ha="center", fontsize=12, color="#E67E22")

    ax1.legend([b1, b2], ["KGE", "RMSE"], loc="upper right", framealpha=0.9)
    ax1.grid(axis="y", ls=":", alpha=0.35)
    ax1.text(0.006, 0.97, f"({letter})", transform=ax1.transAxes, ha="left", va="top",
             fontsize=15, fontweight="bold")

# ================= 五行两列组合排版 =================
# 第 1~4 行 (a~d)：gs 保持 hspace=0.12，行高 ≈2.41 in（与原图一致）；
# 第 5 行 (e/f) 用独立的 gs5 放置在下方，top=0.26 在 d 图横轴标签 "date(year)" 之下
# 留出可见空间；gs5 右缘 0.955（比外网格 0.975 更靠内），给 f 图右轴标签 "RMSE(m3/s)"
# 留出空间；e 图通过 set_aspect("equal", adjustable="box") 保持 1:1 方形。
fig = plt.figure(figsize=(14.0, 15.7))
gs = fig.add_gridspec(4, 1,
                      hspace=0.12,
                      top=0.975, bottom=0.30,
                      left=0.085, right=0.975)
gs5 = fig.add_gridspec(1, 2,
                       top=0.26, bottom=0.09,
                       left=0.085, right=0.955,
                       width_ratios=[1.0, 2.0], wspace=0.12)

# 第 1~4 行：a~d 时序图（各占整行）；前 3 行隐藏 x 轴标签避免重复
for i, (col, name, letter, color) in enumerate(EXPERTS):
    ax = fig.add_subplot(gs[i])
    draw_timeseries(ax, letter, col, name, color, show_x=(i == 3))

# 第 5 行：e 散点图（窄列）| f 柱状图（宽列），e 列宽度按方形配比、减少空白
axe = fig.add_subplot(gs5[0, 0])
trend_eqs = draw_scatter(axe, "e")
axf = fig.add_subplot(gs5[0, 1])
draw_metrics(axf, "f")

out_path = f"{OUT_DIR}/fig_combined_5x2.png"
fig.savefig(out_path)
plt.close(fig)

# ================= 核对信息 =================
print(f"时间范围: {df['Date'].min().date()} ~ {df['Date'].max().date()}, 共 {len(df)} 天")
print(f"Training period: {calib_mask.sum()} 天 | Validation period: {valid_mask.sum()} 天")
print(f"验证期汛期(4/15–10/15): {flood_mask.sum()} 天/年 × 2 年 = {(valid_mask & flood_mask).sum()} 天")
print("各专家验证期汛期散点点数:")
for col, _, _, _ in EXPERTS:
    s = df.loc[valid_mask & flood_mask, [col]]
    n = s[col].notna().sum()
    print(f"  {col}: {n}")
print(f"e 图各专家线性趋势线及相关系数:")
for name, s, b, _, r in trend_eqs:
    print(f"  {name}: y = {s:.3f}x + {b:.2f}, r = {r:.3f}")
print("验证期指标 (metricesVal):")
mv = pd.read_excel(DATA_PATH, sheet_name="metricesVal").set_index("Unnamed: 0")
print(mv.loc[["KGE", "RMSE"]].to_string())
print("组合图已生成 ->", out_path)
#（注：内容由AI生成）
