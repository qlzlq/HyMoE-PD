# -*- coding: utf-8 -*-
"""
科研写作图（组合统计图 · 四行两列）：每行一个专家
================================================================
数据源 : ExpertsResult.xlsx 的 "experts" 表 (2017-01-01 ~ 2021-12-31 逐日流量)
产出   : fig_stats_4x2.png —— 4 行 × 2 列，每行一个专家：
          左列 (a)(c)(e)(g) = 该专家 Discharge Error（模拟 − 观测）箱型图
                              （汛期 / 非汛期两组）
          右列 (b)(d)(f)(h) = 梯度图：该专家与观测的逐日流量变化
                              ΔQ(t)=Q(t)-Q(t-1) 时序；内嵌 ΔQ 频率分布直方图
口径   :
  - 汛期 = 每年 4/15–10/15；非汛期 = 其余日期
  - 峰值 = 观测流量的严格局部最大值，且大于观测流量 Q3（75% 分位）
修改说明 :
  - 配色：专家线（梯度线）使用 Okabe-Ito 配色板的模型专属原色（饱和、不调浅），
    实线、alpha 0.9、线宽 2.0，与灰色观测线（0.30、线宽 1.4）对比鲜明；
    专家线略粗压在观测线下方，重叠段露出彩边，两线同时可见
  - 梯度图：去掉峰值红点绘制，只保留专家/观测两条时序线，画面更干净
  - 箱型图：只绘制 Discharge Error（模拟 − 观测）箱型图，单轴，不绘制散点、不加图例；
    箱体颜色与同一行梯度图一致（模型专属原色），
    汛期深色（alpha 0.75）/ 非汛期浅色（alpha 0.30）；
    纵坐标范围统一为 -400 ~ 400（四个面板一致）；横坐标名称 Period 只在 g 面板显示；
    模型名称标注在图内左上角（白底防遮挡）
  - 梯度图：左上角只标注面板字母（(b)(d)(f)(h)），不标注模型名称；
    图例只标注模型名称（不加括号内 Mismatch 内容）；
    观测线为浅灰色（0.45），Training/Validation Period 标注在图内 y=0.88
  - 频率图：只截取中间主体区间（5%–95% 分位，FREQ_PCT 可调），
    底色近不透明；宽度约 1.2 英寸、高度约 0.9 英寸（高度压低），
    位置锚定面板右下（0.72, 0.12），按四面板曲线密度统计该区域
    与梯度曲线重叠极少，并避开右上角图例；
    配色与梯度图一致（观测=灰色 0.35、专家=梯度图同调浅色），不再另加图例
  - Training/Validation Period 标注放在图内 y=0.92（面板上部），带白色半透明底
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================= 全局绘图样式（字体大小等相关参数，置于代码开头） =================
plt.rcParams.update({
    "font.family": "Times New Roman",
    "axes.unicode_minus": False,
    "font.size": 12.5,           # 全局正文字号
    "axes.labelsize": 13,        # 坐标轴标签字号
    "axes.titlesize": 14,        # 标题字号
    "legend.fontsize": 11,       # 图例字号
    "xtick.labelsize": 11,       # x 轴刻度字号
    "ytick.labelsize": 11,       # y 轴刻度字号
    "axes.linewidth": 0.8,       # 坐标轴线宽
    "savefig.dpi": 300,          # 输出分辨率
})

# ================= 可调参数 =================
DATA_PATH = "figure_5/ExpertsResult.xlsx"
OUT_DIR   = "figure_5"
FREQ_PCT  = (5, 95)   # 频率图只截取中间主体区间（分位数），去掉极端离群尾段使对比更清晰

# (column name, English label, panel letter, color)
# Okabe-Ito 高对比配色板：色相区分度大且色盲友好，与观测黑色线对比清晰
EXPERTS = [
    ("XajFlood",    "Xin'anjiang Flood Expert",     "a", "#0072B2"),   # deep blue
    ("XajNonFlood", "Xin'anjiang Non-flood Expert", "b", "#D55E00"),   # deep orange
    ("HbvFlood",    "HBV Flood Expert",             "c", "#009E73"),   # deep green
    ("HbvNonFlood", "HBV Non-flood Expert",         "d", "#CC3311"),   # deep red
]

# ================= 读取数据 =================
df = pd.read_excel(DATA_PATH, sheet_name="experts")
df["Date"] = pd.to_datetime(df["Date"])
for col, _, _, _ in EXPERTS:
    df[col] = df[col].mask(df[col] == 0)          # 模型预热期 0 值置空

m = df["Date"].dt
x = np.arange(len(df))
year_starts = df.index[(m.month == 1) & (m.day == 1)].to_numpy()
year_labels = [df["Date"].iloc[i].year for i in year_starts]
split_idx   = int(np.argmax(df["Date"] > pd.Timestamp("2019-12-31")))

# 汛期掩码（每年 4/15–10/15）
in_flood = ((m.month == 4) & (m.day >= 15)) | \
           ((m.month > 4) & (m.month < 10)) | \
           ((m.month == 10) & (m.day <= 15))

# 逐日变化 ΔQ 与趋势符号不一致天数
dQ = df[["Observed"] + [c for c, _, _, _ in EXPERTS]].diff()
dQ_obs = dQ["Observed"]

mismatch = {}
for col, _, _, _ in EXPERTS:
    s = dQ[col]
    both = dQ_obs.notna() & s.notna() & (dQ_obs != 0) & (s != 0)
    mismatch[col] = int(((dQ_obs[both] > 0) != (s[both] > 0)).sum())

# 观测流量峰值：严格局部最大值 且 > 观测流量上四分位数 Q3
obs_flow = df["Observed"].to_numpy()
q3 = np.nanpercentile(obs_flow, 75)
is_peak = (obs_flow[1:-1] > obs_flow[:-2]) & \
          (obs_flow[1:-1] > obs_flow[2:])  & \
          (obs_flow[1:-1] > q3)
peak_idx = np.where(is_peak)[0] + 1

# ================= 左列：Discharge Error 箱型图（汛期 / 非汛期两组，颜色与梯度图对应） =================
def draw_season_boxplot(ax, col, letter, name, color):
    err_flood    = (df.loc[in_flood, col]  - df.loc[in_flood, "Observed"]).dropna().values
    err_nonflood = (df.loc[~in_flood, col] - df.loc[~in_flood, "Observed"]).dropna().values
    bp = ax.boxplot([err_flood, err_nonflood], patch_artist=True, widths=0.42,
                    showfliers=False,              # 不绘制散点（飞点）
                    boxprops=dict(edgecolor="0.2", lw=0.8),
                    medianprops=dict(color="black", lw=1.2),
                    whiskerprops=dict(color="0.4", lw=0.8),
                    capprops=dict(color="0.4", lw=0.8))
    bp["boxes"][0].set_facecolor(color); bp["boxes"][0].set_alpha(0.75)   # 汛期（深）
    bp["boxes"][1].set_facecolor(color); bp["boxes"][1].set_alpha(0.30)   # 非汛期（浅）
    # 纵坐标范围统一为 -400 ~ 400（四个面板一致）
    ax.set_ylim(-400, 400)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Flood Season", "Non-flood Season"], fontsize=12)
    ax.set_xlim(0.5, 2.6)
    ax.set_ylabel("Discharge Error (m³/s)", fontsize=12)
    if letter == "g":                             # 横坐标名称只在 g 面板显示
        ax.set_xlabel("Period", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.grid(axis="y", ls=":", alpha=0.3)

    # 模型名称标注（图内左上角，白底防与箱体/须线重合）
    ax.text(0.03, 0.95, f"({letter}) {name}", transform=ax.transAxes,
            ha="left", va="top", fontsize=13, fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))

# ================= 右列：梯度图（专家 + 观测，内嵌简化频率直方图） =================
def draw_gradient(ax, col, letter, name, color):
    s = dQ[col]
    # 专家线（梯度线）：使用模型专属原色（饱和、与观测灰线对比强烈）、实线
    # 略粗（2.0）压在灰色观测线（1.4）下方，重叠段露出彩边，两线同时可见
    # 图例只标模型名称（不加括号内内容）
    ax.plot(x, s, lw=2.0, color=color, alpha=0.9, ls="-",
            label=name, zorder=5)                                          # expert solid line
    ax.plot(x, dQ_obs, lw=1.4, color="0.45", ls="-",
            label="Observed", zorder=6)                                    # observed light gray solid line

    # training / validation split: 2019-12-31 ends training, 2020-01-01 starts validation
    # 标注放在面板内部 y=0.88（相对原 0.85 上移，且与右上图例保持间距），
    # 带白色半透明底；Training 中心 x=0.36（偏左），Validation x=0.80，
    # 避开左上角字母标注与右上图例
    ax.axvline(split_idx, ls="--", lw=1.0, color="0.3", zorder=2)
    ax.text(0.36, 0.88, "Training Period", transform=ax.transAxes,
        ha="center", va="center", fontsize=10.5, color="0.3",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))
    ax.text(0.80, 0.88, "Validation Period", transform=ax.transAxes,
        ha="center", va="center", fontsize=10.5, color="0.3",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))

    ax.set_xlim(-10, len(df) + 5)
    ax.set_xticks(year_starts)
    ax.set_xticklabels(year_labels, fontsize=10.5)
    ax.set_ylabel("ΔQ (m³/s)", fontsize=12)
    ax.tick_params(labelsize=10.5)
    ax.grid(axis="y", ls=":", alpha=0.3)

    # 图例：专家 + 观测（已去掉 FLV 占位标注与峰值红点）
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles, loc="upper right", fontsize=9.5, ncol=2, framealpha=0.9)

    # 字母标注（图内左上角，只标字母不加模型名，白底防与曲线重合）
    ax.text(0.03, 0.95, f"({letter})", transform=ax.transAxes,
            ha="left", va="top", fontsize=14, fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))

    # 内嵌：ΔQ 频率分布直方图（观测 vs 该专家，只截取中间主体区间）
    # 配色与梯度图一致：观测=灰色 0.45、专家=模型原色；不再另加图例
    lo, hi = np.nanpercentile(dQ[["Observed", col]].to_numpy().ravel(), FREQ_PCT)
    bins = np.linspace(lo, hi, 40)
    # 按当前面板物理尺寸计算内嵌图尺寸：宽度约 1.2 英寸、高度约 0.9 英寸；
    # 位置锚定在面板右下（axes 分数 0.72, 0.12）——经四面板曲线密度统计，
    # 右下区域与梯度曲线重叠极少（均值 0.009），且避开右上角图例
    fw, fh = ax.figure.get_size_inches()
    pos    = ax.get_position()
    pw, ph = pos.width * fw, pos.height * fh
    w_in, h_in = 1.2, 0.9
    w_f, h_f = w_in / pw, h_in / ph
    axin = ax.inset_axes([0.72, 0.12, w_f, h_f])
    axin.set_facecolor((1, 1, 1, 0.92))           # 近不透明白底，直方图不被背景时序线干扰
    axin.hist(dQ_obs.dropna().values, bins=bins, density=True,
              color="0.45", alpha=0.85, edgecolor="white", lw=0.3)
    axin.hist(s.dropna().values, bins=bins, density=True,
              color=color, alpha=0.85, edgecolor="white", lw=0.3)
    axin.axvline(0, color="black", lw=0.7, ls="--")
    axin.spines[["top", "right"]].set_visible(False)   # 只保留左下两条轴线
    axin.set_yticks([])                        # 简化：隐藏 y 轴刻度
    # 轴标签带白色底：标签伸出内嵌图白底区域时不会与主图曲线视觉重叠
    axin.set_ylabel("Frequency (-)", fontsize=8,
                    bbox=dict(facecolor="white", alpha=0.92, edgecolor="none", pad=1))
    axin.tick_params(labelsize=7.5)
    axin.set_xlabel("ΔQ (m³/s)", fontsize=8, labelpad=6,
                    bbox=dict(facecolor="white", alpha=0.92, edgecolor="none", pad=1))

# ================= 四行两列组合排版 =================
fig = plt.figure(figsize=(13.5, 15.5))
L_X, L_W = 0.065, 0.25           # 左列：箱型图（面板比例 1:1 方形：0.25×13.5 ≈ row_h×15.5）
GAP_C    = 0.07                  # 左右列间隔（容纳右列旋转的 y 轴标签，避免与左列面板重叠）
R_X      = L_X + L_W + GAP_C     # 右列起点
R_W      = 0.985 - R_X           # 右列宽度
TOP, BOT = 0.985, 0.02
GAP_R    = 0.03                  # 行间距
row_h    = (TOP - BOT - 3 * GAP_R) / 4

for k, (col, name, letter, color) in enumerate(EXPERTS):
    row = 3 - k
    yb  = BOT + row * (row_h + GAP_R)
    yt  = yb + row_h
    # 左列：Discharge Error 箱型图（模型名称标注在图内左上角，颜色与梯度图对应）
    axL = fig.add_axes([L_X, yb, L_W, row_h])
    draw_season_boxplot(axL, col, chr(97 + 2 * k), name, color)
    # 右列：梯度图（模型名称标注在图内左上角）
    axR = fig.add_axes([R_X, yb, R_W, row_h])
    draw_gradient(axR, col, chr(97 + 2 * k + 1), name, color)

# 底部行补 x 轴标题
axR.set_xlabel("Date(year)", fontsize=12.5)

out_path = f"{OUT_DIR}/fig_stats_4x2.png"
fig.savefig(out_path, bbox_inches="tight")
plt.close(fig)

# ================= 核对信息 =================
print("=== 趋势符号不一致天数 (sign(ΔQ模拟) ≠ sign(ΔQ观测)) ===")
for col, name, _, _ in EXPERTS:
    print(f"  {name}: {mismatch[col]} 天 / {len(dQ) - 1} 天")
print()
print(f"观测流量上四分位数 Q3: {q3:.1f} m³/s")
print(f"峰值点数（观测流量局部最大值 且 > Q3）: {len(peak_idx)}")
print()
print(f"频率图截取区间（分位数 {FREQ_PCT}）：对比原 [1,99] 区间，去掉极端尾段后中间主体更清晰")
print("四行两列组合图已生成 ->", out_path)
#（注：内容由AI生成）
