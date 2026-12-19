# -*- coding: utf-8 -*-
"""
科研写作图（第 3 组）：Top-k 专家选择策略 测试期饼图
====================================================
数据源 : top{k}_fold{1~4}_test.csv
  - 4 折测试数据，每折 361 个测试日 (2021 年)，每个 top-k 策略对应 4 个文件
  - predicted_flow = 保留权重最大的 k 个专家、重归一化后加权平均
产出   : fig_topk_饼图.png —— 3 行(指标) × 4 列(top1~top4) 共 12 个饼图
指标定义:
  (1) 改善比例    : |预测-观测| < |原始物理模型-观测| 的天数占比
                    (默认"原始物理模型" = 测试期整体 RMSE 最小的单一专家,
                     可通过 BASELINE 切换为 'eq_mean' 等权平均 或 'top4' 全专家加权)
  (2) 选中最优比例: 当日最优专家(oracle) 被纳入 top-k 集合的比例
  (3) 弃掉最差比例: 当日误差最大的专家被 top-k 集合弃掉的比例
                    (top4 不弃掉任何专家, 该比例为 0)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ============================================================================
#  全局配置：所有可调参数集中放在这里（数据、字体、颜色、字号、标注、布局）
# ============================================================================

# ---- 1) 数据与输出 ---------------------------------------------------------
ATTACH_DIR = "figure_7"
OUT_DIR    = "figure_7"
FOLDS      = (1, 2, 3, 4)
TOP_FILES  = {
    k: [f"{ATTACH_DIR}/top{k}_fold{fold}_test.csv" for fold in FOLDS]
    for k in (1, 2, 3, 4)
}
BASELINE   = "best_single"    # 原始物理模型: 'best_single' | 'eq_mean' | 'top4'
OUT_FIG    = f"{OUT_DIR}/fig_topk_饼图.png"
FIG_SIZE   = (11.5, 7.6)      # 整图尺寸（英寸，紧凑）
FIG_WSPACE = 0.03              # 子图列间距（越小越紧凑）
FIG_HSPACE = 0.03              # 子图行间距（越小越紧凑）

# ---- 2) 字体与全局样式 -----------------------------------------------------
FONT_FAMILY    = "Times New Roman"
FONT_SANS_LIST = ["Times New Roman"]
FONT_SIZE      = 12           # 全局基础字号
UNICODE_MINUS  = False        # 关闭 Unicode 负号（正常显示 "-"）
DPI            = 300          # 输出分辨率

# ---- 3) 饼图视觉参数 -------------------------------------------------------
PIE_COLORS       = ["#2ca02c", "#d62728"]   # [占比, 补集] 颜色
PIE_STARTANGLE   = 90
PIE_COUNTERCLOCK = False
PIE_EDGE_COLOR   = "white"
PIE_EDGE_LW      = 1.2
PIE_TEXT_SIZE    = 13          # 扇区百分比标签字号
PCT_DIST_IN      = 0.72        # 普通扇区标签距圆心距离（半径比例）
PCT_DIST_FULL    = 0.0         # 100% 单扇区时，百分比标签距圆心距离（0 = 标在圆心正中）
SMALL_PCT        = 8.0         # 占比小于该值(%)的扇区，标签移到扇形外侧
PCT_DIST_OUT     = 1.10        # 小扇区标签外移距离（半径比例）
LEADER_COLOR     = "0.35"      # 小扇区引线颜色
LEADER_LW        = 0.8         # 引线线宽
FULL_SLICE_EPS   = 1e-9        # 占比为 0/100% 的判定容差；出现 100% 时只画单扇区，
                               # 不绘制 0% 扇区及其 0.0% 标签/引线

# ---- 4) 标题 / 图例 / 布局 -------------------------------------------------
TITLE_FONT_SIZE    = 14        # 列标题（top1~top4，仅标在第一行上方）字号
COL_LABEL_GAP      = 0.006     # 列标签与第一行子图顶部的纵向间距（figure 坐标）
LEGEND_FONT_SIZE   = 12
LEGEND_POS         = "center left"    # 图例位于每行最右侧子图右边
LEGEND_ANCHOR      = (1.02, 0.5)
LEGEND_NCOL        = 1
# 手动布局边界（left/bottom/right/top，右侧预留图例空间；无标题、无左侧行标签，四周紧凑）
LAYOUT_LEFT, LAYOUT_BOTTOM = 0.02, 0.03
LAYOUT_RIGHT, LAYOUT_TOP   = 0.90, 0.975

# ---- 5) 业务常量（图内容本身，一般不修改） ---------------------------------
EXPERT_KEYS  = ["Hbv410x-0", "Hbv410fx-1", "Xaj410x-2", "Xaj410fx-3"]
EXPERT_NAMES = {"Hbv410x-0": "HBV Non-flood", "Hbv410fx-1": "HBV Flood",
                "Xaj410x-2": "Xin'anjiang Non-flood", "Xaj410fx-3": "Xin'anjiang Flood"}
PRED_COLS = [f"{k}_prediction" for k in EXPERT_KEYS]
WGT_COLS  = [f"{k}_weight" for k in EXPERT_KEYS]
ROW_KEYS  = ["improve", "hit", "discard"]
ROW_SLICES = [
    ("Improved", "Not Improved"),
    ("Best Selected", "Not Selected"),
    ("Worst Discarded", "Not Discarded"),
]

# ============================================================================
#  应用全局绘图样式（字体等设置放在开头统一生效）
# ============================================================================
plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "font.sans-serif": FONT_SANS_LIST,
    "axes.unicode_minus": UNICODE_MINUS,
    "font.size": FONT_SIZE,
    "savefig.dpi": DPI,
})


# ================= 小扇区标注对齐辅助函数 =================
def move_small_slice_labels(ax, wedges, autotexts):
    """占比 < SMALL_PCT 的扇区，百分比标签移到扇形外侧并用引线指向；
    标签按扇区方位自动对齐（右侧左对齐、左侧右对齐、顶部/底部居中），
    避免小扇区内文字拥挤、重叠。"""
    for w, t in zip(wedges, autotexts):
        t1, t2 = w.theta1, w.theta2
        if t2 < t1:
            t2 += 360.0
        if (t2 - t1) / 360.0 * 100.0 >= SMALL_PCT:
            continue
        theta = np.deg2rad((t1 + t2) / 2.0)
        xdir, ydir = np.cos(theta), np.sin(theta)
        x_in,  y_in  = PCT_DIST_IN  * xdir, PCT_DIST_IN  * ydir
        x_out, y_out = PCT_DIST_OUT * xdir, PCT_DIST_OUT * ydir
        t.set_position((x_out, y_out))
        if abs(xdir) < abs(ydir):        # 顶部/底部：水平居中，纵向朝外
            t.set_horizontalalignment("center")
            t.set_verticalalignment("bottom" if ydir >= 0 else "top")
        else:                            # 左/右侧：纵向居中，横向朝外
            t.set_horizontalalignment("left" if xdir >= 0 else "right")
            t.set_verticalalignment("center")
        ax.annotate("", xy=(x_in, y_in), xytext=(x_out, y_out),
                    xycoords="data", textcoords="data",
                    arrowprops=dict(arrowstyle="-", color=LEADER_COLOR, lw=LEADER_LW))


# ================= 读取与计算 =================
data = {}
for k, files in TOP_FILES.items():
    fold_frames = []
    for f in files:
        df = pd.read_csv(f)
        assert df["fold"].nunique() == 1 and (df["split"] == "test").all()
        fold_frames.append(df)
    data[k] = pd.concat(fold_frames, ignore_index=True)

# 合并四折后统一计算比例和误差指标，即四折等权平均。
N = len(data[1])
obs = data[1]["observed_flow"].to_numpy()
exp_pred = data[1][PRED_COLS].to_numpy()          # 各专家预测 (同一批测试日, 各文件一致)
exp_err = np.abs(exp_pred - obs[:, None])

# 各专家测试期整体 RMSE（用于确定"原始物理模型"=最佳单一专家）
exp_rmse = np.sqrt(((exp_pred - obs[:, None]) ** 2).mean(axis=0))
best_single = int(np.argmin(exp_rmse))
print("各专家测试期 RMSE (m³/s):")
for i, k in enumerate(EXPERT_KEYS):
    print(f"  {EXPERT_NAMES[k]:<6} ({k}): {exp_rmse[i]:.2f}")
print(f"-> 默认'原始物理模型' = 最佳单一专家 {EXPERT_NAMES[EXPERT_KEYS[best_single]]} ({EXPERT_KEYS[best_single]}), RMSE={exp_rmse[best_single]:.2f}")

results = {}   # k -> dict(improve, hit, discard, rmse, mae)
for k, df in data.items():
    ens = df["predicted_flow"].to_numpy()
    err_ens = np.abs(ens - obs)

    # top-k 选择集合 = 权重最大的 k 个专家
    rank = np.argsort(-df[WGT_COLS].to_numpy(), axis=1)
    sel_mask = np.zeros_like(rank, dtype=bool)
    np.put_along_axis(sel_mask, rank[:, :k], True, axis=1)
    # 最优专家 = oracle_best_expert 列
    best_idx = df["oracle_best_expert"].map(lambda n: EXPERT_KEYS.index(n)).to_numpy()
    hit = sel_mask[np.arange(N), best_idx]
    # 校验: 与文件中 oracle_topk_hit 列一致
    assert (hit == df["oracle_topk_hit"].to_numpy().astype(bool)).all(), f"top{k} hit 校验失败"

    # 弃掉最差: 当日误差最大专家被弃掉(不在 top-k 集合) 的比例
    worst_idx = np.argmax(exp_err, axis=1)
    discard_worst = (~sel_mask)[np.arange(N), worst_idx]

    # 改善比例: 对比"原始物理模型"
    if BASELINE == "best_single":
        base_err = exp_err[:, best_single]
    elif BASELINE == "eq_mean":
        base_err = np.abs(exp_pred.mean(axis=1) - obs)
    elif BASELINE == "top4":
        base_err = np.abs(data[4]["predicted_flow"].to_numpy() - obs)
    else:
        raise ValueError(BASELINE)
    improve = err_ens < base_err          # 严格小于才算改善

    results[k] = dict(
        improve=improve.mean(), hit=hit.mean(), discard=discard_worst.mean(),
        rmse=np.sqrt(((ens - obs) ** 2).mean()), mae=np.abs(ens - obs).mean(),
        improve_eq=np.mean(err_ens < np.abs(exp_pred.mean(axis=1) - obs)),
        improve_top4=np.mean(err_ens < np.abs(data[4]["predicted_flow"].to_numpy() - obs)),
    )

# ================= 绘制饼图 (3 指标 × 4 策略) =================
fig, axes = plt.subplots(3, 4, figsize=FIG_SIZE)
PANEL_LETTERS = "abcdefghijkl"     # 12 个饼图依次标注 (a)~(l)
for r, key in enumerate(ROW_KEYS):
    for c, k in enumerate((1, 2, 3, 4)):
        ax = axes[r, c]
        v = results[k][key]
        # 出现 100% 时：只画对应颜色的单扇区整圆，省略 0% 扇区及其 0.0% 标签/引线
        if v >= 1.0 - FULL_SLICE_EPS:          # 正向 100%
            vals, cols = [1.0], [PIE_COLORS[0]]
        elif v <= FULL_SLICE_EPS:              # 负向 100%
            vals, cols = [1.0], [PIE_COLORS[1]]
        else:                                  # 常规双扇区
            vals, cols = [v, 1 - v], PIE_COLORS
        wedges, _, autotexts = ax.pie(
            vals, colors=cols, startangle=PIE_STARTANGLE,
            counterclock=PIE_COUNTERCLOCK, autopct=lambda pct: f"{pct:.1f}%",
            pctdistance=PCT_DIST_FULL if len(vals) == 1 else PCT_DIST_IN,
            wedgeprops=dict(edgecolor=PIE_EDGE_COLOR, lw=PIE_EDGE_LW),
            textprops=dict(fontsize=PIE_TEXT_SIZE))
        if len(wedges) > 1:   # 只有常规双扇区才需要小扇区标注外移+引线
            move_small_slice_labels(ax, wedges, autotexts)
        # 面板编号标注（图内左上角）
        ax.text(0.03, 0.95, f"({PANEL_LETTERS[r * 4 + c]})", transform=ax.transAxes,
                ha="left", va="top", fontsize=13, fontweight="bold")
        if c == 3:   # 每行图例放在该行最右侧子图的右边（只标注名称，不含括号内百分比）
            legend_labels = [ROW_SLICES[r][0], ROW_SLICES[r][1]]
            ax.legend([Patch(facecolor=PIE_COLORS[0]), Patch(facecolor=PIE_COLORS[1])],
                      legend_labels, loc=LEGEND_POS, bbox_to_anchor=LEGEND_ANCHOR,
                      fontsize=LEGEND_FONT_SIZE, frameon=False, ncol=LEGEND_NCOL)

fig.subplots_adjust(left=LAYOUT_LEFT, bottom=LAYOUT_BOTTOM,
                    right=LAYOUT_RIGHT, top=LAYOUT_TOP,
                    wspace=FIG_WSPACE, hspace=FIG_HSPACE)

# 顶部列标签 Top1~Top4：只标在最上面一行，各列标题水平居中于对应子图
for c, k in enumerate((1, 2, 3, 4)):
    pos = axes[0, c].get_position()
    fig.text((pos.x0 + pos.x1) / 2, pos.y1 + COL_LABEL_GAP, f"Top{k}",
             ha="center", va="bottom", fontsize=TITLE_FONT_SIZE)

fig.savefig(OUT_FIG, bbox_inches="tight")
plt.close(fig)

# ================= 核对信息 =================
print()
print("=== 各 top-k 策略指标汇总 ===")
print(f"{'策略':<6}{'改善比例(最佳单专家)':<18}{'改善(等权平均)':<15}{'改善(top4)':<12}{'选中最优':<10}{'弃掉最差':<10}{'RMSE':<10}{'MAE':<10}")
for k in (1, 2, 3, 4):
    r = results[k]
    print(f"top{k:<4}{r['improve']*100:<18.1f}{r['improve_eq']*100:<15.1f}{r['improve_top4']*100:<12.1f}"
          f"{r['hit']*100:<10.1f}{r['discard']*100:<10.1f}{r['rmse']:<10.2f}{r['mae']:<10.2f}")
print()
print("全部图片已生成 ->", OUT_FIG)
#（注：内容由AI生成）
