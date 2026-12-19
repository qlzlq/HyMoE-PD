# -*- coding: utf-8 -*-
"""
验证损失热力图（归一化 + 旋转 90°）
====================================
- 数据: 4 折交叉验证平均 MSE，全局 min-max 归一化后反向，映射到 [0, 1]
  （1 = 全部组合中损失最低(最优)，0 = 损失最高(最差)；基于整张矩阵的全局最小/最大值）
- 每一行: 一个超参组合 (hidden_size, num_layers, batch_size, learning_rate)
- 每一列: 一个 history_len (1~15)
- 黑色粗框: 每个 history_len 列下损失最低的组合

用法:
    python3 heatmap_validation_loss.py [csv路径]
    # 不带参数时默认读取同目录下的 validation_loss_by_config.csv
"""

import json
import math
import sys
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 无界面环境也可运行；本地交互环境可去掉这行
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号
plt.rcParams.update({
    "font.size": 13,           # 全局正文字号（含格内标注默认值）
    "axes.labelsize": 14,      # 坐标轴标签字号
    "xtick.labelsize": 12,     # x 轴刻度字号
    "ytick.labelsize": 11,     # y 轴刻度字号
})

CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_loss_by_config.csv")
if len(sys.argv) > 1:
    CSV_PATH = sys.argv[1]
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_loss_heatmap.png")

LR_LABEL = {0.0001: "1e-4", 0.001: "1e-3", 0.01: "1e-2"}


def mean_finite_validation_losses(losses):
    values = json.loads(losses)
    finite_values = [float(value) for value in values if math.isfinite(float(value))]
    if not finite_values:
        raise ValueError("four_fold_validation_losses 中没有有限的损失值")
    return sum(finite_values) / len(finite_values)


def main():
    df = pd.read_csv(CSV_PATH)

    # 仅使用每折损失中的有限值，避免 Infinity 污染均值和热力图归一化。
    df["four_fold_mean_validation_loss"] = df["four_fold_validation_losses"].map(
        mean_finite_validation_losses
    )

    # 1) 构造列标签: hidden_size / num_layers / batch_size / learning_rate 的组合
    df["config"] = (
        "hs" + df["hidden_size"].astype(str)
        + "-L" + df["num_layers"].astype(str)
        + "-B" + df["batch_size"].astype(str)
        + "-lr" + df["learning_rate"].map(LR_LABEL).fillna(df["learning_rate"].astype(str))
    )

    # 2) 透视: 行 = history_len, 列 = config, 值 = 4折平均MSE
    pivot = df.pivot_table(
        index="history_len",
        columns="config",
        values="four_fold_mean_validation_loss",
    )

    # 3) 按超参数自然顺序排列列（而非字母序）
    def sort_key(col):
        parts = col.split("-")
        return (int(parts[0][2:]), int(parts[1][1:]), int(parts[2][1:]), col)

    pivot = pivot[sorted(pivot.columns, key=sort_key)]

    # 4) 全局 min-max 归一化后反向: 1 = 损失最低(最优), 0 = 损失最高(最差)
    vmin, vmax = pivot.min().min(), pivot.max().max()
    norm = 1.0 - (pivot - vmin) / (vmax - vmin)   # 等价于 (vmax - x) / (vmax - vmin)

    # 5) 旋转 90°（转置）: 行 = 超参组合, 列 = history_len
    plot_data = norm.T

    # 6) 绘图（无图名）
    fig, ax = plt.subplots(figsize=(13, 14), dpi=150)
    sns.heatmap(
        plot_data,
        annot=True,                 # 格内标注归一化数值
        fmt=".2f",
        cmap="RdYlBu_r",             # 参考图配色颠倒: 低=深蓝(差) -> 高=红橙(优)
        linewidths=0.5,
        linecolor="white",
        annot_kws={"fontsize": 12},  # 格内数字字号
        cbar_kws={"label": "Inverted normalized validation loss (0-1, 1=best)"},
        ax=ax,
    )

    # 7) 标记每个 history_len 下损失最低的组合: 黑色粗框
    #    （反向归一化后该格取该列最大值，即 idxmax）
    for col_idx, hist in enumerate(plot_data.columns):
        best_row = plot_data[hist].idxmax()
        row_idx = list(plot_data.index).index(best_row)
        ax.add_patch(
            plt.Rectangle(
                (col_idx, row_idx), 1, 1,
                fill=False, edgecolor="black", lw=2.0,
            )
        )

    ax.set_xlabel("History length", fontsize=14)
    ax.set_ylabel(
        "Hyperparameter combination (hidden size / number of layers / batch size / learning rate)",
        fontsize=13,
    )
    ax.tick_params(axis="x", labelsize=12, rotation=0)
    ax.tick_params(axis="y", labelsize=11, rotation=0)
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.labelpad = 15   # colorbar 标签向右移一点（远离色条）
    cbar.ax.set_ylabel(
        "Inverted normalized validation loss (0-1, 1=best)",
        fontsize=13, rotation=90, va="bottom"   # 逆时针旋转 90°（从下往上读）
    )

    fig.tight_layout()
    fig.savefig(OUT_PATH, bbox_inches="tight", dpi=200)
    print("已生成:", OUT_PATH)
    print("矩阵维度: %d 个超参组合 × %d 个 history_len（已转置旋转 90°）" % plot_data.shape)

    # 附带输出每个 history_len 的最优组合（原始 MSE）
    best = pivot.idxmin(axis=1)
    print("\n每个 history_len 下损失最低的超参组合（原始 MSE）:")
    for hist in pivot.index:
        print(f"  history_len={hist:>2}  ->  {best[hist]:<24}  loss={pivot.loc[hist, best[hist]]:.0f}")


if __name__ == "__main__":
    main()
