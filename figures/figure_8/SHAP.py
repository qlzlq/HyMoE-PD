import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import statsmodels.api as sm
import json

# =========================================================================================
# ====================================== 2.颜色库 =======================================
# =========================================================================================
COLOR_SCHEMES = {
    1: ['#E64B35', '#4DBBD5', '#00A896', '#3C5488', '#F39B7F', '#8491B4'],
}

# =========================================================================================
# ============================ 2.5 变量名可读化（去下划线 + 专家显示名） ======================
# =========================================================================================
# 专家标识符 -> 显示名（用户指定映射）
EXPERT_NAME_MAP = {
    "Hbv410x-0":   "HBV flood",
    "Hbv410fx-1":  "HBV Non-flood",
    "Xaj410x-2":   "XAJ flood",
    "Xaj410fx-3":  "XAJ Non-flood",
}
# 常规变量 -> 小写显示名（lag10 temp 风格）
VAR_NAME_MAP = {
    "Precip":  "precip",
    "Temp":    "temp",
    "ET0":     "et0",
    "FlowObs": "flowobs",
}


def pretty_feature_name(feature_name):
    """lag_{N}_{VAR} -> 'lag{N} <显示名>'，如 lag_10_Temp -> 'lag10 temp'；
    lag_{N}_{专家标识符} -> 'lag{N} <专家显示名>'，如 lag_0_Hbv410x-0 -> 'lag0 HBV flood'。"""
    parts = feature_name.split("_")
    if len(parts) >= 3 and parts[0] == "lag":
        lag_part = parts[0] + parts[1]          # 'lag10'
        var_part = "_".join(parts[2:])          # 'Temp' / 'Hbv410x-0'
        if var_part in EXPERT_NAME_MAP:
            return f"{lag_part} {EXPERT_NAME_MAP[var_part]}"
        return f"{lag_part} {VAR_NAME_MAP.get(var_part, var_part.lower())}"
    return feature_name.replace("_", " ").lower()   # 兜底：去下划线转小写

def plot_advanced_forest_chart(df_real, scheme_id, shap_values_matrix, feature_names, category_features, num_top_features_to_plot_scatter=6, num_top_features_to_plot_bar=20, best_deg=2):
    colors = COLOR_SCHEMES[scheme_id]  # 获取当前方案配色
    # 绘图全局参数定义
    bar_plot_width_ratio = 1.2
    base_col_width = 3.0
    scatter_plot_rows = 2
    scatter_plot_cols = 3
    fig_width = (bar_plot_width_ratio * base_col_width) + (scatter_plot_cols * base_col_width)  # 画布总宽度
    fig_height = max(scatter_plot_rows * (base_col_width * 0.9), num_top_features_to_plot_bar * 0.28)

    # 创建画布 & GridSpec布局
    fig = plt.figure(figsize=(fig_width, fig_height))
    gs = gridspec.GridSpec(scatter_plot_rows, scatter_plot_cols + 1, width_ratios=[bar_plot_width_ratio] + [1] * scatter_plot_cols)

    # 添加条形图子图
    ax_bar = fig.add_subplot(gs[:, 0])
    axes_scatter_flat = []  # 初始化散点图子图列表

    # 遍历散点图位置创建子图
    num_scatter_plots_actual = min(num_top_features_to_plot_scatter, len(feature_names))
    for i in range(num_scatter_plots_actual):
        r_idx = i // scatter_plot_cols  # 行索引
        c_idx_gs = 1 + (i % scatter_plot_cols)  # 列索引
        axes_scatter_flat.append(fig.add_subplot(gs[r_idx, c_idx_gs]))

    # SHAP均值绝对值排序
    mean_abs_shap_values = np.mean(np.abs(shap_values_matrix), axis=0)
    top_bar_idx = np.argsort(mean_abs_shap_values)[-num_top_features_to_plot_bar:]
    sorted_idx = top_bar_idx[np.argsort(mean_abs_shap_values[top_bar_idx])]
    sorted_feature_names_for_bar = [feature_names[i] for i in sorted_idx]
    sorted_mean_abs_shap_values_for_bar = mean_abs_shap_values[sorted_idx]

    # 建立特征-类别映射 & 类别配色
    feature_to_category = {}
    for cat, feats in category_features.items():
        for feat in feats:
            feature_to_category[feat] = cat
    for feat in feature_names:
        feature_to_category.setdefault(feat, 'Other')
    cat_list = list(category_features.keys())
    if 'Other' in feature_to_category.values() and 'Other' not in cat_list:
        cat_list.append('Other')
    category_color_map = {cat: colors[i % len(colors)] for i, cat in enumerate(cat_list)}

    custom_annotation_labels = []  # 自定义标签列表
    num_total_visible_subplots = 1 + len(axes_scatter_flat)  # 总子图数
    annotation_labels = custom_annotation_labels  # 赋值标签

    if len(annotation_labels) < num_total_visible_subplots:  # 标签不足时自动生成
        annotation_labels = [f"({chr(ord('a') + k)})" for k in range(num_total_visible_subplots)]  # 生成子图字母标签

    legend_handles = []  # 初始化图例句柄

    # 遍历特征绘制水平条形图：SHAP特征重要性
    for i in range(len(sorted_feature_names_for_bar)):
        feat_name = sorted_feature_names_for_bar[i]  # 特征名称
        feat_cat = feature_to_category[feat_name]  # 特征类别
        bar_color = category_color_map[feat_cat]  # 匹配对应颜色
        # 绘制水平条形图
        ax_bar.barh(
            feat_name,
            sorted_mean_abs_shap_values_for_bar[i],
            color=bar_color
        )

    ax_bar.invert_yaxis()  # 反转Y轴
    # 设置X轴标题
    ax_bar.set_xlabel('Mean(|SHAP| value)', fontsize=12)
    ax_bar.tick_params(axis='y', labelsize=12)
    ax_bar.grid(False)  # 关闭网格
    # 遍历条形图边框
    for spine in ax_bar.spines.values():
        spine.set_linewidth(1.5)

    # 编号 (a) 在 tight_layout 之后按 figure 坐标统一计算（见函数末尾对齐块）

    # ---------------------- 绘制每个特征的SHAP依赖散点图 ----------------------
    # 取SHAP值最高的前N个特征
    top_feature_idx = np.argsort(mean_abs_shap_values)[::-1][:num_scatter_plots_actual]
    for plot_idx, feat_idx in enumerate(top_feature_idx):
        current_ax = axes_scatter_flat[plot_idx]
        feature_name_to_plot = feature_names[feat_idx]
        x_data_for_plot = df_real[feature_name_to_plot].values
        y_data_shap_for_plot = shap_values_matrix[:, feat_idx]
        feat_cat = feature_to_category[feature_name_to_plot]
        feature_color_for_plot = category_color_map[feat_cat]

        # 绘制散点
        current_ax.scatter(
            x_data_for_plot,
            y_data_shap_for_plot,
            color=feature_color_for_plot,
            alpha=0.5,
            s=30
        )
        # 绘制零基准线
        current_ax.axhline(
            0,
            color='gray',
            linestyle='--',
            linewidth=1.2
        )

        # 多项式拟合 + OLS置信区间
        X_poly = np.column_stack([x_data_for_plot ** d for d in range(1, best_deg + 1)])
        X_poly_const = sm.add_constant(X_poly)
        ols_model = sm.OLS(y_data_shap_for_plot, X_poly_const).fit()

        x_fit = np.linspace(x_data_for_plot.min(), x_data_for_plot.max(), 300)
        X_fit_poly = np.column_stack([x_fit ** d for d in range(1, best_deg + 1)])
        X_fit_const = sm.add_constant(X_fit_poly)
        pred_res = ols_model.get_prediction(X_fit_const)
        summary_frame = pred_res.summary_frame(alpha=0.05)
        y_fit = summary_frame['mean']
        ci_lower = summary_frame['mean_ci_lower']
        ci_upper = summary_frame['mean_ci_upper']

        # 绘制置信区间带
        current_ax.fill_between(
            x_fit,
            ci_lower,
            ci_upper,
            color=feature_color_for_plot,
            alpha=0.25,
            edgecolor='none'
        )
        # 绘制拟合线
        current_ax.plot(
            x_fit,
            y_fit,
            color=feature_color_for_plot,
            linewidth=1.8,
            linestyle='-'
        )
        # 设置X轴标题
        current_ax.set_xlabel(f'{feature_name_to_plot}', fontsize=12)
        # 设置Y轴标题
        current_ax.set_ylabel('SHAP value', fontsize=12)
        current_ax.grid(False)  # 关闭网格
        # 设置坐标轴刻度
        current_ax.tick_params(
            axis='both',
            which='major',
            labelsize=12,
            width=1.5
        )
        # 添加子图标签 (b),(c)...：图内右上角（与 (a) 同一位置，白底防遮挡）
        current_ax.text(
            0.97,
            0.95,
            annotation_labels[plot_idx + 1],
            transform=current_ax.transAxes,
            fontsize=14,
            fontweight='bold',
            va='top',
            ha='right',
            bbox=dict(facecolor='white', edgecolor='none', pad=1.5)
        )

    plt.tight_layout()

    # ---- 编号 (a) 对齐标注：条形图轴跨两行（轴高约为散点图轴的 2 倍多），
    # 若用相同 transAxes y 值会比第一行编号 (b)-(d) 低，故按 figure 坐标
    # 计算：文字顶部与第一行编号 (b) 的文字顶部处于同一水平线 ----
    if annotation_labels:
        pos_sc = axes_scatter_flat[0].get_position()   # 第一行散点图轴
        pos_bar = ax_bar.get_position()                # 条形图轴（跨两行）
        y_align = pos_sc.y1 - 0.05 * (pos_sc.y1 - pos_sc.y0)   # 与 (b) 相同 y=0.95 的 figure 高度
        x_right = pos_bar.x0 + 0.97 * (pos_bar.x1 - pos_bar.x0)  # 条形图内右上角
        fig.text(x_right, y_align, annotation_labels[0],
                 fontsize=14, fontweight='bold',
                 va='top', ha='right',
                 bbox=dict(facecolor='white', edgecolor='none', pad=1.5))
    return fig

# =========================================================================================
# ====================================== 3.主程序入口 =======================================
# =========================================================================================
if __name__ == '__main__':
    output_dir = os.environ.get(
        "SHAP_OUTPUT_DIR",
        os.path.join(os.path.dirname(os.path.abspath(__file__))),
    )
    data_path = os.path.join(output_dir, "shap_plot_data.npz")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"SHAP plot data not found: {data_path}. Run future_flow_moe.py first.")

    plot_data = np.load(data_path, allow_pickle=False)
    feature_values = plot_data["feature_values"]
    shap_values_matrix = plot_data["shap_values"]
    # 变量名可读化：去下划线（lag10 temp 风格）+ 专家标识符替换为显示名
    feature_names = [pretty_feature_name(n) for n in plot_data["feature_names"].tolist()]
    raw_categories = json.loads(str(plot_data["category_features"]))
    category_features = {cat: [pretty_feature_name(f) for f in feats]
                         for cat, feats in raw_categories.items()}
    df_real = pd.DataFrame(feature_values, columns=feature_names)

    fig = plot_advanced_forest_chart(
        df_real=df_real,
        scheme_id=1,
        shap_values_matrix=shap_values_matrix,
        feature_names=feature_names,
        category_features=category_features,
        num_top_features_to_plot_scatter=6,
        best_deg=2,
    )
    save_path = os.path.join(output_dir, "SHAP_combined_plot.png")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"图像已保存至：{save_path}")
