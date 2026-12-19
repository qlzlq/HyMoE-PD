import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_squared_error

HIGH_FLOW = 0.02
LOW_FLOW = 0.70


# 计算评估指标：R、RMSE、NSE、KGE、MAE、MAPE
def CalculateIndex(observed, predicted):
    # 确保输入是一维数组
    observed = np.array(observed).flatten()
    predicted = np.array(predicted).flatten()

    # 移除NaN值
    mask = ~(np.isnan(observed) | np.isnan(predicted))
    observed = observed[mask]
    predicted = predicted[mask]
    
    # 无有效样本时返回 NaN
    if observed.size == 0:
        Index = {
            'R': np.nan,
            'RMSE': np.nan,
            'NSE': np.nan,
            'NSEln': np.nan,
            'KGE': np.nan,
            'MAE': np.nan,
            'MAPE': np.nan,
            'FHV': np.nan,
            'FLV': np.nan
        }
        return Index

    # 相关系数R[-1,1]
    R, _ = stats.pearsonr(observed, predicted)
    # 均方根误差
    RMSE = np.sqrt(mean_squared_error(observed, predicted))
    # 平均绝对误差
    MAE = np.mean(np.abs(observed - predicted))
    # 平均绝对百分比误差（仅在观测值非0处计算）
    nonzero_mask = observed != 0
    if np.any(nonzero_mask):
        MAPE = np.mean(np.abs((observed[nonzero_mask] - predicted[nonzero_mask]) / observed[nonzero_mask])) * 100
    else:
        MAPE = np.nan

    # 纳什效率系数（NSE）
    numerator = np.sum((observed - predicted) ** 2.)
    denominator = np.sum((observed - np.mean(observed)) ** 2.)
    NSE = 1 - (numerator / denominator) if denominator != 0 else np.nan

    # NSEln - 使用对数变换
    # 对数据进行清洗：确保所有值 > -1（log1p的要求）
    # 并且移除异常值
    observed_clean = observed.copy()
    predicted_clean = predicted.copy()
    
    # 对于log1p，需要 x > -1
    # 如果有值 <= -1，将其替换为一个小的正数或使用不同的处理方法
    min_val = 1e-6  # 设置一个最小值
    
    # 将 <= -1 的值替换为 min_val
    observed_clean[observed_clean <= -1] = min_val
    predicted_clean[predicted_clean <= -1] = min_val
    
    # 计算对数变换后的NSE
    log_observed = np.log1p(observed_clean)
    log_predicted = np.log1p(predicted_clean)
    
    numeratorln = np.sum((log_observed - log_predicted) ** 2.)
    denominatorln = np.sum((log_observed - np.mean(log_observed)) ** 2.)
    NSEln = 1 - (numeratorln / denominatorln) if denominatorln != 0 else np.nan

    # Kling-Gupta Efficiency (KGE)
    obs_std = np.std(observed, ddof=0)
    pred_std = np.std(predicted, ddof=0)
    obs_mean = np.mean(observed)
    pred_mean = np.mean(predicted)
    alpha = (pred_std / obs_std) if obs_std != 0 else np.nan
    beta = (pred_mean / obs_mean) if obs_mean != 0 else np.nan
    KGE = 1 - np.sqrt((R - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)

    # FHV and FLV
    n = observed.size
    if n <= 0:
        FHV = np.nan
        FLV = np.nan
    else:
        # descending sort of observed to get exceedance ranks (r=1 highest)
        desc_idx = np.argsort(-observed)

        # --- FHV: top 0-2% (highest flows) ---
        H_high = int(np.floor(HIGH_FLOW * (n + 1)))
        if H_high < 1:
            FHV = np.nan
        else:
            top_idx = desc_idx[:H_high]
            y_h = observed[top_idx]
            yhat_h = predicted[top_idx]
            denom = np.sum(y_h)
            if denom == 0:
                FHV = np.nan
            else:
                FHV = (np.sum(yhat_h - y_h) / denom) * 100.0

        # --- FLV: low-segment 70-100% (lowest flows) ---
        r_start = int(np.ceil(LOW_FLOW * (n + 1)))
        if r_start < 1:
            r_start = 1
        low_idx = desc_idx[r_start - 1 : ]
        if low_idx.size == 0:
            FLV = np.nan
        else:
            y_low = observed[low_idx]
            yhat_low = predicted[low_idx]
            y_H = y_low[-1]
            yhat_H = yhat_low[-1]
            
            # 对数据进行清洗：确保所有值 > 0（log的要求）
            eps = 1e-9
            # 将所有 <= 0 的值替换为 eps
            y_low_clean = np.maximum(y_low, eps)
            yhat_low_clean = np.maximum(yhat_low, eps)
            y_H_clean = max(y_H, eps)
            yhat_H_clean = max(yhat_H, eps)
            
            # 计算对数
            log_y_low = np.log(y_low_clean)
            log_yhat_low = np.log(yhat_low_clean)
            log_y_H = np.log(y_H_clean)
            log_yhat_H = np.log(yhat_H_clean)

            sum_pred = np.sum(log_yhat_low - log_yhat_H)
            sum_obs = np.sum(log_y_low - log_y_H)
            denom_flv = np.sum(log_y_low - log_y_H)
            if denom_flv == 0:
                FLV = np.nan
            else:
                FLV = - (sum_pred - sum_obs) / denom_flv * 100.0

    Index = {
        'R': R,
        'RMSE': RMSE,
        'NSE': NSE,
        'NSEln': NSEln,
        'KGE': KGE,
        'MAE': MAE,
        'MAPE': MAPE,
        'FHV': FHV,
        'FLV': FLV
    }

    return Index


if __name__ == "__main__":
    path = str(__import__("pathlib").Path(__file__).resolve().parent / "MOEData.xlsx")
    data = pd.read_excel(path, sheet_name="training")

    # 提取特征和目标变量Hbv410x-0 Hbv410fx-1 Xaj410x-2 Xaj410fx-3
    features = data[["Xaj410x-2"]].values
    target = data[["FlowObs"]].values

    Index = CalculateIndex(target[-365:], features[-365:])  # 计算最后一年的指标
    # Index = CalculateIndex(target[-730:-365], features[-730:-365])  # 计算最后一年的指标
    # Index = CalculateIndex(target[:-730], features[:-730])  # 计算最后一年的指标
    formatted_metrics = []
    for key, value in Index.items():
        value_str = f"{float(value):.6f}" if np.isfinite(value) else "NaN"
        formatted_metrics.append(f"{key}：{value_str}")
    print("\n".join(formatted_metrics))