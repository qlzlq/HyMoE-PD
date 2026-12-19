"""
GA 参数优化入口
----------------------
功能：
1) 在 XAJ 和 HBV 之间二选一
2) 使用 GA 进行参数率定
3) 通过“全段过程”运行模型
4) 只在若干窗口内计算优化指标
5) 保存最优参数与窗口评价结果到 CSV

说明：
- 优化器使用 pymoo 的遗传算法（GA）
- 目标函数统一按最小化处理，使用窗口内的 NSE / NSEln 组合评分
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.callback import Callback
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize

from HBV.RunHbv import HBV
from XAJ.RunXaj import XAJ
from util.metrics import CalculateIndex
from util.window_utils import concat_window_series

MODEL_NAME = "XAJ"
ROUTING = 1
SEED = 2026
POP_SIZE = 60
N_GEN = 60

# 只用这些窗口做评分；模型仍会按所选窗口完整运行
START_DATE = "20170101"
END_DATE = "20211231"
XAJ_WINDOWS: List[Tuple[str, str]] = [
    ("20170131", "20170414"),
    ("20171016", "20180414"),
    ("20181016", "20190414"),
    ("20191016", "20200414"),
    ("20201016", "20210414"),
    ("20211016", "20211231"),
    # ("20170415", "20171015"), #flood
    # ("20180415", "20181015"),
    # ("20190415", "20191015"),
    # ("20200415", "20201015"),
    # ("20210415", "20211015"),
]

HBV_WINDOWS: List[Tuple[str, str]] = [
    # ("20170131", "20170414"),
    # ("20171016", "20180414"),
    # ("20181016", "20190414"),
    # ("20191016", "20200414"),
    # ("20201016", "20210414"),
    # ("20211016", "20211231"),
    ("20170415", "20171015"), #flood
    ("20180415", "20181015"),
    ("20190415", "20191015"),
    ("20200415", "20201015"),
    ("20210415", "20211015"),
]


def split_windows_by_year(windows: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """把跨年份窗口拆分为严格归属同一年份的子窗口。"""
    sub_windows: List[Tuple[str, str]] = []
    for start, end in windows:
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)
        if start_dt.year == end_dt.year:
            sub_windows.append((start, end))
            continue

        current = start_dt
        while current.year <= end_dt.year:
            year_end = pd.Timestamp(year=current.year, month=12, day=31)
            sub_end = end_dt if current.year == end_dt.year else year_end
            sub_windows.append((current.strftime("%Y%m%d"), sub_end.strftime("%Y%m%d")))
            current = year_end + pd.Timedelta(days=1)
    return sub_windows


def xaj_param_ranges() -> Dict[str, Tuple[float, float]]:
    return {
        "KC": (0.8, 1.2),
        "WM": (100, 200),
        "WUM": (6, 30),
        "WLM": (60, 100),
        "B": (0.1, 0.6),
        "C": (0.05, 0.2),
        "IMP": (0.01, 0.1),
        "SM": (10, 50),
        "EX": (1.0, 2.0),
        "KG": (0.2, 0.5),
        "KI": (0.2, 0.5),
        "CG": (0.95, 0.99),
        "CI": (0.3, 0.8),
        "CS": (0.1, 0.4),
        "LAG": (0, 3),
        "KE": (1.0, 5.0),
        "XE": (0.1, 0.4),
    }


def hbv_param_ranges() -> Dict[str, Tuple[float, float]]:
    return {
        "SFCF": (0.5, 1.5),
        "TT": (-2.0, 1.0),
        "CFMAX": (0.5, 6.0),
        "FC": (50.0, 500.0),
        "beta": (0.1, 6.0),
        "LP": (0.1, 1.0),
        "k0": (0.01, 0.9),
        "k1": (0.001, 0.3),
        "k2": (0.00001, 0.1),
        "UZL": (0.0, 120.0),
        "PERC": (0.1, 15.0),
        "MAXBAS": (1.0, 7.0),
    }


def _param_vector_to_dict(x: np.ndarray, param_names: Sequence[str]) -> Dict[str, float]:
    params = {name: float(val) for name, val in zip(param_names, x)}
    if "LAG" in params:
        params["LAG"] = int(round(params["LAG"]))
    return params


def _score_from_metrics(metrics: Dict[str, float]) -> float:
    """按时序递进 CV 的规则把窗口指标压成单目标值，越小越好。"""
    nse = float(metrics.get("NSE", np.nan))
    nseln = float(metrics.get("NSEln", np.nan))

    normalized_nse = max((nse + 1.0) / 2.0, 0.0)
    normalized_nseln = max((nseln + 1.0) / 2.0, 0.0)
    score = float(np.sqrt(normalized_nse * normalized_nseln))
    return float(1.0 - score) if np.isfinite(score) else np.nan


class OptimizationProgressCallback(Callback):
    def __init__(self, report_every: int = 10):
        super().__init__()
        self.report_every = max(1, int(report_every))

    def notify(self, algorithm) -> None:
        n_gen = int(getattr(algorithm, "n_gen", 0))
        if n_gen == 0 or (n_gen % self.report_every != 0 and n_gen != 1):
            return

        f_values = algorithm.pop.get("F") if getattr(algorithm, "pop", None) is not None else None
        if f_values is None or len(f_values) == 0:
            return

        f_values = np.asarray(f_values, dtype=float).reshape(-1)
        current_best = float(np.nanmin(f_values))
        print(f"[Gen {n_gen:03d}] best_F={current_best:.6f}")


def _xaj_model_output(params: Dict[str, float], start_date: str, end_date: str):
    model_params: Dict[str, np.ndarray] = {}
    for key, value in params.items():
        if key == "LAG":
            model_params[key] = np.array([int(round(value))], dtype=int)
        else:
            model_params[key] = np.array([float(value)], dtype=float)
    return XAJ(model_params, start_date, end_date)


def _hbv_model_output(params: Dict[str, float], start_date: str, end_date: str):
    return HBV(ROUTING, params, start_date, end_date)


def _model_output(model_name: str, params: Dict[str, float], start_date: str, end_date: str):
    if model_name == "XAJ":
        return _xaj_model_output(params, start_date, end_date)
    return _hbv_model_output(params, start_date, end_date)


class WindowObjectiveProblem(ElementwiseProblem):
    def __init__(self, model_name: str, param_names: Sequence[str], bounds: Sequence[Tuple[float, float]], windows: Sequence[Tuple[str, str]]):
        lower = np.array([b[0] for b in bounds], dtype=float)
        upper = np.array([b[1] for b in bounds], dtype=float)
        super().__init__(n_var=len(bounds), n_obj=1, n_ieq_constr=0, xl=lower, xu=upper)
        self.model_name = model_name
        self.param_names = list(param_names)
        self.windows = list(windows)

    def _evaluate(self, x: np.ndarray, out: Dict[str, np.ndarray], *args, **kwargs) -> None:
        params = _param_vector_to_dict(x, self.param_names)
        out["F"] = np.array([float(_score_from_window_outputs(self.model_name, params, self.windows))], dtype=float)


def _score_from_window_outputs(
    model_name: str,
    params: Dict[str, float],
    windows: Sequence[Tuple[str, str]],
) -> float:
    if not windows:
        return np.nan

    time_values, observed, simulated = _model_output(model_name, params, START_DATE, END_DATE)
    _, concat_obs, concat_sim = concat_window_series(time_values, observed, simulated, windows)
    if concat_obs.size == 0:
        return np.nan
    return _score_from_metrics(CalculateIndex(concat_obs, concat_sim))


def _metrics_from_simulation(
    model_name: str,
    params: Dict[str, float],
    simulation_start: str,
    simulation_end: str,
    windows: Sequence[Tuple[str, str]],
) -> Dict[str, float]:
    time_values, observed, simulated = _model_output(model_name, params, simulation_start, simulation_end)
    _, concat_obs, concat_sim = concat_window_series(time_values, observed, simulated, windows)
    return {k: float(v) for k, v in CalculateIndex(concat_obs, concat_sim).items()}


def _best_solution_from_result(result) -> Tuple[np.ndarray, float]:
    xs = np.asarray(result.X, dtype=float)
    fs = np.asarray(result.F, dtype=float)
    if xs.ndim == 1:
        return xs, float(np.atleast_1d(fs)[0])
    best_idx = int(np.nanargmin(np.atleast_2d(fs)[:, 0]))
    return xs[best_idx], float(np.atleast_2d(fs)[best_idx, 0])


def _save_single_summary_csv(
    out_path: str,
    model_name: str,
    algorithm_name: str,
    param_names: Sequence[str],
    params: Dict[str, float],
    train_windows: Sequence[Tuple[str, str]],
    test_windows: Sequence[Tuple[str, str]],
    train_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    optimized_objective: float,
) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    metric_names = ["R", "RMSE", "NSE", "NSEln", "KGE", "MAE", "MAPE", "FHV", "FLV"]
    fieldnames = [
        "model",
        "algorithm",
        "optimized_objective",
        "train_windows",
        "test_windows",
    ] + [f"train_{name}" for name in metric_names] + [f"test_{name}" for name in metric_names] + list(param_names)

    row: Dict[str, object] = {
        "model": model_name,
        "algorithm": algorithm_name,
        "optimized_objective": float(optimized_objective),
        "train_windows": " | ".join(f"{s}-{e}" for s, e in train_windows),
        "test_windows": " | ".join(f"{s}-{e}" for s, e in test_windows),
    }

    for name in metric_names:
        row[f"train_{name}"] = float(train_metrics.get(name, np.nan))
        row[f"test_{name}"] = float(test_metrics.get(name, np.nan))

    for pname in param_names:
        row[pname] = int(params[pname]) if pname == "LAG" else float(params[pname])

    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)

    return out_path


def _save_simulation_csv(
    out_path: str,
    model_name: str,
    params: Dict[str, float],
    start_date: str,
    end_date: str,
) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    time_values, observed, simulated = _model_output(model_name, params, start_date, end_date)

    csv_rows = [{
        "Date": str(date),
        "Observed": float(obs),
        "Simulated": float(sim),
    } for date, obs, sim in zip(np.asarray(time_values), np.asarray(observed, dtype=float), np.asarray(simulated, dtype=float))]

    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["Date", "Observed", "Simulated"])
        writer.writeheader()
        writer.writerows(csv_rows)

    return out_path


def optimize(
    model_name: str = MODEL_NAME,
    pop_size: int = POP_SIZE,
    n_gen: int = N_GEN,
    seed: int = SEED,
) -> str:
    model = model_name.upper()
    algorithm = "GA"

    if model == "XAJ":
        ranges = xaj_param_ranges()
        raw_windows = XAJ_WINDOWS
    elif model == "HBV":
        ranges = hbv_param_ranges()
        raw_windows = HBV_WINDOWS
    else:
        raise ValueError(f"不支持的模型: {model_name}")

    param_names = list(ranges.keys())
    bounds = [ranges[name] for name in param_names]

    windows = split_windows_by_year(raw_windows)
    if not windows:
        raise ValueError("未找到可用于训练和测试的时间窗口。")

    groups: Dict[int, List[Tuple[str, str]]] = {}
    for win in windows:
        year = int(win[0][:4])
        groups.setdefault(year, []).append(win)
    years = sorted(groups.keys())
    if len(years) < 5:
        raise ValueError("至少需要 5 个年份：前三年用于训练，最后两年用于测试。")

    train_years = years[:-2]
    test_years = years[-2:]
    train_windows = [win for y in train_years for win in groups[y]]
    test_windows = [win for y in test_years for win in groups[y]]

    print(f"训练年份: {train_years}")
    print(f"测试年份: {test_years}")
    print(f"训练窗口数: {len(train_windows)}, 测试窗口数: {len(test_windows)}")

    problem = WindowObjectiveProblem(model, param_names, bounds, train_windows)
    algo = GA(pop_size=pop_size)

    result = minimize(
        problem,
        algo,
        termination=("n_gen", n_gen),
        seed=seed,
        verbose=False,
        callback=OptimizationProgressCallback(report_every=max(1, n_gen // 10)),
    )

    best_x, best_f = _best_solution_from_result(result)
    best_params = _param_vector_to_dict(best_x, param_names)

    train_metrics = _metrics_from_simulation(
        model,
        best_params,
        simulation_start=START_DATE,
        simulation_end=END_DATE,
        windows=train_windows,
    )
    test_metrics = _metrics_from_simulation(
        model,
        best_params,
        simulation_start=START_DATE,
        simulation_end=END_DATE,
        windows=test_windows,
    )

    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, "Results")
    summary_path = os.path.join(out_dir, f"{model.lower()}_{algorithm.lower()}_optimized_summary.csv")
    sim_path = os.path.join(out_dir, f"{model.lower()}_{algorithm.lower()}_best_params_simulation.csv")

    _save_single_summary_csv(
        out_path=summary_path,
        model_name=model,
        algorithm_name=algorithm,
        param_names=param_names,
        params=best_params,
        train_windows=train_windows,
        test_windows=test_windows,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        optimized_objective=float(best_f),
    )
    _save_simulation_csv(
        out_path=sim_path,
        model_name=model,
        params=best_params,
        start_date=START_DATE,
        end_date=END_DATE,
    )

    print(f"模型: {model}")
    print(f"算法: {algorithm}")
    print(f"最优目标值: {best_f:.6f}")
    print(f"训练指标: RMSE={train_metrics.get('RMSE', np.nan):.6f}, NSE={train_metrics.get('NSE', np.nan):.6f}, NSEln={train_metrics.get('NSEln', np.nan):.6f}")
    print(f"测试指标: RMSE={test_metrics.get('RMSE', np.nan):.6f}, NSE={test_metrics.get('NSE', np.nan):.6f}, NSEln={test_metrics.get('NSEln', np.nan):.6f}")
    print(f"结果已保存到: {summary_path}")
    print(f"最优参数模拟结果已保存到: {sim_path}")
    return summary_path


if __name__ == "__main__":
    optimize()