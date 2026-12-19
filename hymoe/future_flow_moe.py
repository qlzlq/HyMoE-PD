# -*- coding: utf-8 -*-
"""Future flow prediction with physical-model experts and an LSTM gate.

Each row must contain one timestamp, observed flow, meteorological variables,
and the complete t+1 physical-model forecasts aligned to that timestamp.
The gate consumes a rolling window ending at the latest observed date. The
latest observed flow is therefore available as FlowObs(t) when predicting
FlowObs(t+1). The final prediction is a weighted mixture of experts.
"""

from __future__ import annotations

import json
import itertools
import os
import random
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from sklearn.model_selection import KFold

from metrics import CalculateIndex


DEFAULT_WEATHER = ["Precip", "Temp", "ET0"]
DEFAULT_EXPERTS = ["Hbv410x-0", "Hbv410fx-1", "Xaj410x-2", "Xaj410fx-3"]
TRAIN_START = np.datetime64("2017-01-01")
VALIDATION_START = np.datetime64("2020-01-01")
TEST_START = np.datetime64("2021-01-01")

# Edit this block when using another aligned meteorological/physical-output table.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.environ.get("HYMOE_INPUT", os.path.join(PROJECT_DIR, "MOEData.xlsx"))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")


@dataclass
class Config:
    input: str
    output_dir: str
    date_col: str = "Date"
    target_col: str = "FlowObs"
    weather_cols: tuple[str, ...] = tuple(DEFAULT_WEATHER)
    expert_cols: tuple[str, ...] = tuple(DEFAULT_EXPERTS)
    history_len: int = 30
    horizon: int = 1
    hidden_size: int = 64
    num_layers: int = 1
    dropout: float = 0.2
    batch_size: int = 64
    learning_rate: float = 1e-3
    epochs: int = 100
    patience: int = 15
    top_k: int = 1
    seed: int = 42
    shap_samples: int = 100
    cv_folds: int = 4
    experiment_history_lens: tuple[int, ...] = tuple(range(1, 16))
    experiment_hidden_sizes: tuple[int, ...] = (32, 64)
    experiment_num_layers: tuple[int, ...] = (1, 2)
    experiment_batch_sizes: tuple[int, ...] = (32, 64)
    experiment_learning_rates: tuple[float, ...] = (1e-4, 1e-3, 1e-2)
    experiment_epochs: int = 50
    experiment_patience: int = 10


class LSTMGatedPhysicalMoE(nn.Module):
    def __init__(self, input_size: int, num_experts: int, hidden_size: int,
                 num_layers: int, dropout: float, top_k: int = 4):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=lstm_dropout)
        self.gate = nn.Linear(hidden_size, num_experts)

    def forward(self, x: torch.Tensor, expert_values: torch.Tensor):
        hidden, _ = self.lstm(x)
        # Keep the dense softmax weights for diagnostics before applying Top-k.
        weights = torch.softmax(self.gate(hidden[:, -1, :]), dim=1)
        prediction_weights = weights
        if self.top_k < self.num_experts:
            values, indices = torch.topk(prediction_weights, self.top_k, dim=1)
            sparse = torch.zeros_like(prediction_weights)
            sparse.scatter_(1, indices, values)
            prediction_weights = sparse / sparse.sum(dim=1, keepdim=True).clamp_min(1e-8)
        prediction = (prediction_weights * expert_values).sum(dim=1)
        return prediction, weights


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_table(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    suffix = os.path.splitext(path)[1].lower()
    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError("Input must be .csv, .xlsx, or .xls")
    return df


def prepare_table(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    required = [config.date_col, config.target_col, *config.weather_cols,
                *config.expert_cols]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    out = df.copy()
    out[config.date_col] = pd.to_datetime(out[config.date_col], errors="coerce")
    if out[config.date_col].isna().any():
        raise ValueError("Date column contains unparseable values")
    out = out.sort_values(config.date_col).drop_duplicates(config.date_col)
    numeric_cols = [config.target_col, *config.weather_cols, *config.expert_cols]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=numeric_cols).reset_index(drop=True)
    if out.empty:
        raise ValueError("No complete rows remain after numeric conversion")
    return out


def split_mask(dates: pd.Series, start: str, end: str) -> np.ndarray:
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    return ((dates >= start_dt) & (dates < end_dt)).to_numpy()


def make_samples(df: pd.DataFrame, config: Config, scaler_mean: pd.Series,
                 scaler_std: pd.Series):
    feature_cols = [*config.weather_cols, *config.expert_cols, config.target_col]
    values = df[feature_cols].to_numpy(dtype=np.float32)
    values = (values - scaler_mean[feature_cols].to_numpy(dtype=np.float32)) / scaler_std[feature_cols].to_numpy(dtype=np.float32)
    experts = df[list(config.expert_cols)].to_numpy(dtype=np.float32)
    targets = df[config.target_col].to_numpy(dtype=np.float32)
    dates = df[config.date_col].to_numpy()
    starts = config.history_len - 1
    max_target = len(df) - config.horizon
    xs, expert_rows, ys, target_dates, row_ids = [], [], [], [], []
    for target_idx in range(starts, max_target):
        end_idx = target_idx + config.horizon
        if end_idx >= len(df):
            break
        begin = target_idx - config.history_len + 1
        xs.append(values[begin:target_idx + 1])
        expert_rows.append(experts[end_idx])
        ys.append(targets[end_idx])
        target_dates.append(dates[end_idx])
        row_ids.append(end_idx)
    if not xs:
        raise ValueError("No samples can be formed; check history_len and horizon")
    return (np.asarray(xs, dtype=np.float32), np.asarray(expert_rows, dtype=np.float32),
            np.asarray(ys, dtype=np.float32), np.asarray(target_dates), np.asarray(row_ids))


def evaluate(model, loader, device, expert_names: Sequence[str], dates, rows, top_k: int):
    model.eval()
    predictions, weights, ys, expert_batches = [], [], [], []
    with torch.no_grad():
        for batch_x, batch_experts, batch_y in loader:
            pred, gate_weights = model(batch_x.to(device), batch_experts.to(device))
            predictions.append(pred.cpu().numpy())
            weights.append(gate_weights.cpu().numpy())
            ys.append(batch_y.numpy())
            expert_batches.append(batch_experts.numpy())
    pred = np.concatenate(predictions)
    weight = np.concatenate(weights)
    y = np.concatenate(ys)
    expert_values = np.concatenate(expert_batches)
    # Offline oracle diagnostic only; never passed to the model.
    oracle_best_expert = np.argmin(np.abs(expert_values - y[:, None]), axis=1)
    k = top_k
    top_indices = np.argsort(-weight, axis=1)[:, :k]
    oracle_topk_hit = np.any(top_indices == oracle_best_expert[:, None], axis=1)
    result = pd.DataFrame({"forecast_time": dates, "row_index": rows,
                           "observed_flow": y, "predicted_flow": pred,
                           "oracle_best_expert": np.asarray(expert_names)[oracle_best_expert],
                           "oracle_topk_hit": oracle_topk_hit.astype(int)})
    for i, name in enumerate(expert_names):
        result[f"{name}_prediction"] = expert_values[:, i]
        result[f"{name}_weight"] = weight[:, i]
    index = CalculateIndex(y, pred)
    json_safe_index = {
        key: float(value) if np.isfinite(value) else None
        for key, value in index.items()
    }
    return json_safe_index, result, weight


def save_weights_boxplot(weights: np.ndarray, expert_names: Sequence[str], output_dir: str,
                         split_name: str) -> None:
    """Save gate-weight samples and a boxplot for one data split."""
    import matplotlib.pyplot as plt

    weight_frame = pd.DataFrame(weights, columns=list(expert_names))
    weight_frame.to_csv(os.path.join(output_dir, f"{split_name}_weights.csv"), index=False)
    #sym:weights
    plt.figure(figsize=(10, 6))
    plt.boxplot([weight_frame[name].to_numpy() for name in expert_names],
                labels=list(expert_names), showmeans=True)
    plt.ylabel("Gate weight")
    plt.xlabel("Physical-model expert")
    plt.title(f"{split_name.capitalize()} gate-weight distribution")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{split_name}_weights_boxplot.png"), dpi=250)
    plt.close()


def train_model(model, train_loader, val_loader, device, config: Config):
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=0.0,
    )
    best_state, best_val, wait = None, float("inf"), 0
    history = []
    for epoch in tqdm(range(1, config.epochs + 1), desc="Training"):
        model.train()
        losses = []
        for x, expert, y in train_loader:
            optimizer.zero_grad()
            pred, _ = model(x.to(device), expert.to(device))
            loss = nse_log_nse_loss(pred, y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, expert, y in val_loader:
                pred, _ = model(x.to(device), expert.to(device))
                val_losses.append(float(nse_log_nse_loss(pred, y.to(device)).item()))
        train_loss, val_loss = float(np.mean(losses)), float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val, wait = val_loss, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            wait += 1
            if wait >= config.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_val


def nse_log_nse_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable loss matching the physical-model NSE/log-NSE score."""
    target = target.reshape(-1)
    prediction = prediction.reshape(-1)
    target_mean = target.mean()
    denominator = torch.sum((target - target_mean) ** 2).clamp_min(1e-8)
    nse = 1.0 - torch.sum((target - prediction) ** 2) / denominator

    target_log = torch.log1p(torch.clamp_min(target, 0.0))
    prediction_log = torch.log1p(torch.clamp_min(prediction, 0.0))
    log_denominator = torch.sum((target_log - target_log.mean()) ** 2).clamp_min(1e-8)
    nse_log = 1.0 - torch.sum((target_log - prediction_log) ** 2) / log_denominator

    normalized_nse = torch.clamp((nse + 1.0) / 2.0, min=0.0)
    normalized_nse_log = torch.clamp((nse_log + 1.0) / 2.0, min=0.0)
    score = torch.sqrt((normalized_nse * normalized_nse_log).clamp_min(0.0))
    return 1.0 - score


def make_loader(x, expert, y, batch_size, shuffle):
    return DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(expert), torch.from_numpy(y)),
                      batch_size=batch_size, shuffle=shuffle, num_workers=0)


def run_four_fold_validation(x: np.ndarray, expert: np.ndarray, y: np.ndarray,
                             dates: np.ndarray, config: Config,
                             device: torch.device) -> tuple[float, float, list[float]]:
    """Return the mean and standard deviation of four-fold NSE/log-NSE loss."""
    development = (dates >= TRAIN_START) & (dates < TEST_START)
    dev_indices = np.flatnonzero(development)
    if len(dev_indices) < config.cv_folds:
        raise ValueError("Not enough development samples for cross-validation")
    splitter = KFold(n_splits=config.cv_folds, shuffle=True, random_state=config.seed)
    fold_losses = []
    for train_positions, validation_positions in splitter.split(dev_indices):
        train_indices = dev_indices[train_positions]
        validation_indices = dev_indices[validation_positions]
        fold_model = LSTMGatedPhysicalMoE(
            x.shape[2], len(config.expert_cols), config.hidden_size,
            config.num_layers, config.dropout, config.top_k,
        ).to(device)
        _, best_validation_loss = train_model(
            fold_model,
            make_loader(x[train_indices], expert[train_indices], y[train_indices], config.batch_size, True),
            make_loader(x[validation_indices], expert[validation_indices], y[validation_indices], config.batch_size, False),
            device,
            config,
        )
        fold_losses.append(float(best_validation_loss))
    return float(np.mean(fold_losses)), float(np.std(fold_losses, ddof=0)), fold_losses


def run_validation_grid(df: pd.DataFrame, config: Config, scaler_mean: pd.Series,
                        scaler_std: pd.Series, device: torch.device) -> pd.DataFrame:
    """Train each combination and save its four-fold mean validation loss."""
    rows = []
    combinations = itertools.product(
        config.experiment_history_lens,
        config.experiment_hidden_sizes,
        config.experiment_num_layers,
        config.experiment_batch_sizes,
        config.experiment_learning_rates,
    )
    for experiment_id, (history_len, hidden_size, num_layers, batch_size,
                        learning_rate) in enumerate(combinations, 1):
        candidate = Config(**{
            **asdict(config),
            "history_len": history_len,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "dropout": config.dropout,
            "top_k": 1,
            "epochs": config.experiment_epochs,
            "patience": config.experiment_patience,
        })
        if candidate.history_len > len(df):
            continue
        set_seed(config.seed + experiment_id)
        x, expert, y, dates, _ = make_samples(df, candidate, scaler_mean, scaler_std)
        development = np.array([(date >= TRAIN_START) and (date < TEST_START) for date in dates])
        if not development.any():
            continue
        mean_validation_loss, std_validation_loss, fold_losses = run_four_fold_validation(
            x, expert, y, dates, candidate, device,
        )
        rows.append({
            "experiment_id": experiment_id,
            "history_len": history_len,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "dropout": config.dropout,
            "top_k": 1,
            "four_fold_mean_validation_loss": mean_validation_loss,
            "four_fold_std_validation_loss": std_validation_loss,
            "four_fold_validation_losses": json.dumps(fold_losses),
            "development_samples": int(development.sum()),
            "epochs": candidate.epochs,
            "patience": candidate.patience,
        })
    if not rows:
        raise ValueError("No valid validation experiments were completed")
    result = pd.DataFrame(rows).sort_values("four_fold_mean_validation_loss").reset_index(drop=True)
    best = result.iloc[0]
    for parameter in ("history_len", "hidden_size", "num_layers", "batch_size",
                      "learning_rate"):
        result[f"best_{parameter}_at_boundary"] = bool(
            best[parameter] == result[parameter].min()
            or best[parameter] == result[parameter].max()
        )
    result.to_csv(os.path.join(config.output_dir, "validation_loss_by_config.csv"), index=False)
    return result

def build_config() -> Config:
    """Build the run configuration without requiring command-line arguments."""
    return Config(
        input=INPUT_FILE,
        output_dir=OUTPUT_DIR,
        date_col="Date",
        target_col="FlowObs",
        weather_cols=tuple(DEFAULT_WEATHER),
        expert_cols=tuple(DEFAULT_EXPERTS),
        history_len=14,
        horizon=1,
        hidden_size=32,
        num_layers=2,
        dropout=0.2,
        batch_size=64,
        learning_rate=1e-3,
        epochs=100,
        patience=15,
        top_k=1,
        seed=42,
        shap_samples=100,
        experiment_history_lens=tuple(range(1, 16)),
        experiment_hidden_sizes=(32, 64),
        experiment_num_layers=(1, 2),
        experiment_batch_sizes=(32, 64),
        experiment_learning_rates=(1e-4, 1e-3, 1e-2),
        experiment_epochs=50,
        experiment_patience=10,
    )


def main(config: Config):
    if config.horizon != 1 or config.history_len < 1:
        raise ValueError("Use a one-day forecast horizon and a positive history length")
    if not 1 <= config.top_k <= len(config.expert_cols):
        raise ValueError("top_k must be between 1 and the number of experts")
    set_seed(config.seed)
    os.makedirs(config.output_dir, exist_ok=True)
    df = prepare_table(read_table(config.input), config)
    train_rows = split_mask(df[config.date_col], "2017-01-01", "2020-01-01")
    if not train_rows.any():
        raise ValueError("Training period 2017-2019 is empty")
    scale_cols = [*config.weather_cols, *config.expert_cols, config.target_col]
    train_frame = df.loc[train_rows]
    mean = train_frame[scale_cols].mean()
    std = train_frame[scale_cols].std(ddof=0).replace(0, 1.0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    validation_grid = run_validation_grid(df, config, mean, std, device)
    print("Best validation configuration:")
    print(validation_grid.iloc[0].to_string())
    print("Hyperparameter optimization completed.")


if __name__ == "__main__":
    main(build_config())
