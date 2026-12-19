# -*- coding: utf-8 -*-
"""Train and evaluate the fixed-configuration flow MoE model."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import future_flow_moe as moe


FIXED_OUTPUT_DIR = os.path.join(moe.PROJECT_DIR, "outputs_fixed")
FIXED_TEST_END = np.datetime64("2022-01-01")


def run_shap(model: nn.Module, x: np.ndarray, feature_names, output_dir: str,
             device: torch.device, n_samples: int):
    """Explain the dense softmax weight of the dynamically selected top-1 expert."""
    try:
        import shap

        n = min(n_samples, len(x))
        if n == 0:
            raise ValueError("No samples available for SHAP analysis")
        background = torch.from_numpy(x[:min(50, n)]).to(device)
        explain = torch.from_numpy(x[:n]).to(device)

        class Top1GateWeight(nn.Module):
            def __init__(self, gate_model):
                super().__init__()
                self.gate_model = gate_model

            def forward(self, sequence):
                hidden, _ = self.gate_model.lstm(sequence)
                logits = self.gate_model.gate(hidden[:, -1, :])
                weights = torch.softmax(logits, dim=1)
                return torch.max(weights, dim=1, keepdim=True).values

        wrapped = Top1GateWeight(model).to(device).eval()
        explainer = shap.GradientExplainer(wrapped, background)
        values = explainer.shap_values(explain)
        if isinstance(values, list):
            signed_values = np.asarray(values[0])
        else:
            signed_values = np.asarray(values)
            if signed_values.ndim == 4:
                signed_values = signed_values[..., 0]
        if signed_values.ndim != 3:
            raise ValueError(f"Unexpected SHAP value shape: {signed_values.shape}")

        flat_values = signed_values.reshape(n, -1)
        flat_features = x[:n].reshape(n, -1)
        names = list(feature_names)
        labels = [f"lag_{i}_{name}" for i in range(x.shape[1]) for name in names]
        values_out = np.mean(np.abs(flat_values), axis=0)
        order = np.argsort(values_out)[::-1][:min(30, len(values_out))]
        pd.DataFrame({"feature": np.asarray(labels)[order], "mean_abs_shap": values_out[order]}).to_csv(
            os.path.join(output_dir, "shap_importance.csv"), index=False)
        category_features = {
            "Weather": [f"lag_{i}_{name}" for i in range(x.shape[1])
                        for name in feature_names if name in moe.DEFAULT_WEATHER],
            "Physical experts": [f"lag_{i}_{name}" for i in range(x.shape[1])
                                 for name in feature_names if name in moe.DEFAULT_EXPERTS],
            "Historical flow": [f"lag_{i}_FlowObs" for i in range(x.shape[1])],
        }
        np.savez_compressed(
            os.path.join(output_dir, "shap_plot_data.npz"),
            feature_values=flat_features,
            shap_values=flat_values,
            feature_names=np.asarray(labels),
            category_features=np.asarray(json.dumps(category_features, ensure_ascii=False)),
        )
        return {"status": "ok", "samples": int(n), "explained_output": "top1_dense_gate_weight"}
    except Exception as exc:
        with open(os.path.join(output_dir, "shap_error.txt"), "w", encoding="utf-8") as handle:
            handle.write(f"{type(exc).__name__}: {exc}\n")
        return {"status": "failed", "error": str(exc)}


def run_four_fold_cv(x: np.ndarray, expert: np.ndarray, y: np.ndarray,
                     dates: np.ndarray, config: moe.Config,
                     device: torch.device) -> pd.DataFrame:
    """Evaluate train, validation, and fixed test data for every fold."""
    development = (dates >= moe.TRAIN_START) & (dates < moe.TEST_START)
    dev_indices = np.flatnonzero(development)
    test_indices = np.flatnonzero((dates >= moe.TEST_START) & (dates < FIXED_TEST_END))
    if len(dev_indices) < config.cv_folds:
        raise ValueError("Not enough train/validation samples for four-fold cross-validation")
    if len(test_indices) == 0:
        raise ValueError("No test samples available for four-fold evaluation")
    splitter = moe.KFold(n_splits=config.cv_folds, shuffle=True, random_state=config.seed)
    fold_rows = []
    prediction_frames = []
    for fold, (train_positions, validation_positions) in enumerate(splitter.split(dev_indices), 1):
        train_indices = dev_indices[train_positions]
        validation_indices = dev_indices[validation_positions]
        fold_model = moe.LSTMGatedPhysicalMoE(
            x.shape[2], len(config.expert_cols), config.hidden_size,
            config.num_layers, config.dropout, config.top_k,
        ).to(device)
        moe.train_model(
            fold_model,
            moe.make_loader(x[train_indices], expert[train_indices], y[train_indices], config.batch_size, True),
            moe.make_loader(x[validation_indices], expert[validation_indices], y[validation_indices], config.batch_size, False),
            device, config,
        )
        split_indices = {
            "train": train_indices,
            "validation": validation_indices,
            "test": test_indices,
        }
        for split_name, indices in split_indices.items():
            score, predictions, _ = moe.evaluate(
                fold_model,
                moe.make_loader(x[indices], expert[indices], y[indices], config.batch_size, False),
                device, config.expert_cols, dates[indices], indices, config.top_k,
            )
            predictions.insert(0, "fold", fold)
            predictions.insert(1, "split", split_name)
            predictions.to_csv(
                os.path.join(config.output_dir, f"fold{fold}_{split_name}_predictions.csv"),
                index=False,
            )
            prediction_frames.append(predictions)
            fold_rows.append({
                "fold": fold,
                "split": split_name,
                "samples": len(indices),
                **score,
            })
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        os.path.join(config.output_dir, "four_fold_predictions.csv"), index=False,
    )
    result = pd.DataFrame(fold_rows)
    result.to_csv(os.path.join(config.output_dir, "four_fold_cv_metrics.csv"), index=False)
    return result


def build_fixed_config() -> moe.Config:
    """Return the single configuration used by this non-tuning run."""
    return moe.Config(
        input=moe.INPUT_FILE,
        output_dir=FIXED_OUTPUT_DIR,
        date_col="Date",
        target_col="FlowObs",
        weather_cols=tuple(moe.DEFAULT_WEATHER),
        expert_cols=tuple(moe.DEFAULT_EXPERTS),
        history_len=13,
        horizon=1,
        hidden_size=32,
        num_layers=2,
        dropout=0.2,
        batch_size=64,
        learning_rate=1e-2,
        epochs=100,
        patience=15,
        top_k=2,
        seed=42,
        shap_samples=100,
        cv_folds=4,
    )


def main(config: moe.Config | None = None) -> None:
    config = config or build_fixed_config()
    if config.history_len < 1 or config.horizon != 1:
        raise ValueError("Use a one-day forecast horizon and a positive history length")
    if not 1 <= config.top_k <= len(config.expert_cols):
        raise ValueError("top_k must be between 1 and the number of experts")
    os.makedirs(config.output_dir, exist_ok=True)
    moe.set_seed(config.seed)

    df = moe.prepare_table(moe.read_table(config.input), config)
    train_rows = moe.split_mask(df[config.date_col], "2017-01-01", "2020-01-01")
    val_rows = moe.split_mask(df[config.date_col], "2020-01-01", "2021-01-01")
    test_rows = moe.split_mask(df[config.date_col], "2021-01-01", "2022-01-01")
    if not train_rows.any() or not val_rows.any() or not test_rows.any():
        raise ValueError("Required train, validation, and test periods are not available")

    scale_cols = [*config.weather_cols, *config.expert_cols, config.target_col]
    train_frame = df.loc[train_rows]
    mean = train_frame[scale_cols].mean()
    std = train_frame[scale_cols].std(ddof=0).replace(0, 1.0)
    x, expert, y, dates, rows = moe.make_samples(df, config, mean, std)

    train = np.array([(date >= moe.TRAIN_START) and (date < moe.VALIDATION_START) for date in dates])
    validation = np.array([(date >= moe.VALIDATION_START) and (date < moe.TEST_START) for date in dates])
    test = np.array([(date >= moe.TEST_START) and (date < FIXED_TEST_END) for date in dates])
    if not train.any() or not validation.any() or not test.any():
        raise ValueError("No sequence samples in one of the requested periods")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cv_metrics = run_four_fold_cv(x, expert, y, dates, config, device)
    model = moe.LSTMGatedPhysicalMoE(
        x.shape[2], len(config.expert_cols), config.hidden_size,
        config.num_layers, config.dropout, config.top_k,
    ).to(device)
    train_loader = moe.make_loader(x[train], expert[train], y[train], config.batch_size, True)
    validation_loader = moe.make_loader(
        x[validation], expert[validation], y[validation], config.batch_size, False,
    )
    history, best_validation_loss = moe.train_model(
        model, train_loader, validation_loader, device, config,
    )

    pd.DataFrame(history).to_csv(
        os.path.join(config.output_dir, "training_history.csv"), index=False,
    )
    torch.save(model.state_dict(), os.path.join(config.output_dir, "best_lstm_gate_moe.pt"))
    with open(os.path.join(config.output_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(moe.asdict(config), handle, ensure_ascii=False, indent=2)

    summary = {"best_validation_loss_nse_log_nse": float(best_validation_loss), "device": str(device)}
    loaders = {
        "train": (x[train], expert[train], y[train], dates[train], rows[train]),
        "validation": (x[validation], expert[validation], y[validation], dates[validation], rows[validation]),
        "test": (x[test], expert[test], y[test], dates[test], rows[test]),
    }
    for split_name, (split_x, split_expert, split_y, split_dates, split_rows) in loaders.items():
        score, result, _ = moe.evaluate(
            model,
            moe.make_loader(split_x, split_expert, split_y, config.batch_size, False),
            device,
            config.expert_cols,
            split_dates,
            split_rows,
            config.top_k,
        )
        result.to_csv(
            os.path.join(config.output_dir, f"{split_name}_predictions.csv"), index=False,
        )
        moe.save_weights_boxplot(
            result[[f"{expert_name}_weight" for expert_name in config.expert_cols]].to_numpy(),
            config.expert_cols, config.output_dir, split_name,
        )
        score["oracle_topk_hit_rate"] = float(result["oracle_topk_hit"].mean() * 100)
        summary[split_name] = score

    cv_summary = {
        "folds": int(config.cv_folds),
        "fold_metrics": cv_metrics.to_dict(orient="records"),
        "metrics_by_split": {},
    }
    for split_name, split_frame in cv_metrics.groupby("split", sort=False):
        cv_summary["metrics_by_split"][split_name] = {
            "mean_rmse": float(split_frame["RMSE"].mean()),
            "std_rmse": float(split_frame["RMSE"].std(ddof=0)),
            "fold_metrics": split_frame.to_dict(orient="records"),
        }
    summary["four_fold_cv"] = cv_summary

    feature_names = [*config.weather_cols, *config.expert_cols, config.target_col]
    summary["shap"] = run_shap(
        model, loaders["test"][0], feature_names,
        config.output_dir, device, config.shap_samples,
    )

    with open(os.path.join(config.output_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
