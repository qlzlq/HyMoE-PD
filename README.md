# HyMoE-PD | Physics–data-driven mixture of experts for daily streamflow prediction

We provide the research code accompanying **A hybrid mixture-of-experts framework with LSTM-gated, seasonally calibrated hydrological models for daily streamflow prediction**. Our framework combines flood-season and non-flood-season Xin’anjiang (XAJ) and HBV simulations with an LSTM gating network and sparse top-k weighting. We investigate the Lianjiang River basin using daily observations for 2017–2021.

## Installation

Python 3.11 is recommended; the source was developed with Python 3.11.4. Install dependencies in an isolated environment:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Repository layout

| Directory | Contents |
|---|---|
| `preprocessing/` | Descriptive statistics, hydrological input preprocessing and Hargreaves ET0 calculation |
| `physical_models/src/` | XAJ and HBV, window-based metrics, genetic algorithm (GA) calibration |
| `hymoe/` | LSTM gate, hyperparameter search, fixed-model training, metrics, SHAP and analysis |
| `configs/` | Top-1 to Top-4 experiment settings, with portable file paths |
| `example_data/` | Real 30-day example inputs and expert parameters selected for this study |
| `figures/` | Paper figure production and evaluation scripts |

## Data availability

We provide 30 consecutive days of real example data, from 1 to 30 June 2021, in `example_data/`. The `weather.csv` file contains hydrometeorological observations, `hbv.csv` and `xaj.csv` contain the corresponding physical-model inputs, `moe.csv` contains date-aligned mixture-of-experts inputs, and `parameters.json` contains the four physical-expert parameter sets. The complete study dataset covers 2017–2021 and is confidential.

### Model input

Place a date-aligned workbook at `hymoe/MOEData.xlsx` (first sheet), or supply a CSV/Excel path. Required columns are:

```text
Date,Precip,Temp,ET0,FlowObs,Hbv410x-0,Hbv410fx-1,Xaj410x-2,Xaj410fx-3
```

The expert columns represent HBV flood/non-flood and XAJ flood/non-flood respectively, using the same order as the saved configurations. Inputs must be daily, chronologically aligned and include the required 2017–2021 periods. Target-day expert simulations are supplied externally. For operational forecasts, target-day forcings must be available at issuance. `oracle_*` metrics use observed discharge solely for retrospective diagnostics.

## Reproduce the experiments

### 1. Prepare inputs and calibrate physical experts

Run preprocessing commands from `preprocessing/` (the files listed below are local inputs):

```bash
cd preprocessing
python 2preprocess_data.py
python 3compute_et0.py --input 2preprocess.xlsx --output et0.csv
python 1describe_stats.py --input data.csv --output descriptive_stats.csv
cd ..
```

The physical-model scripts read `physical_models/src/data/hbvdata.xlsx`, `xajdata.xlsx` and `params.xlsx`. We calibrate the four experts using the genetic algorithm in pymoo with a population of 60, 60 generations, and seed 2026. We use 2017–2019 for calibration and 2020–2021 for validation. Set `MODEL_NAME` and select the corresponding flood-season or non-flood-season windows in `GA_calibration.py`, then run the script for each expert from `physical_models/`.

```bash
cd physical_models
python src/GA_calibration.py
cd ..
```

We construct `MOEData.xlsx` by aligning the four expert simulations with the weather and observed discharge columns above. We avoid using future observations for training and normalization.

### 2. Search configurations and train the gate

For the original grid search, run `python hymoe/future_flow_moe.py`. Its configuration is in `build_config()` and can take the input path from `HYMOE_INPUT`.

For a saved fixed configuration, run from the repository root:

```bash
python run_experiment.py --config configs/top1.json
python run_experiment.py --config configs/top2.json
python run_experiment.py --config configs/top3.json
python run_experiment.py --config configs/top4.json
```

We compare Top-1 to Top-4 with a fixed one-day forecast horizon, 13-day input history, 32 hidden units, two LSTM layers, batch size 64, and learning rate 0.01. Our grid search spans history lengths 1–15, hidden sizes 32 and 64, layer counts 1 and 2, batch sizes 32 and 64, and learning rates 0.0001, 0.001 and 0.01.

We use 2017–2019 for training, 2020 for validation and 2021 for testing. We use shuffled KFold for four-fold evaluation during the development period. 

The fixed runner saves predictions, history, evaluation metrics, model state, effective configuration and SHAP files when dependencies and inputs are available.

### 3. Generate the paper figures

Run the following from `figures/` after preparing the inputs expected by the scripts.

```bash
cd figures
python figure_4/plot_experts.py
python figure_5/plot_stats.py
python figure_6/heatmap_validation_loss.py
python figure_7/plot_topk_pie.py
python figure_8/SHAP.py
python figure_9/plot_combined_raincloud_heatmap.py
python figure_10/plot_figure_2panels.py
```

For Figures 4–5, place `ExpertsResult.xlsx` in their corresponding figure directories. For Figure 6, use `validation_loss_by_config.csv` from the grid search. Figure 7 reads the `top{k}_fold{fold}_test.csv` files (k and fold range from 1 to 4),`figure_8/SHAP.py` expects the `shap_plot_data.npz` file in `figure_8/` by default or a directory set with `SHAP_OUTPUT_DIR`.  Figure 9 reads the corresponding Top-2 fold files and `MOEData.xlsx`, and the comprehensive analysis reads `four_fold_predictions.csv` in `figure_10/`. The fixed experiment runner names its test output `fold{fold}_test_predictions.csv`; copy or rename those files to match the expected plotting inputs.

## Validation

We evaluated HyMoE-PD on the independent 2021 test period by averaging the predictions from the four cross-validation folds for each common date. Compared with HBV1 (the non-flood-season HBV expert with the lowest annual RMSE among the four individual experts), HyMoE-PD reduced RMSE from 140.89 to 123.51 m³/s (**12.33%**) and MAE from 75.27 to 58.44 m³/s (**22.36%**). KGE increased from 0.744 to 0.856, and NSE increased from 0.785 to 0.835.

| Model | r | RMSE (m³/s) | MAE (m³/s) | MAPE (%) | KGE | NSE |
|---|---:|---:|---:|---:|---:|---:|
| HyMoE-PD | 0.923 | 123.51 | 58.44 | 43.81 | 0.856 | 0.835 |
| HBV1 | 0.908 | 140.89 | 75.27 | 91.93 | 0.744 | 0.785 |
| Mean (equal-weight ensemble) | 0.905 | 157.76 | 85.26 | 73.42 | 0.677 | 0.730 |
| Seasonal (seasonal averaging) | 0.875 | 190.92 | 99.81 | 100.41 | 0.593 | 0.605 |

Our model achieved flood-season RMSE and MAE values of 162.96 and 85.30 m³/s, respectively, and non-flood-season values of 59.21 and 30.52 m³/s. These results show that dynamically integrating complementary physical experts improves daily streamflow prediction relative to the best annual individual expert and the two fixed averaging baselines.

## Attribution and copyright

The copyright of the Xin’anjiang (XAJ) model belongs to Hohai University. Our HBV model source is based on an implementation from [VT-Hydroinformatics](https://github.com/VT-Hydroinformatics/16-Intro-Modeling-HBV/tree/master/HBV). We retain the original source and attribution comments.
