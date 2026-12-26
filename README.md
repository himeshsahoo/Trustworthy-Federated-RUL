# Trustworthy Federated RUL Prediction

This repository implements and evaluates **privacy-preserving, federated Remaining Useful Life (RUL) prediction** on the NASA C-MAPSS turbofan engine benchmark. Each of the four C-MAPSS subsets (`FD001`–`FD004`) is treated as an independent operator/client: raw engine data remains local, and only model updates or privacy-preserving conformal summaries are exchanged.

The project compares local-only training, FedAvg, FedProx, personalized FedAvg (`pFedAvg`), and centralized training. It also evaluates several uncertainty-quantification methods, including split conformal prediction with shared, local, operating-regime-aware, and RUL-horizon-aware calibration.

## Why this project is relevant

- **Predictive maintenance:** estimates the number of cycles remaining before turbofan failure.
- **Federated learning:** enables operators to collaborate without sharing raw sensor histories.
- **Personalization:** keeps operator-specific normalization and prediction-head parameters in pFedAvg.
- **Trustworthy uncertainty:** provides 90% prediction intervals instead of point estimates only.
- **Reproducibility:** uses fixed seeds, engine-wise data splits, resumable runs, and saved predictions/results.

## Project overview

```text
NASA C-MAPSS operator data
        |
        v
Per-client 50-cycle windows
        |
        v
CNN-BiLSTM-Attention model
        |
        +--> Point prediction (Huber/MSE)
        |
        +--> Quantile prediction (q05, q50, q95)
        |
        v
Federated training or baseline
        |
        v
Conformal / ensemble interval calibration
        |
        v
RMSE, NASA score, PICP@90%, MPIW, and coverage-gap evaluation
```

## Federated methods

| Method | Description |
|---|---|
| `local_only` | Independently trains an operator model using only local data. |
| `centralized` | Upper-bound baseline that pools all operators' data for training. |
| `fedavg` | Weighted aggregation of all model parameters after local rounds. |
| `fedprox` | FedAvg-style aggregation with a proximal term (`mu = 0.01` by default). |
| `pfedavg` | Aggregates only the shared CNN/BiLSTM/attention backbone; `local_norm` and `local_head` remain personalized to each operator. |

## Model and training configuration

The default v2 architecture is `CNN_BiLSTM_Attn`:

- 1D convolution followed by ReLU and dropout
- Two-layer bidirectional LSTM
- Temporal attention pooling
- Operator-specific `LayerNorm`
- Operator-specific MLP prediction head
- Approximately **185,538 parameters** and **0.708 MB** in float32

Default training settings:

- Huber loss with `delta=5.0`
- AdamW with learning-rate `1e-3`
- Cosine annealing to `1e-5`
- Gradient clipping at `1.0`
- 40 federated rounds
- 2 local epochs per round
- Batch size 256
- Five seeds: 42, 101, 202, 303, 404
- Piecewise RUL target capped at 125 cycles

## Data preprocessing and leakage control

The loader in `fed_conformal_rul/data_clients.py`:

- Uses the 14 universally informative sensors across FD001–FD004.
- Creates 50-cycle sensor windows with stride 1.
- Splits each operator's training engines into 65% train, 15% validation, and 20% calibration.
- Fits normalization only on local training engines.
- Uses KMeans operating-condition clusters for FD002 and FD004 (`k=6`) and one regime for FD001 and FD003 (`k=1`).
- Clips normalized features to `[-6, 6]` by default.
- Uses uncapped NASA RUL values as the test targets.

This engine-wise splitting prevents cycles from the same engine appearing across train, validation, calibration, or test subsets.

## Uncertainty quantification

The project reports several interval methods:

| UQ method | Approach |
|---|---|
| Deep ensemble | Mean ± 1.645 standard deviations across seed models |
| Quantile regression | Direct `[q05, q50, q95]` interval from a quantile model |
| Shared conformal | Privacy-preserving histogram-only aggregation of calibration scores |
| Local conformal | Operator-specific marginal split-conformal quantile |
| Regime conformal | Local conformal quantiles conditioned on operating cluster |
| Horizon conformal | Local conformal quantiles conditioned on predicted RUL horizon: `<30`, `30–80`, or `>=80` |

Prediction intervals are sanitized so that:

- The lower bound is not greater than the point prediction.
- The upper bound is not less than the point prediction.
- RUL values remain non-negative.

## Evaluation metrics

Results include both uncapped NASA targets and capped-125 targets, where `y_true_capped = min(y_true, 125)`.

- **RMSE:** root mean squared error
- **MAE:** mean absolute error
- **NASA PHM08 score:** asymmetric early/late prediction penalty
- **PICP@90%:** proportion of targets inside the 90% interval
- **Coverage gap:** PICP minus the 90% target
- **MPIW:** mean prediction interval width
- **Per-horizon coverage:** coverage and width in `<30`, `30–80`, and `>=80` predicted-RUL zones
- **Communication:** cumulative federated model communication in MB

The capped-125 view is useful because C-MAPSS training RUL is piecewise capped at 125 cycles, while some original test targets extend beyond 125.

## Key v1-to-v2 results

Across FD001–FD004 with five seeds:

| Comparison | Mean RMSE (uncapped) | Mean RMSE (capped-125) | Mean NASA score (uncapped) | Mean NASA score (capped-125) |
|---|---:|---:|---:|---:|
| v1 FedProx | 21.77 | — | 3801 | — |
| v2 pFedAvg | **20.96** | **15.38** | **3252** | **1415** |

Additional v2 observations:

- The capped-125 horizon-aware conformal coverage is within about ±1.7 percentage points of the 90% target for every operator.
- Horizon-aware calibration reduces critical `<30`-cycle interval widths relative to older interval methods.
- pFedAvg reduces communication from 226.5 MB for FedAvg/FedProx to 216.0 MB in the current experiment configuration.

See the detailed tables in:

- [`results_v2/summary_point_table.md`](results_v2/summary_point_table.md)
- [`results_v2/summary_interval_table.md`](results_v2/summary_interval_table.md)
- [`results_v2/summary_v1_vs_v2.md`](results_v2/summary_v1_vs_v2.md)
- [`results_v2/v1_cap_diagnostic.md`](results_v2/v1_cap_diagnostic.md)

## Repository structure

| Path | Purpose |
|---|---|
| `fed_conformal_rul/data_clients.py` | C-MAPSS loading, engine-wise splits, windows, normalization, and operating clusters |
| `fed_conformal_rul/models.py` | CNN-LSTM and CNN-BiLSTM-attention point/quantile architectures |
| `fed_conformal_rul/federated.py` | Local, centralized, FedAvg, FedProx, pFedAvg, and prediction loops |
| `fed_conformal_rul/calibration.py` | Conformal, ensemble, quantile, and horizon-aware interval methods |
| `fed_conformal_rul/metrics.py` | RMSE, NASA score, coverage, width, and horizon metrics |
| `fed_conformal_rul/run_experiments.py` | Resumable five-seed experiment runner |
| `fed_conformal_rul/summarize_results.py` | Point, interval, comparison, and figure generation |
| `fed_conformal_rul/generate_docx_report_v2.py` | Generates the v2 DOCX report |
| `results/` | Preserved v1 outputs |
| `results_v2/` | v2 tables, raw results, predictions, diagnostics, and figures |

## Interactive demo

The repository includes a Streamlit demo for visualizing saved v2 predictions:

- Compare point accuracy and interval coverage across C-MAPSS operators.
- Screen test engines in a step-by-step playback simulation.
- Explore horizon-aware 90% conformal intervals in critical, mid-life, and early-life zones.
- Compare federated methods and communication cost.

Install the demo dependencies:

```bash
pip install -r requirements-demo.txt
```

Start the app:

```bash
streamlit run demo_app.py
```

The demo is a visualization of existing `results_v2/preds/` outputs; it does not retrain or download a model.

## Setup

### 1. Dataset

Place the NASA C-MAPSS text files in `data/CMAPSSData/`.

Required files:

```text
train_FD001.txt ... train_FD004.txt
test_FD001.txt  ... test_FD004.txt
RUL_FD001.txt   ... RUL_FD004.txt
```

### 2. Python environment

Create a virtual environment and install the required stack:

```bash
python -m venv .venv
```

PowerShell activation:

```powershell
.venv\Scripts\Activate.ps1
```

Install CUDA-enabled PyTorch and supporting packages:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy pandas scikit-learn matplotlib python-docx
```

The experiment runner is intentionally **CUDA-only** and does not fall back to CPU. Verify that `torch.cuda.is_available()` returns `True` before running experiments.

## Reproduce the experiments

### Smoke test

Run a one-round pFedAvg/quantile smoke test and CUDA/VRAM checks:

```bash
python -m fed_conformal_rul.run_experiments --smoke-test --results-dir results_v2 --arch cnn_bilstm_attn --loss huber
```

### Full v2 run

```bash
python -m fed_conformal_rul.run_experiments --results-dir results_v2 --arch cnn_bilstm_attn --loss huber --rounds 40 --local-epochs 2 --mu 0.01 --z-clip 6.0
```

Experiment runs are resumable: completed configuration keys are tracked in `completed_configs.json`, and completed configurations are skipped on rerun.

Useful overrides:

```text
--seeds 42 101 202 303 404
--arch cnn_lstm
--loss mse
--batch-size 256
--data-dir data/CMAPSSData
--rounds 40
--local-epochs 2
--mu 0.01
--z-clip 6.0
```

## Generate summaries and reports

Create Markdown/CSV summaries and 300-DPI figures:

```bash
python -m fed_conformal_rul.summarize_results --results-dir results_v2 --v1-results-csv results/raw_results.csv --target-regime pfedavg
```

Generate the v2 Word report:

```bash
python -m fed_conformal_rul.generate_docx_report_v2
```

The existing reports are:

- [`Trustworthy_Federated_RUL_Report.docx`](Trustworthy_Federated_RUL_Report.docx)
- [`Trustworthy_Federated_RUL_Report_v2.docx`](Trustworthy_Federated_RUL_Report_v2.docx)

## Reproducibility notes

- Seeds control Python, NumPy, and PyTorch random number generators.
- cuDNN deterministic mode is enabled.
- Operator-specific normalization and model state are not shared.
- Raw residuals are not needed for shared-conformal histogram calibration.
- Full and smoke-test predictions are stored under `preds/` and `smoke_test/`.
