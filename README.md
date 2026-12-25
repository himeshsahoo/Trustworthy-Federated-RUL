# Trustworthy Federated RUL Prediction on NASA C-MAPSS

Privacy-preserving federated Remaining Useful Life (RUL) prediction with calibrated prediction intervals across the four NASA C-MAPSS turbofan subsets (`FD001`–`FD004`).

## Highlights (v2)
- **Model:** Compact `CNN_BiLSTM_Attn` (`185,538` params, `0.708 MB`, ~`1.21 GB` peak VRAM) with separated `local_norm` (`LayerNorm`) and `local_head` (`MLP`) submodules for personalization.
- **Optimization:** `HuberLoss(delta=5.0)` (with `--loss mse|huber` flag), `AdamW`, `CosineAnnealingLR` across 80 equiv. epochs, gradient clipping `1.0`, and per-cluster training-only z-score normalization clipped to `[-6.0, 6.0]`.
- **Federated Methods:** `local_only`, `fedavg`, `fedprox` (`mu=0.01`), `pfedavg` (backbone-only aggregation), and `centralized`.
- **Uncertainty Quantification:** Deep Ensemble, Quantile Regression (`CNN_BiLSTM_Attn_QR`), Shared/Local/Regime-Aware Split Conformal, and **Horizon-Aware Conformal Calibration** (`horizon_conformal_local` binned into `<30`, `30–80`, `≥80` predicted RUL).
- **Dual Evaluation:** Reports both uncapped and capped-125 (`min(y_true, 125)`) metrics across 5 seeds (`[42, 101, 202, 303, 404]`).

## Key Results (v1 → v2, 5-seed mean across FD001–FD004)
- **RMSE:** `21.77` (`v1 FedProx`) → **`20.96`** uncapped / **`15.38`** capped-125 (`v2 pFedAvg`)
- **NASA PHM08 Score:** `3801` → **`3252`** uncapped / **`1415`** capped-125
- **Communication:** `226.5 MB` (`FedAvg`/`FedProx`) → **`216.0 MB`** (`pFedAvg`)
- **Coverage (`horizon_conformal_local`, capped-125):** `88.8%`–`91.7%` across all four operators (all within `±1.7 pp` of the `90%` target), cutting critical `<30`-cycle interval widths from `42–49` down to `14–20` cycles.

## Repository Structure
- `fed_conformal_rul/` — Core codebase (models, data clients, federated training, conformal calibration, metrics, runner, summary & report generators)
- `results/` — Preserved v1 experiment outputs & figures
- `results_v2/` — v2 experiment outputs, v1 cap-125 diagnostic, v1-vs-v2 comparison tables, and 300 DPI figures
- `Trustworthy_Federated_RUL_Report.docx` — v1 report
- `Trustworthy_Federated_RUL_Report_v2.docx` — v2 report

## Quick Start
Place the NASA C-MAPSS files under `data/CMAPSSData/`, then run:

```bash
python -m fed_conformal_rul.run_experiments --smoke-test --results-dir results_v2 --arch cnn_bilstm_attn --loss huber
python -m fed_conformal_rul.run_experiments --results-dir results_v2 --arch cnn_bilstm_attn --loss huber --rounds 40 --local-epochs 2 --mu 0.01 --z-clip 6.0
python -m fed_conformal_rul.summarize_results --results-dir results_v2 --v1-results-csv results/raw_results.csv --target-regime pfedavg
python -m fed_conformal_rul.generate_docx_report_v2
```
