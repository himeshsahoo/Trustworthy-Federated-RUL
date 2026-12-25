# v1 vs. v2 Before-vs-After Comparison (Mean across FD001–FD004, 5 Seeds)

- **v1**: `CNN_LSTM` + MSE + constant LR + `proposed_regime_conformal_local` (evaluated uncapped)
- **v2**: `CNN_BiLSTM_Attn` + Huber(δ=5) + CosineAnnealingLR + z-clip `[-6, 6]` + `pFedAvg` + `horizon_conformal_local` (dual uncapped / capped-125)

| Comparison | v1 RMSE (u) | v2 RMSE (u/c) | dRMSE (u) | v1 NASA (u) | v2 NASA (u/c) | v1 PICP (u) | v2 PICP (u/c) | v1 MPIW | v2 MPIW | dMPIW |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Local-Only | 21.54 | 20.45 / 14.21 | -1.09 | 3654 | 2614 / 804 | 80.9% | 80.3% / 88.3% | 49.4 | 44.1 | -5.3 |
| FedAvg | 21.68 | 21.38 / 15.73 | -0.30 | 3474 | 3322 / 1439 | 83.9% | 83.4% / 90.3% | 56.5 | 52.7 | -3.8 |
| FedProx | 21.77 | 21.53 / 15.80 | -0.25 | 3801 | 3737 / 1487 | 83.3% | 84.0% / 90.6% | 55.9 | 51.9 | -3.9 |
| v1 FedProx -> v2 pFedAvg | 21.77 | 20.96 / 15.38 | -0.81 | 3801 | 3252 / 1415 | 83.3% | 83.7% / 90.3% | 55.9 | 51.9 | -4.0 |
| Centralized | 20.54 | 20.24 / 14.14 | -0.30 | 3122 | 2607 / 863 | 80.8% | 81.2% / 89.3% | 46.5 | 44.3 | -2.1 |
