"""Zero-retrain diagnostic evaluating existing v1 predictions against uncapped vs. capped-125 test RUL."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

from .metrics import compute_interval_metrics, compute_point_metrics

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
REGIMES = ["local_only", "fedavg", "fedprox", "centralized"]
SEEDS = [42, 101, 202, 303, 404]


def _df_to_md(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in headers) + " |")
    return "\n".join(lines)


def _fmt(vals: List[float], decimals: int = 2, pct: bool = False) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    scale = 100.0 if pct else 1.0
    suf = "%" if pct else ""
    if len(arr) == 0:
        return "N/A"
    if len(arr) == 1:
        return f"{arr[0] * scale:.{decimals}f}{suf}"
    return f"{np.mean(arr) * scale:.{decimals}f}{suf} ± {np.std(arr, ddof=1) * scale:.{decimals}f}{suf}"


def run_diagnostic(preds_dir: Path, out_md: Path) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    pt_rows: List[Dict[str, object]] = []
    iv_rows: List[Dict[str, object]] = []
    pct_above_125: Dict[str, str] = {}

    for reg in REGIMES:
        mu_tag = "_mu0.01" if reg == "fedprox" else ""
        for s in SUBSETS:
            rmse_u, rmse_c, nasa_u, nasa_c = [], [], [], []
            picp_loc_u, picp_loc_c, picp_reg_u, picp_reg_c, mpiw_loc, mpiw_reg = [], [], [], [], [], []
            n_above_list = []
            for sd in SEEDS:
                p = preds_dir / f"{reg}{mu_tag}__point__regnorm__seed{sd}__{s}.npz"
                if not p.exists():
                    continue
                d = np.load(p)
                y_u = d["y_true"].astype(np.float64)
                y_c = np.minimum(y_u, 125.0)
                yp = d["y_pred"].astype(np.float64)
                n_above_list.append(f"{np.sum(y_u > 125)}/{len(y_u)} ({np.mean(y_u > 125)*100:.1f}%)")

                pm_u = compute_point_metrics(y_u, yp)
                pm_c = compute_point_metrics(y_c, yp)
                rmse_u.append(pm_u["test_rmse"])
                rmse_c.append(pm_c["test_rmse"])
                nasa_u.append(pm_u["test_nasa_score"])
                nasa_c.append(pm_c["test_nasa_score"])

                im_loc_u = compute_interval_metrics(y_u, d["local_lower"], d["local_upper"], 0.90)
                im_loc_c = compute_interval_metrics(y_c, d["local_lower"], d["local_upper"], 0.90)
                im_reg_u = compute_interval_metrics(y_u, d["regime_lower"], d["regime_upper"], 0.90)
                im_reg_c = compute_interval_metrics(y_c, d["regime_lower"], d["regime_upper"], 0.90)
                picp_loc_u.append(float(im_loc_u["picp_90"]))
                picp_loc_c.append(float(im_loc_c["picp_90"]))
                picp_reg_u.append(float(im_reg_u["picp_90"]))
                picp_reg_c.append(float(im_reg_c["picp_90"]))
                mpiw_loc.append(float(im_loc_u["mpiw"]))
                mpiw_reg.append(float(im_reg_u["mpiw"]))

            if s not in pct_above_125 and n_above_list:
                pct_above_125[s] = n_above_list[0]

            if rmse_u:
                delta_rmse = float(np.mean(rmse_c) - np.mean(rmse_u))
                pt_rows.append({
                    "Method": reg,
                    "Operator": s,
                    "RMSE (Uncapped)": _fmt(rmse_u, 2),
                    "RMSE (Capped 125)": _fmt(rmse_c, 2),
                    "Delta RMSE": f"{delta_rmse:+.2f}",
                    "NASA (Uncapped)": _fmt(nasa_u, 1),
                    "NASA (Capped 125)": _fmt(nasa_c, 1),
                })
                iv_rows.append({
                    "Method": reg,
                    "Operator": s,
                    "Local PICP (Uncap)": _fmt(picp_loc_u, 1, pct=True),
                    "Local PICP (Cap125)": _fmt(picp_loc_c, 1, pct=True),
                    "Regime PICP (Uncap)": _fmt(picp_reg_u, 1, pct=True),
                    "Regime PICP (Cap125)": _fmt(picp_reg_c, 1, pct=True),
                    "MPIW (Local)": _fmt(mpiw_loc, 1),
                    "MPIW (Regime)": _fmt(mpiw_reg, 1),
                })

    lines = [
        "# v1 Zero-Retrain Cap-125 Diagnostic",
        "",
        "Evaluating existing `results/preds/*.npz` (v1 `CNN_LSTM`, 5 seeds, `use_regime_norm=True`) against **uncapped** NASA ground truth vs. **capped-125** (`min(y_true, 125)`) ground truth.",
        "",
        "## Fraction of Test Engines with True RUL > 125 Cycles",
        "",
    ]
    for s in SUBSETS:
        lines.append(f"- **{s}**: {pct_above_125.get(s, 'N/A')}")
    lines += [
        "",
        "## Point Accuracy: Uncapped vs. Capped-125",
        "",
        _df_to_md(pd.DataFrame(pt_rows)),
        "",
        "## Interval Coverage (PICP@90%): Uncapped vs. Capped-125",
        "",
        _df_to_md(pd.DataFrame(iv_rows)),
        "",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[DIAGNOSTIC SAVED] {out_md}")
    print("\n".join(lines))


if __name__ == "__main__":
    run_diagnostic(Path("results/preds"), Path("results_v2/v1_cap_diagnostic.md"))
