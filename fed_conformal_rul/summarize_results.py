"""Generate paper-ready v2 Markdown/CSV summary tables, v1-vs-v2 comparison, and 300 DPI figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
REGIMES = ["local_only", "fedavg", "fedprox", "pfedavg", "centralized"]
REGIME_LABELS = {
    "local_only": "Local-Only",
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "pfedavg": "pFedAvg",
    "centralized": "Centralized",
}
UQ_ORDER = [
    "deep_ensemble",
    "quantile_regression",
    "plain_conformal_shared",
    "plain_conformal_local",
    "proposed_regime_conformal_local",
    "horizon_conformal_local",
    "horizon_conformal_last_cycle",
]
UQ_LABELS = {
    "deep_ensemble": "Deep Ensemble",
    "quantile_regression": "Quantile Reg.",
    "plain_conformal_shared": "Shared Conf.",
    "plain_conformal_local": "Local Conf.",
    "proposed_regime_conformal_local": "Regime Conf.",
    "horizon_conformal_local": "Horizon Conf.",
    "horizon_conformal_last_cycle": "Horizon (Last-Cyc)",
}
ZONE_ORDER = ["<30", "30-80", ">=80"]


def _fmt_mean_std(vals: np.ndarray, decimals: int = 2, pct: bool = False) -> str:
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return "N/A"
    scale = 100.0 if pct else 1.0
    suf = "%" if pct else ""
    mu = np.mean(vals) * scale
    if len(vals) == 1:
        return f"{mu:.{decimals}f}{suf}"
    sd = np.std(vals, ddof=1) * scale
    return f"{mu:.{decimals}f}{suf} ± {sd:.{decimals}f}{suf}"


def _df_to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in headers) + " |")
    return "\n".join(lines)


def build_point_table(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    sub = df[(df["model_type"] == "point") & (df["uq_method"] == "plain_conformal_local")].copy()
    rows: List[Dict[str, object]] = []
    for reg in REGIMES:
        r_df = sub[sub["regime"] == reg]
        if r_df.empty:
            continue
        row: Dict[str, object] = {"Method": REGIME_LABELS[reg]}
        for s in SUBSETS:
            op = r_df[r_df["operator"] == s]
            row[f"{s} RMSE (u/c)"] = (
                f"{op['rmse_uncapped'].mean():.2f} / {op['rmse_capped'].mean():.2f}"
            )
            row[f"{s} NASA (u/c)"] = (
                f"{op['nasa_uncapped'].mean():.0f} / {op['nasa_capped'].mean():.0f}"
            )
        row["Mean RMSE (u/c)"] = f"{r_df['rmse_uncapped'].mean():.2f} / {r_df['rmse_capped'].mean():.2f}"
        row["Comm (MB)"] = f"{r_df['comm_mb_total'].mean():.1f}"
        rows.append(row)

    table_df = pd.DataFrame(rows)
    table_df.to_csv(out_dir / "summary_point_table.csv", index=False)
    (out_dir / "summary_point_table.md").write_text(_df_to_markdown(table_df) + "\n", encoding="utf-8")
    return table_df


def build_interval_table(df: pd.DataFrame, out_dir: Path, target_regime: str = "pfedavg") -> pd.DataFrame:
    sub = df[df["regime"] == target_regime].copy()
    rows: List[Dict[str, object]] = []
    for uq in UQ_ORDER:
        u_df = sub[sub["uq_method"] == uq]
        if u_df.empty:
            continue
        for s in SUBSETS:
            op = u_df[u_df["operator"] == s]
            z_summary = {}
            for zname in ZONE_ORDER:
                ps, ws = [], []
                for jstr in op["zone_metrics_capped_json"].dropna():
                    parsed = json.loads(jstr)
                    if zname in parsed and not np.isnan(parsed[zname]["picp_90"]):
                        ps.append(parsed[zname]["picp_90"] * 100.0)
                        ws.append(parsed[zname]["mpiw"])
                if ps:
                    z_summary[zname] = f"{np.mean(ps):.0f}%({np.mean(ws):.0f})"
                else:
                    z_summary[zname] = "N/A"

            rows.append({
                "UQ Method": UQ_LABELS[uq],
                "Operator": s,
                "PICP@90% (u)": _fmt_mean_std(op["picp90_uncapped"].values, 1, pct=True),
                "PICP@90% (c125)": _fmt_mean_std(op["picp90_capped"].values, 1, pct=True),
                "Gap (c125)": _fmt_mean_std(op["coverage_gap_capped"].values, 1, pct=True),
                "MPIW": _fmt_mean_std(op["mpiw"].values, 1),
                "<30": z_summary["<30"],
                "30-80": z_summary["30-80"],
                ">=80": z_summary[">=80"],
                "Cal (s)": f"{op['cal_time_sec'].mean():.4f}",
            })

    table_df = pd.DataFrame(rows)
    table_df.to_csv(out_dir / "summary_interval_table.csv", index=False)
    (out_dir / "summary_interval_table.md").write_text(_df_to_markdown(table_df) + "\n", encoding="utf-8")
    return table_df


def build_v1_vs_v2_table(v1_csv: Path, v2_df: pd.DataFrame, out_dir: Path, target_regime: str = "pfedavg") -> str:
    if not v1_csv.exists():
        text = "# v1 vs v2 Comparison\n\nv1 results file not found.\n"
        (out_dir / "summary_v1_vs_v2.md").write_text(text, encoding="utf-8")
        return text

    v1 = pd.read_csv(v1_csv)
    v1_pt = v1[(v1["model_type"] == "point") & (v1["use_regime_norm"] == True) & (v1["uq_method"] == "proposed_regime_conformal_local")]
    v2_pt = v2_df[(v2_df["model_type"] == "point") & (v2_df["uq_method"] == "horizon_conformal_local")]

    rows: List[Dict[str, object]] = []
    # Compare v1 FedProx (best v1 FL) vs v2 target_regime (pFedAvg) and also matched regimes
    pairs = [
        ("local_only", "local_only", "Local-Only"),
        ("fedavg", "fedavg", "FedAvg"),
        ("fedprox", "fedprox", "FedProx"),
        ("fedprox", "pfedavg", "v1 FedProx -> v2 pFedAvg"),
        ("centralized", "centralized", "Centralized"),
    ]
    for r1, r2, label in pairs:
        d1 = v1_pt[v1_pt["regime"] == r1]
        d2 = v2_pt[v2_pt["regime"] == r2]
        if d1.empty or d2.empty:
            continue
        rmse1 = d1["test_rmse"].mean()
        rmse2_u = d2["rmse_uncapped"].mean()
        rmse2_c = d2["rmse_capped"].mean()
        nasa1 = d1["test_nasa_score"].mean()
        nasa2_u = d2["nasa_uncapped"].mean()
        nasa2_c = d2["nasa_capped"].mean()
        picp1 = d1["picp_90"].mean() * 100.0
        picp2_u = d2["picp90_uncapped"].mean() * 100.0
        picp2_c = d2["picp90_capped"].mean() * 100.0
        mpiw1 = d1["mpiw"].mean()
        mpiw2 = d2["mpiw"].mean()
        rows.append({
            "Comparison": label,
            "v1 RMSE (u)": f"{rmse1:.2f}",
            "v2 RMSE (u/c)": f"{rmse2_u:.2f} / {rmse2_c:.2f}",
            "dRMSE (u)": f"{rmse2_u - rmse1:+.2f}",
            "v1 NASA (u)": f"{nasa1:.0f}",
            "v2 NASA (u/c)": f"{nasa2_u:.0f} / {nasa2_c:.0f}",
            "v1 PICP (u)": f"{picp1:.1f}%",
            "v2 PICP (u/c)": f"{picp2_u:.1f}% / {picp2_c:.1f}%",
            "v1 MPIW": f"{mpiw1:.1f}",
            "v2 MPIW": f"{mpiw2:.1f}",
            "dMPIW": f"{mpiw2 - mpiw1:+.1f}",
        })

    md = (
        "# v1 vs. v2 Before-vs-After Comparison (Mean across FD001–FD004, 5 Seeds)\n\n"
        "- **v1**: `CNN_LSTM` + MSE + constant LR + `proposed_regime_conformal_local` (evaluated uncapped)\n"
        "- **v2**: `CNN_BiLSTM_Attn` + Huber(δ=5) + CosineAnnealingLR + z-clip `[-6, 6]` + `pFedAvg` + `horizon_conformal_local` (dual uncapped / capped-125)\n\n"
        + _df_to_markdown(pd.DataFrame(rows))
        + "\n"
    )
    (out_dir / "summary_v1_vs_v2.md").write_text(md, encoding="utf-8")
    return md


def make_figures(df: pd.DataFrame, fig_dir: Path, target_regime: str = "pfedavg") -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8,
        "figure.dpi": 300,
    })
    palette = ["#4C72B0", "#DD8452", "#55A868", "#9467BD", "#C44E52", "#8C564B", "#17BECF"]
    x = np.arange(len(SUBSETS))

    # Figure 1: Grouped RMSE comparison (local_only, fedavg, fedprox, pfedavg, centralized)
    sub_pt = df[(df["model_type"] == "point") & (df["uq_method"] == "plain_conformal_local")]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), sharey=False)
    for ax, col, title in (
        (axes[0], "rmse_uncapped", "Uncapped NASA Test RUL"),
        (axes[1], "rmse_capped", "Capped-125 Test RUL"),
    ):
        width = 0.16
        for i, reg in enumerate(REGIMES):
            means, stds = [], []
            for s in SUBSETS:
                vals = sub_pt[(sub_pt["regime"] == reg) & (sub_pt["operator"] == s)][col].values
                means.append(np.mean(vals) if len(vals) else 0.0)
                stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
            ax.bar(x + (i - 2.0) * width, means, width, yerr=stds, capsize=2.5,
                   label=REGIME_LABELS[reg], color=palette[i], edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(SUBSETS)
        ax.set_ylabel("Test RMSE (cycles, lower is better)")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.01), frameon=True)
    fig.suptitle("v2 Per-Operator Test RMSE: Local vs. Federated vs. pFedAvg vs. Centralized (5 Seeds)", y=1.08)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_rmse_by_operator.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Coverage vs 90% target (side-by-side uncapped vs capped-125)
    sub_uq = df[df["regime"] == target_regime]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), sharey=True)
    width = 0.115
    for ax, col, title in (
        (axes[0], "picp90_uncapped", "Uncapped Test RUL"),
        (axes[1], "picp90_capped", "Capped-125 Test RUL"),
    ):
        for i, uq in enumerate(UQ_ORDER):
            means, stds = [], []
            for s in SUBSETS:
                vals = sub_uq[(sub_uq["uq_method"] == uq) & (sub_uq["operator"] == s)][col].values * 100.0
                means.append(np.mean(vals) if len(vals) else 0.0)
                stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
            ax.bar(x + (i - 3.0) * width, means, width, yerr=stds, capsize=2,
                   label=UQ_LABELS[uq], color=palette[i], edgecolor="black", linewidth=0.4)
        ax.axhline(90.0, color="crimson", linestyle="--", linewidth=1.6, label="90% Target")
        ax.axhspan(85.0, 95.0, color="crimson", alpha=0.06)
        ax.set_xticks(x)
        ax.set_xticklabels(SUBSETS)
        ax.set_ylim(0, 108)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Empirical Coverage PICP@90% (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04), frameon=True)
    fig.suptitle(f"Coverage vs. 90% Target: Uncapped vs. Capped-125 ({REGIME_LABELS[target_regime]}, 5 Seeds)", y=1.12)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_coverage_vs_target.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Coverage vs MPIW trade-off (capped-125)
    fig, axes = plt.subplots(1, 4, figsize=(13.8, 3.7), sharey=True)
    for ax, s in zip(axes, SUBSETS):
        for i, uq in enumerate(UQ_ORDER):
            op = sub_uq[(sub_uq["uq_method"] == uq) & (sub_uq["operator"] == s)]
            if op.empty:
                continue
            marker = "*" if uq == "horizon_conformal_local" else "o"
            size = 210 if uq == "horizon_conformal_local" else 95
            ax.scatter(
                op["mpiw"].mean(),
                op["picp90_capped"].mean() * 100.0,
                s=size,
                marker=marker,
                color=palette[i],
                edgecolor="black",
                linewidth=0.7,
                label=UQ_LABELS[uq],
                zorder=5 if uq == "horizon_conformal_local" else 3,
            )
        ax.axhline(90.0, color="crimson", linestyle="--", linewidth=1.2)
        ax.set_title(s)
        ax.set_xlabel("MPIW (cycles)")
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0].set_ylabel("PICP@90% Capped-125 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.05), frameon=True)
    fig.suptitle(f"Coverage vs. Interval Width (MPIW) Trade-off ({REGIME_LABELS[target_regime]})", y=1.14)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_coverage_vs_mpiw.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Per-zone (<30, 30-80, >=80) MPIW & PICP comparing Local Conf vs Horizon Conf
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.2), sharex=True)
    cmp_methods = [
        ("plain_conformal_local", "Local Conf.", "#4C72B0"),
        ("horizon_conformal_local", "Horizon Conf.", "#C44E52"),
    ]
    zx = np.arange(len(ZONE_ORDER))
    bw = 0.34
    for col_idx, s in enumerate(SUBSETS):
        ax_w = axes[0, col_idx]
        ax_c = axes[1, col_idx]
        for m_idx, (uq, label, color) in enumerate(cmp_methods):
            op = sub_uq[(sub_uq["uq_method"] == uq) & (sub_uq["operator"] == s)]
            w_means, c_means = [], []
            for zname in ZONE_ORDER:
                ws, cs = [], []
                for jstr in op["zone_metrics_capped_json"].dropna():
                    parsed = json.loads(jstr)
                    if zname in parsed and not np.isnan(parsed[zname]["picp_90"]):
                        ws.append(parsed[zname]["mpiw"])
                        cs.append(parsed[zname]["picp_90"] * 100.0)
                w_means.append(np.mean(ws) if ws else 0.0)
                c_means.append(np.mean(cs) if cs else 0.0)
            ax_w.bar(zx + (m_idx - 0.5) * bw, w_means, bw, color=color, edgecolor="black", linewidth=0.5, label=label)
            ax_c.bar(zx + (m_idx - 0.5) * bw, c_means, bw, color=color, edgecolor="black", linewidth=0.5, label=label)
        ax_w.set_title(s)
        ax_w.grid(axis="y", linestyle="--", alpha=0.35)
        ax_c.axhline(90.0, color="crimson", linestyle="--", linewidth=1.2)
        ax_c.set_ylim(0, 108)
        ax_c.set_xticks(zx)
        ax_c.set_xticklabels(ZONE_ORDER)
        ax_c.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0, 0].set_ylabel("Zone MPIW (cycles)")
    axes[1, 0].set_ylabel("Zone PICP@90% c125 (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01), frameon=True)
    fig.suptitle(f"Per-Zone (<30, 30–80, ≥80) Interval Width & Coverage ({REGIME_LABELS[target_regime]})", y=1.06)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_horizon_zone_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def detect_anomalies(df: pd.DataFrame, target_regime: str = "pfedavg") -> List[str]:
    notes: List[str] = []
    sub_pt = df[(df["model_type"] == "point") & (df["uq_method"] == "plain_conformal_local")]
    for s in SUBSETS:
        loc = sub_pt[(sub_pt["regime"] == "local_only") & (sub_pt["operator"] == s)]["rmse_capped"].mean()
        pf = sub_pt[(sub_pt["regime"] == target_regime) & (sub_pt["operator"] == s)]["rmse_capped"].mean()
        if not np.isnan(loc) and not np.isnan(pf) and pf > loc:
            notes.append(f"{REGIME_LABELS[target_regime]} capped-125 RMSE ({pf:.2f}) did not beat Local-Only ({loc:.2f}) on {s}.")

    sub_h = df[(df["regime"] == target_regime) & (df["uq_method"] == "horizon_conformal_local")]
    for s in SUBSETS:
        cov_c = sub_h[sub_h["operator"] == s]["picp90_capped"].mean()
        if not np.isnan(cov_c) and abs(cov_c - 0.90) > 0.05:
            notes.append(f"horizon_conformal_local capped-125 coverage on {s} is {cov_c*100:.1f}% (gap {(cov_c-0.90)*100:+.1f} pp > 5 pp).")
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize v2 C-MAPSS federated conformal results.")
    parser.add_argument("--results-dir", type=str, default="results_v2")
    parser.add_argument("--v1-results-csv", type=str, default="results/raw_results.csv")
    parser.add_argument("--target-regime", type=str, default="pfedavg")
    args = parser.parse_args()

    out_dir = Path(args.results_dir)
    df = pd.read_csv(out_dir / "raw_results.csv")
    pt_df = build_point_table(df, out_dir)
    iv_df = build_interval_table(df, out_dir, target_regime=args.target_regime)
    v1v2_md = build_v1_vs_v2_table(Path(args.v1_results_csv), df, out_dir, target_regime=args.target_regime)
    make_figures(df, out_dir / "figures", target_regime=args.target_regime)

    print("\n" + v1v2_md)
    print("\n=== POINT PREDICTION SUMMARY (v2) ===")
    print(_df_to_markdown(pt_df))
    print("\n=== INTERVAL / CALIBRATION SUMMARY (v2) ===")
    print(_df_to_markdown(iv_df))
    anomalies = detect_anomalies(df, target_regime=args.target_regime)
    print("\n=== ANOMALY CHECK ===")
    if anomalies:
        for a in anomalies:
            print(" -", a)
    else:
        print(" - None detected.")


if __name__ == "__main__":
    main()
