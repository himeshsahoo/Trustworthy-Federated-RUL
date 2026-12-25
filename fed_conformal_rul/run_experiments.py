"""Resumable 5-seed v2 experiment runner for Trustworthy Federated RUL Prediction on C-MAPSS."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from .calibration import (
    ALPHA,
    NOMINAL_COVERAGE,
    calibrate_horizon_aware_local,
    calibrate_plain_local,
    calibrate_regime_aware_local,
    deep_ensemble_intervals,
    qr_direct_intervals,
    sanitize_intervals,
    shared_conformal_from_histograms,
)
from .data_clients import OperatorClient, SUBSETS, load_operator_clients
from .federated import (
    predict_numpy,
    train_centralized,
    train_federated,
    train_local_only,
    train_pfedavg,
)
from .metrics import (
    compute_dual_point_metrics,
    compute_interval_metrics,
    compute_zone_interval_metrics,
)
from .models import is_local_param_key
from .utils import verify_cuda_or_die


DEFAULT_SEEDS: List[int] = [42, 101, 202, 303, 404]
REGIMES: List[str] = ["local_only", "fedavg", "fedprox", "pfedavg", "centralized"]


def _config_key(
    regime: str,
    model_type: str,
    use_regime_norm: bool,
    seed: int,
    mu: float,
    arch: str,
    loss_name: str,
) -> str:
    norm_tag = "regnorm" if use_regime_norm else "globnorm"
    mu_tag = f"_mu{mu}" if regime == "fedprox" else ""
    loss_tag = loss_name if model_type == "point" else "pinball"
    return f"{arch}__{loss_tag}__{regime}{mu_tag}__{model_type}__{norm_tag}__seed{seed}"


def _append_rows(csv_path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    df_new = pd.DataFrame(rows)
    if csv_path.exists():
        df_old = pd.read_csv(csv_path)
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df = df_new
    df.to_csv(csv_path, index=False)


def _load_completed_keys(done_path: Path) -> set:
    if not done_path.exists():
        return set()
    with open(done_path, "r", encoding="utf-8") as f:
        return set(json.load(f))


def _save_completed_keys(done_path: Path, keys: set) -> None:
    done_path.parent.mkdir(parents=True, exist_ok=True)
    with open(done_path, "w", encoding="utf-8") as f:
        json.dump(sorted(keys), f, indent=2)


def _dual_interval_fields(
    y_true_u: np.ndarray,
    y_pred: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    test_clusters: np.ndarray,
) -> Dict[str, object]:
    y_true_c = np.minimum(y_true_u, 125.0)
    im_u = compute_interval_metrics(y_true_u, lo, hi, NOMINAL_COVERAGE, clusters=test_clusters)
    im_c = compute_interval_metrics(y_true_c, lo, hi, NOMINAL_COVERAGE, clusters=test_clusters)
    z_u = compute_zone_interval_metrics(y_true_u, y_pred, lo, hi, NOMINAL_COVERAGE)
    z_c = compute_zone_interval_metrics(y_true_c, y_pred, lo, hi, NOMINAL_COVERAGE)
    return {
        "picp90_uncapped": float(im_u["picp_90"]),
        "coverage_gap_uncapped": float(im_u["coverage_gap"]),
        "picp90_capped": float(im_c["picp_90"]),
        "coverage_gap_capped": float(im_c["coverage_gap"]),
        "mpiw": float(im_u["mpiw"]),
        "per_regime_json": json.dumps(im_u.get("per_regime", {})),
        "per_regime_capped_json": json.dumps(im_c.get("per_regime", {})),
        "zone_metrics_uncapped_json": json.dumps(z_u),
        "zone_metrics_capped_json": json.dumps(z_c),
    }


def _verify_pfedavg_personalization(models: Dict[str, torch.nn.Module]) -> None:
    """Assert shared backbone weights are identical across clients while local_norm/local_head differ."""
    s0 = SUBSETS[0]
    st0 = models[s0].state_dict()
    max_shared_diff = 0.0
    max_local_diff = 0.0
    for s in SUBSETS[1:]:
        st = models[s].state_dict()
        for k in st0.keys():
            diff = float(torch.max(torch.abs(st0[k].float() - st[k].float())).item())
            if is_local_param_key(k):
                max_local_diff = max(max_local_diff, diff)
            else:
                max_shared_diff = max(max_shared_diff, diff)
    print(
        f"    [pFedAvg CHECK] max_shared_diff={max_shared_diff:.2e} | max_local_diff={max_local_diff:.4f}",
        flush=True,
    )
    assert max_shared_diff < 1e-5, f"pFedAvg shared backbone diverged! max_shared_diff={max_shared_diff}"
    assert max_local_diff > 1e-6, "pFedAvg local_norm/local_head did NOT personalize!"


def _run_one_config(
    clients: Dict[str, OperatorClient],
    regime: str,
    model_type: str,
    use_regime_norm: bool,
    seed: int,
    device: torch.device,
    rounds: int,
    local_epochs: int,
    mu: float,
    batch_size: int,
    preds_dir: Path,
    arch: str,
    loss_name: str,
    verify_pfedavg: bool = False,
) -> List[Dict[str, object]]:
    key = _config_key(regime, model_type, use_regime_norm, seed, mu, arch, loss_name)
    print(f"\n>>> RUNNING: {key}", flush=True)

    if regime == "local_only":
        models, info = train_local_only(
            clients, model_type=model_type, seed=seed, device=device,
            total_epochs=rounds * local_epochs, batch_size=batch_size,
            arch=arch, loss_name=loss_name,
        )
    elif regime == "centralized":
        models, info = train_centralized(
            clients, model_type=model_type, seed=seed, device=device,
            total_epochs=rounds * local_epochs, batch_size=batch_size,
            arch=arch, loss_name=loss_name,
        )
    elif regime == "fedavg":
        models, info = train_federated(
            clients, model_type=model_type, seed=seed, device=device,
            rounds=rounds, local_epochs=local_epochs, mu=0.0, batch_size=batch_size,
            arch=arch, loss_name=loss_name,
        )
    elif regime == "fedprox":
        models, info = train_federated(
            clients, model_type=model_type, seed=seed, device=device,
            rounds=rounds, local_epochs=local_epochs, mu=mu, batch_size=batch_size,
            arch=arch, loss_name=loss_name,
        )
    elif regime == "pfedavg":
        models, info = train_pfedavg(
            clients, model_type=model_type, seed=seed, device=device,
            rounds=rounds, local_epochs=local_epochs, batch_size=batch_size,
            arch=arch, loss_name=loss_name,
        )
        if verify_pfedavg:
            _verify_pfedavg_personalization(models)
    else:
        raise ValueError(f"Unknown regime: {regime}")

    train_time = float(info["train_time_sec"])
    comm_mb = float(info["comm_mb_total"])
    model_size_mb = float(info["model_size_mb"])
    print(
        f"    done in {train_time:.1f}s | best_val_rmse_mean={info['best_val_rmse_mean']:.3f} | "
        f"params={info['num_params']:,} ({model_size_mb:.3f} MB) | comm={comm_mb:.2f} MB",
        flush=True,
    )

    rows: List[Dict[str, object]] = []
    cal_scores_by_op: Dict[str, np.ndarray] = {}
    y_test_by_op: Dict[str, np.ndarray] = {}
    yhat_test_by_op: Dict[str, np.ndarray] = {}
    yhat_cal_by_op: Dict[str, np.ndarray] = {}
    yhat_cal_last_by_op: Dict[str, np.ndarray] = {}
    qr_test_by_op: Dict[str, np.ndarray] = {}

    for s in SUBSETS:
        cl = clients[s]
        model = models[s]
        cal_out = predict_numpy(model, cl.cal.X, device)
        cal_last_out = predict_numpy(model, cl.cal_last.X, device)
        test_out = predict_numpy(model, cl.test_last.X, device)
        if np.isnan(cal_out).any() or np.isnan(cal_last_out).any() or np.isnan(test_out).any():
            raise RuntimeError(f"NaN predictions detected in {key}/{s}")

        if model_type == "point":
            yhat_cal = cal_out.astype(np.float64)
            yhat_cal_last = cal_last_out.astype(np.float64)
            yhat_test = test_out.astype(np.float64)
        else:
            qr_test_by_op[s] = test_out.astype(np.float64)
            yhat_cal = cal_out[:, 1].astype(np.float64)
            yhat_cal_last = cal_last_out[:, 1].astype(np.float64)
            yhat_test = test_out[:, 1].astype(np.float64)

        yhat_cal_by_op[s] = yhat_cal
        yhat_cal_last_by_op[s] = yhat_cal_last
        yhat_test_by_op[s] = yhat_test
        y_test_by_op[s] = cl.test_last.y.astype(np.float64)
        cal_scores_by_op[s] = np.abs(cl.cal.y.astype(np.float64) - yhat_cal)

    preds_dir.mkdir(parents=True, exist_ok=True)

    if model_type == "point":
        np.savez_compressed(
            preds_dir / f"{key}__raw_test.npz",
            **{f"{s}_y_true": y_test_by_op[s] for s in SUBSETS},
            **{f"{s}_y_pred": yhat_test_by_op[s] for s in SUBSETS},
            **{f"{s}_clusters": clients[s].test_last.clusters for s in SUBSETS},
        )

        q_shared, cal_time_shared = shared_conformal_from_histograms(cal_scores_by_op, alpha=ALPHA)

        for s in SUBSETS:
            cl = clients[s]
            y_true_u = y_test_by_op[s]
            y_pred_raw = yhat_test_by_op[s]
            y_pred_clip = np.maximum(y_pred_raw, 0.0)
            pm = compute_dual_point_metrics(y_true_u, y_pred_clip, cap=125.0)
            test_clusters = cl.test_last.clusters

            # 1) plain_conformal_shared
            lo_s, hi_s = y_pred_raw - q_shared, y_pred_raw + q_shared
            yp_s, lo_s, hi_s = sanitize_intervals(y_pred_raw, lo_s, hi_s)
            f_s = _dual_interval_fields(y_true_u, yp_s, lo_s, hi_s, test_clusters)

            # 2) plain_conformal_local
            lo_l, hi_l, q_local, ctime_l = calibrate_plain_local(
                cl.cal.y, yhat_cal_by_op[s], y_pred_raw, alpha=ALPHA
            )
            yp_l, lo_l, hi_l = sanitize_intervals(y_pred_raw, lo_l, hi_l)
            f_l = _dual_interval_fields(y_true_u, yp_l, lo_l, hi_l, test_clusters)

            # 3) proposed_regime_conformal_local
            lo_r, hi_r, q_by_c, _, ctime_r = calibrate_regime_aware_local(
                cl.cal.y, yhat_cal_by_op[s], cl.cal.clusters, cl.cal.engine_ids,
                y_pred_raw, test_clusters, alpha=ALPHA, min_cal_engines=10,
            )
            yp_r, lo_r, hi_r = sanitize_intervals(y_pred_raw, lo_r, hi_r)
            f_r = _dual_interval_fields(y_true_u, yp_r, lo_r, hi_r, test_clusters)

            # 4) horizon_conformal_local (full-window calibration)
            lo_h, hi_h, q_by_z, cnt_by_z, _, ctime_h = calibrate_horizon_aware_local(
                cl.cal.y, yhat_cal_by_op[s], cl.cal.engine_ids,
                y_pred_raw, alpha=ALPHA, min_cal_engines=10,
            )
            yp_h, lo_h, hi_h = sanitize_intervals(y_pred_raw, lo_h, hi_h)
            f_h = _dual_interval_fields(y_true_u, yp_h, lo_h, hi_h, test_clusters)

            # 5) horizon_conformal_last_cycle (last-cycle calibration for comparison)
            lo_hl, hi_hl, q_by_zl, cnt_by_zl, _, ctime_hl = calibrate_horizon_aware_local(
                cl.cal_last.y, yhat_cal_last_by_op[s], cl.cal_last.engine_ids,
                y_pred_raw, alpha=ALPHA, min_cal_engines=10,
            )
            yp_hl, lo_hl, hi_hl = sanitize_intervals(y_pred_raw, lo_hl, hi_hl)
            f_hl = _dual_interval_fields(y_true_u, yp_hl, lo_hl, hi_hl, test_clusters)

            np.savez_compressed(
                preds_dir / f"{key}__{s}.npz",
                y_true=y_true_u,
                y_pred=yp_h,
                clusters=test_clusters,
                shared_lower=lo_s, shared_upper=hi_s,
                local_lower=lo_l, local_upper=hi_l,
                regime_lower=lo_r, regime_upper=hi_r,
                horizon_lower=lo_h, horizon_upper=hi_h,
                horizon_last_lower=lo_hl, horizon_last_upper=hi_hl,
            )

            common = {
                "config_key": key,
                "arch": arch,
                "loss_name": loss_name,
                "regime": regime,
                "model_type": model_type,
                "use_regime_norm": use_regime_norm,
                "mu": mu if regime == "fedprox" else 0.0,
                "seed": seed,
                "operator": s,
                "train_time_sec": train_time,
                "comm_mb_total": comm_mb,
                "model_size_mb": model_size_mb,
                "best_val_rmse_mean": float(info["best_val_rmse_mean"]),
                **pm,
            }
            for uq_name, cal_unit, fields, ctime, q_info in (
                ("plain_conformal_shared", "full_window_cal_engines", f_s, cal_time_shared, f"{q_shared:.3f}"),
                ("plain_conformal_local", "full_window_cal_engines", f_l, ctime_l, f"{q_local:.3f}"),
                ("proposed_regime_conformal_local", "full_window_cal_engines", f_r, ctime_r,
                 json.dumps({k: round(v, 2) for k, v in q_by_c.items()})),
                ("horizon_conformal_local", "full_window_cal_engines", f_h, ctime_h,
                 json.dumps({"q": {k: round(v, 2) for k, v in q_by_z.items()}, "n": cnt_by_z})),
                ("horizon_conformal_last_cycle", "last_cycle_cal_engines", f_hl, ctime_hl,
                 json.dumps({"q": {k: round(v, 2) for k, v in q_by_zl.items()}, "n": cnt_by_zl})),
            ):
                rows.append({
                    **common,
                    "cal_unit": cal_unit,
                    "uq_method": uq_name,
                    **fields,
                    "cal_time_sec": ctime,
                    "quantile_info": q_info,
                })

            print(
                f"    [{s}] RMSE u/c={pm['rmse_uncapped']:.2f}/{pm['rmse_capped']:.2f} "
                f"NASA u/c={pm['nasa_uncapped']:.0f}/{pm['nasa_capped']:.0f} | "
                f"loc={f_l['picp90_capped']*100:.1f}%({f_l['mpiw']:.1f}) | "
                f"hor={f_h['picp90_capped']*100:.1f}%({f_h['mpiw']:.1f})",
                flush=True,
            )
    else:
        for s in SUBSETS:
            cl = clients[s]
            y_true_u = y_test_by_op[s]
            med, lo_q, hi_q = qr_direct_intervals(qr_test_by_op[s])
            yp_q, lo_q, hi_q = sanitize_intervals(med, lo_q, hi_q)
            pm = compute_dual_point_metrics(y_true_u, yp_q, cap=125.0)
            f_q = _dual_interval_fields(y_true_u, yp_q, lo_q, hi_q, cl.test_last.clusters)

            np.savez_compressed(
                preds_dir / f"{key}__{s}.npz",
                y_true=y_true_u, y_pred=yp_q, lower=lo_q, upper=hi_q, clusters=cl.test_last.clusters,
            )
            rows.append({
                "config_key": key,
                "arch": arch,
                "loss_name": loss_name,
                "regime": regime,
                "model_type": model_type,
                "use_regime_norm": use_regime_norm,
                "mu": mu if regime == "fedprox" else 0.0,
                "seed": seed,
                "operator": s,
                "cal_unit": "none_direct_qr",
                "train_time_sec": train_time,
                "comm_mb_total": comm_mb,
                "model_size_mb": model_size_mb,
                "best_val_rmse_mean": float(info["best_val_rmse_mean"]),
                **pm,
                "uq_method": "quantile_regression",
                **f_q,
                "cal_time_sec": 0.0,
                "quantile_info": "q05_q50_q95",
            })
            print(
                f"    [{s}] QR RMSE u/c={pm['rmse_uncapped']:.2f}/{pm['rmse_capped']:.2f} | "
                f"PICP c={f_q['picp90_capped']*100:.1f}% MPIW={f_q['mpiw']:.1f}",
                flush=True,
            )

    return rows


def _compute_deep_ensembles(
    results_csv: Path,
    preds_dir: Path,
    seeds: List[int],
    mu: float,
    arch: str,
    loss_name: str,
) -> None:
    new_rows: List[Dict[str, object]] = []
    if results_csv.exists():
        df_old = pd.read_csv(results_csv)
        df_old = df_old[df_old["uq_method"] != "deep_ensemble"].copy()
        df_old.to_csv(results_csv, index=False)

    for regime in REGIMES:
        raw_files = [
            preds_dir / f"{_config_key(regime, 'point', True, sd, mu, arch, loss_name)}__raw_test.npz"
            for sd in seeds
        ]
        if not all(p.exists() for p in raw_files):
            continue
        loaded = [np.load(p) for p in raw_files]
        for s in SUBSETS:
            y_true_u = loaded[0][f"{s}_y_true"]
            clusters = loaded[0][f"{s}_clusters"]
            preds_mat = np.stack([d[f"{s}_y_pred"] for d in loaded], axis=0)
            mu_pred, lo, hi = deep_ensemble_intervals(preds_mat, z_score=1.645)
            yp, lo, hi = sanitize_intervals(mu_pred, lo, hi)
            pm = compute_dual_point_metrics(y_true_u, yp, cap=125.0)
            f_e = _dual_interval_fields(y_true_u, yp, lo, hi, clusters)

            np.savez_compressed(
                preds_dir / f"deep_ensemble__{arch}__{loss_name}__{regime}__{s}.npz",
                y_true=y_true_u, y_pred=yp, lower=lo, upper=hi, clusters=clusters,
            )
            new_rows.append({
                "config_key": f"deep_ensemble__{arch}__{loss_name}__{regime}",
                "arch": arch,
                "loss_name": loss_name,
                "regime": regime,
                "model_type": "point_ensemble",
                "use_regime_norm": True,
                "mu": mu if regime == "fedprox" else 0.0,
                "seed": -1,
                "operator": s,
                "cal_unit": "ensemble_5seeds_1.645std",
                "train_time_sec": 0.0,
                "comm_mb_total": 0.0,
                "model_size_mb": 0.0,
                "best_val_rmse_mean": np.nan,
                **pm,
                "uq_method": "deep_ensemble",
                **f_e,
                "cal_time_sec": 0.0,
                "quantile_info": "z=1.645",
            })
        print(f"  [ENSEMBLE] {regime} computed across {len(seeds)} seeds.", flush=True)

    _append_rows(results_csv, new_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2 federated conformal RUL experiments on NASA C-MAPSS.")
    parser.add_argument("--data-dir", type=str, default="data/CMAPSSData")
    parser.add_argument("--results-dir", type=str, default="results_v2")
    parser.add_argument("--arch", type=str, choices=["cnn_lstm", "cnn_bilstm_attn"], default="cnn_bilstm_attn")
    parser.add_argument("--loss", type=str, choices=["mse", "huber"], default="huber")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--z-clip", type=float, default=6.0)
    parser.add_argument("--smoke-test", action="store_true", help="Fast 1-round/2-epoch CUDA verification run.")
    args = parser.parse_args()

    device = verify_cuda_or_die()
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    preds_dir = results_dir / "preds"
    results_csv = results_dir / "raw_results.csv"
    done_path = results_dir / "completed_configs.json"

    if args.smoke_test:
        print("\n================ v2 SMOKE TEST (1 round, 2 local epochs) ================", flush=True)
        torch.cuda.reset_peak_memory_stats(device)
        clients = load_operator_clients(data_dir, seed=42, use_regime_norm=True, z_clip=args.z_clip, verbose=True)
        shapes = {s: clients[s].train.X.shape for s in SUBSETS}
        feats = {sh[-1] for sh in shapes.values()}
        lens = {sh[-2] for sh in shapes.values()}
        assert len(feats) == 1 and len(lens) == 1, f"Misaligned shapes: {shapes}"
        # Sanity check z-clipping
        for s in SUBSETS:
            mx = float(np.max(np.abs(clients[s].train.X)))
            assert mx <= args.z_clip + 1e-5, f"{s} z-clip failed: max={mx}"
        print(f"[CHECK] Aligned shapes: {shapes} | z_clip <= {args.z_clip} verified", flush=True)

        smoke_dir = results_dir / "smoke_test"
        _run_one_config(
            clients, regime="pfedavg", model_type="point", use_regime_norm=True,
            seed=42, device=device, rounds=1, local_epochs=2, mu=args.mu,
            batch_size=args.batch_size, preds_dir=smoke_dir,
            arch=args.arch, loss_name=args.loss, verify_pfedavg=True,
        )
        _run_one_config(
            clients, regime="pfedavg", model_type="quantile", use_regime_norm=True,
            seed=42, device=device, rounds=1, local_epochs=2, mu=args.mu,
            batch_size=args.batch_size, preds_dir=smoke_dir,
            arch=args.arch, loss_name=args.loss, verify_pfedavg=True,
        )
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"\n[VRAM CHECK] Peak allocated VRAM: {peak_gb:.3f} GB (limit: 3.500 GB)", flush=True)
        assert peak_gb < 3.5, f"Peak VRAM {peak_gb:.3f} GB exceeded 3.5 GB!"
        print("[SMOKE TEST PASSED] Shapes, z-clip, no NaNs, VRAM, and pFedAvg personalization verified.", flush=True)
        return

    completed = _load_completed_keys(done_path)
    t_all = time.perf_counter()

    for seed in args.seeds:
        needed = [
            (r, mt)
            for r in REGIMES
            for mt in ("point", "quantile")
            if _config_key(r, mt, True, seed, args.mu, args.arch, args.loss) not in completed
        ]
        if not needed:
            print(f"[SKIP] arch={args.arch} loss={args.loss} seed={seed} already completed.", flush=True)
            continue

        clients = load_operator_clients(data_dir, seed=seed, use_regime_norm=True, z_clip=args.z_clip, verbose=True)
        for regime, model_type in needed:
            key = _config_key(regime, model_type, True, seed, args.mu, args.arch, args.loss)
            rows = _run_one_config(
                clients, regime=regime, model_type=model_type,
                use_regime_norm=True, seed=seed, device=device,
                rounds=args.rounds, local_epochs=args.local_epochs,
                mu=args.mu, batch_size=args.batch_size, preds_dir=preds_dir,
                arch=args.arch, loss_name=args.loss, verify_pfedavg=(regime == "pfedavg" and seed == args.seeds[0]),
            )
            _append_rows(results_csv, rows)
            completed.add(key)
            _save_completed_keys(done_path, completed)

    print("\n>>> Computing Deep Ensemble intervals across seeds...", flush=True)
    _compute_deep_ensembles(results_csv, preds_dir, seeds=args.seeds, mu=args.mu, arch=args.arch, loss_name=args.loss)

    total_min = (time.perf_counter() - t_all) / 60.0
    print(f"\n[ALL v2 EXPERIMENTS COMPLETE] Total wall time: {total_min:.2f} min -> {results_csv}", flush=True)


if __name__ == "__main__":
    main()
