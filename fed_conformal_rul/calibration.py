"""Uncertainty quantification & split conformal calibration methods (target 90% coverage)."""

from __future__ import annotations

import math
import time
from typing import Dict, Tuple
import numpy as np


ALPHA: float = 0.10
NOMINAL_COVERAGE: float = 1.0 - ALPHA  # 0.90


def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """Finite-sample split conformal quantile: ceil((n+1)*(1-alpha))/n."""
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on empty score array.")
    q_level = math.ceil((n + 1) * (1.0 - alpha)) / n
    if q_level >= 1.0:
        return float(np.max(scores))
    return float(np.quantile(scores, q_level, method="higher"))


def sanitize_intervals(
    y_pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    clip_min_zero: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Guarantee lower <= y_pred <= upper (and optionally lower >= 0 for physical RUL)."""
    y_pred = np.asarray(y_pred, dtype=np.float64)
    lower = np.minimum(np.asarray(lower, dtype=np.float64), y_pred)
    upper = np.maximum(np.asarray(upper, dtype=np.float64), y_pred)
    if clip_min_zero:
        y_pred_c = np.maximum(y_pred, 0.0)
        lower_c = np.maximum(lower, 0.0)
        upper_c = np.maximum(upper, y_pred_c)
        lower_c = np.minimum(lower_c, y_pred_c)
        return y_pred_c, lower_c, upper_c
    return y_pred, lower, upper


def shared_conformal_from_histograms(
    scores_by_op: Dict[str, np.ndarray],
    alpha: float = ALPHA,
    max_score: float = 200.0,
    num_bins: int = 2000,
) -> Tuple[float, float]:
    """Privacy-preserving shared split conformal quantile across operators.

    Each operator sends ONLY integer histogram bin counts of its local calibration
    non-conformity scores (never raw data or raw residuals).
    """
    t0 = time.perf_counter()
    edges = np.linspace(0.0, max_score, num_bins + 1)
    total_counts = np.zeros(num_bins, dtype=np.int64)
    total_n = 0
    for sc in scores_by_op.values():
        sc_clipped = np.clip(np.asarray(sc, dtype=np.float64), 0.0, max_score - 1e-9)
        hist, _ = np.histogram(sc_clipped, bins=edges)
        total_counts += hist
        total_n += len(sc_clipped)

    target_rank = math.ceil((total_n + 1) * (1.0 - alpha))
    target_rank = min(target_rank, total_n)
    cdf = np.cumsum(total_counts)
    idx = int(np.searchsorted(cdf, target_rank, side="left"))
    idx = min(idx, num_bins - 1)
    q_shared = float(edges[idx + 1])
    elapsed = time.perf_counter() - t0
    return q_shared, elapsed


def calibrate_plain_local(
    y_cal: np.ndarray,
    yhat_cal: np.ndarray,
    y_test_pred: np.ndarray,
    alpha: float = ALPHA,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Standard per-operator finite-sample split conformal calibration."""
    t0 = time.perf_counter()
    scores = np.abs(np.asarray(y_cal, dtype=np.float64) - np.asarray(yhat_cal, dtype=np.float64))
    q_local = conformal_quantile(scores, alpha=alpha)
    lower = y_test_pred - q_local
    upper = y_test_pred + q_local
    elapsed = time.perf_counter() - t0
    return lower, upper, q_local, elapsed


def calibrate_regime_aware_local(
    y_cal: np.ndarray,
    yhat_cal: np.ndarray,
    cal_clusters: np.ndarray,
    cal_engine_ids: np.ndarray,
    y_test_pred: np.ndarray,
    test_clusters: np.ndarray,
    alpha: float = ALPHA,
    min_cal_engines: int = 10,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, float], float, float]:
    """Proposed per-operator operating-condition-aware split conformal calibration.

    Computes finite-sample conformal quantiles conditioned on (operator, cluster_id).
    Falls back to the operator's marginal quantile whenever a cluster has fewer than
    `min_cal_engines` unique calibration engines.
    """
    t0 = time.perf_counter()
    y_cal = np.asarray(y_cal, dtype=np.float64)
    yhat_cal = np.asarray(yhat_cal, dtype=np.float64)
    cal_clusters = np.asarray(cal_clusters, dtype=np.int64)
    cal_engine_ids = np.asarray(cal_engine_ids, dtype=np.int64)
    test_clusters = np.asarray(test_clusters, dtype=np.int64)

    scores = np.abs(y_cal - yhat_cal)
    q_marginal = conformal_quantile(scores, alpha=alpha)

    q_by_cluster: Dict[int, float] = {}
    for cid in sorted(np.unique(cal_clusters)):
        mask = cal_clusters == cid
        n_eng = len(np.unique(cal_engine_ids[mask]))
        if n_eng < min_cal_engines:
            q_by_cluster[int(cid)] = q_marginal
        else:
            q_by_cluster[int(cid)] = conformal_quantile(scores[mask], alpha=alpha)

    q_per_test = np.array([q_by_cluster.get(int(c), q_marginal) for c in test_clusters], dtype=np.float64)
    lower = y_test_pred - q_per_test
    upper = y_test_pred + q_per_test
    elapsed = time.perf_counter() - t0
    return lower, upper, q_by_cluster, q_marginal, elapsed


def deep_ensemble_intervals(
    test_preds_across_seeds: np.ndarray,
    z_score: float = 1.645,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean +/- 1.645 * std across seed models per operator (no conformal calibration)."""
    # test_preds_across_seeds: (S, N_test)
    mu = np.mean(test_preds_across_seeds, axis=0)
    sd = np.std(test_preds_across_seeds, axis=0, ddof=1) if test_preds_across_seeds.shape[0] > 1 else np.zeros_like(mu)
    lower = mu - z_score * sd
    upper = mu + z_score * sd
    return mu, lower, upper


def qr_direct_intervals(qr_preds: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Direct [q05, q95] intervals from CNN_LSTM_QR with non-crossing sort."""
    qr_sorted = np.sort(np.asarray(qr_preds, dtype=np.float64), axis=-1)
    lower = qr_sorted[:, 0]
    median = qr_sorted[:, 1]
    upper = qr_sorted[:, 2]
    return median, lower, upper


def _rul_zone_id(y_hat: np.ndarray) -> np.ndarray:
    """Assign predicted RUL into 3 Mondrian bins: 0='<30', 1='30-80', 2='>=80'."""
    y_hat = np.asarray(y_hat, dtype=np.float64)
    zones = np.full(len(y_hat), 2, dtype=np.int64)
    zones[y_hat < 80.0] = 1
    zones[y_hat < 30.0] = 0
    return zones


HORIZON_ZONE_NAMES: Dict[int, str] = {0: "<30", 1: "30-80", 2: ">=80"}


def calibrate_horizon_aware_local(
    y_cal: np.ndarray,
    yhat_cal: np.ndarray,
    cal_engine_ids: np.ndarray,
    y_test_pred: np.ndarray,
    alpha: float = ALPHA,
    min_cal_engines: int = 10,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float], Dict[str, Dict[str, int]], float, float]:
    """Mondrian RUL-binned conformal calibration on each operator's local residuals.

    Bins predicted RUL into:
      - Critical: y_hat < 30
      - Mid-life: 30 <= y_hat < 80
      - Early-life: y_hat >= 80
    Falls back to the operator's marginal quantile if a bin has < `min_cal_engines`
    unique calibration engines. Returns bin quantiles and exact sample/engine counts.
    """
    t0 = time.perf_counter()
    y_cal = np.asarray(y_cal, dtype=np.float64)
    yhat_cal = np.asarray(yhat_cal, dtype=np.float64)
    cal_engine_ids = np.asarray(cal_engine_ids, dtype=np.int64)
    y_test_pred = np.asarray(y_test_pred, dtype=np.float64)

    scores = np.abs(y_cal - yhat_cal)
    q_marginal = conformal_quantile(scores, alpha=alpha)

    cal_zones = _rul_zone_id(yhat_cal)
    test_zones = _rul_zone_id(y_test_pred)

    q_by_zone_id: Dict[int, float] = {}
    q_by_zone_name: Dict[str, float] = {}
    counts_by_zone: Dict[str, Dict[str, int]] = {}
    for zid, zname in HORIZON_ZONE_NAMES.items():
        mask = cal_zones == zid
        n_samples = int(np.sum(mask))
        n_eng = int(len(np.unique(cal_engine_ids[mask]))) if n_samples > 0 else 0
        used_fallback = 1 if n_eng < min_cal_engines else 0
        if used_fallback:
            q_val = q_marginal
        else:
            q_val = conformal_quantile(scores[mask], alpha=alpha)
        q_by_zone_id[zid] = q_val
        q_by_zone_name[zname] = q_val
        counts_by_zone[zname] = {
            "n_samples": n_samples,
            "n_engines": n_eng,
            "fallback": used_fallback,
        }

    q_per_test = np.array([q_by_zone_id[int(z)] for z in test_zones], dtype=np.float64)
    lower = y_test_pred - q_per_test
    upper = y_test_pred + q_per_test
    elapsed = time.perf_counter() - t0
    return lower, upper, q_by_zone_name, counts_by_zone, q_marginal, elapsed
