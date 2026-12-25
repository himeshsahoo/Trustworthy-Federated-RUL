"""Evaluation metrics for point accuracy and prediction interval trustworthiness."""

from __future__ import annotations

from typing import Dict, Optional
import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_pred - y_true)))


def nasa_phm08_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Asymmetric NASA PHM08 score: d = y_pred - y_true."""
    d = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    # Clip extreme exponents softly only if overflow would occur (> 500)
    neg = d[d < 0]
    pos = d[d >= 0]
    score_neg = np.sum(np.exp(np.clip(-neg / 13.0, a_min=None, a_max=500.0)) - 1.0)
    score_pos = np.sum(np.exp(np.clip(pos / 10.0, a_min=None, a_max=500.0)) - 1.0)
    return float(score_neg + score_pos)


def compute_interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    nominal_coverage: float = 0.90,
    clusters: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Compute PICP@90%, coverage gap, MPIW, and optional per-regime coverage."""
    y_true = np.asarray(y_true, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)

    covered = (y_true >= lower) & (y_true <= upper)
    picp = float(np.mean(covered))
    gap = float(picp - nominal_coverage)
    mpiw = float(np.mean(upper - lower))

    out: Dict[str, object] = {
        "picp_90": picp,
        "coverage_gap": gap,
        "mpiw": mpiw,
    }

    if clusters is not None:
        clusters = np.asarray(clusters)
        per_regime: Dict[int, Dict[str, float]] = {}
        for cid in sorted(np.unique(clusters)):
            mask = clusters == cid
            per_regime[int(cid)] = {
                "n": int(np.sum(mask)),
                "picp_90": float(np.mean(covered[mask])),
                "coverage_gap": float(np.mean(covered[mask]) - nominal_coverage),
                "mpiw": float(np.mean(upper[mask] - lower[mask])),
            }
        out["per_regime"] = per_regime

    return out


def compute_point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "test_rmse": rmse(y_true, y_pred),
        "test_mae": mae(y_true, y_pred),
        "test_nasa_score": nasa_phm08_score(y_true, y_pred),
    }


def rul_zone_labels(y_ref: np.ndarray) -> np.ndarray:
    """Partition RUL values into 3 zones: 0='<30', 1='30-80', 2='>=80'."""
    y_ref = np.asarray(y_ref, dtype=np.float64)
    zones = np.full(len(y_ref), 2, dtype=np.int64)
    zones[y_ref < 80.0] = 1
    zones[y_ref < 30.0] = 0
    return zones


ZONE_NAMES: Dict[int, str] = {0: "<30", 1: "30-80", 2: ">=80"}


def compute_zone_interval_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    nominal_coverage: float = 0.90,
) -> Dict[str, Dict[str, float]]:
    """Compute per-zone (<30, 30-80, >=80) PICP@90% and MPIW binned by predicted RUL."""
    y_true = np.asarray(y_true, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    covered = (y_true >= lower) & (y_true <= upper)
    widths = upper - lower
    zones = rul_zone_labels(y_pred)

    out: Dict[str, Dict[str, float]] = {}
    for zid, zname in ZONE_NAMES.items():
        mask = zones == zid
        n = int(np.sum(mask))
        if n == 0:
            out[zname] = {"n": 0, "picp_90": float("nan"), "coverage_gap": float("nan"), "mpiw": float("nan")}
        else:
            p = float(np.mean(covered[mask]))
            out[zname] = {
                "n": n,
                "picp_90": p,
                "coverage_gap": p - nominal_coverage,
                "mpiw": float(np.mean(widths[mask])),
            }
    return out


def compute_dual_point_metrics(y_true_uncapped: np.ndarray, y_pred: np.ndarray, cap: float = 125.0) -> Dict[str, float]:
    """Compute both uncapped and capped-125 point metrics."""
    y_u = np.asarray(y_true_uncapped, dtype=np.float64)
    y_c = np.minimum(y_u, cap)
    yp = np.asarray(y_pred, dtype=np.float64)
    return {
        "rmse_uncapped": rmse(y_u, yp),
        "mae_uncapped": mae(y_u, yp),
        "nasa_uncapped": nasa_phm08_score(y_u, yp),
        "rmse_capped": rmse(y_c, yp),
        "mae_capped": mae(y_c, yp),
        "nasa_capped": nasa_phm08_score(y_c, yp),
    }
