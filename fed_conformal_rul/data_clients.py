"""Leak-free federated per-operator data loading and regime-aware normalization for NASA C-MAPSS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


SUBSETS: Tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004")
MAX_RUL: float = 125.0
WINDOW_LEN: int = 50
STRIDE: int = 1

# Standard C-MAPSS columns (26 columns after stripping trailing empty whitespace columns)
OP_COLS: List[str] = ["op_1", "op_2", "op_3"]
SENSOR_COLS: List[str] = [f"s_{i}" for i in range(1, 22)]
ALL_COLS: List[str] = ["engine_id", "cycle"] + OP_COLS + SENSOR_COLS

# Common informative sensor intersection across all 4 C-MAPSS subsets (FD001-FD004).
# Sensors s_1, s_5, s_6, s_10, s_16, s_18, s_19 are constant/near-constant in FD001/FD003.
# Keeping the 14 universally informative sensors guarantees identical feature dimensions
# across all 4 private operators with zero val/cal/test leakage.
COMMON_SENSORS: List[str] = [
    "s_2", "s_3", "s_4", "s_7", "s_8", "s_9", "s_11",
    "s_12", "s_13", "s_14", "s_15", "s_17", "s_20", "s_21",
]

REGIME_K_MAP: Dict[str, int] = {
    "FD001": 1,
    "FD002": 6,
    "FD003": 1,
    "FD004": 6,
}


@dataclass
class SplitTensors:
    """Windowed arrays for one split inside a private operator client."""

    X: np.ndarray          # (N, W, F) float32
    y: np.ndarray          # (N,) float32
    clusters: np.ndarray   # (N,) int64 operating cluster ID of last cycle in window
    engine_ids: np.ndarray # (N,) int64


@dataclass
class OperatorClient:
    """Private operator/client wrapping one C-MAPSS subset. Raw data never leaves this object."""

    name: str
    n_clusters: int
    feature_cols: List[str]
    use_regime_norm: bool
    seed: int
    # Engine counts
    n_train_engines_total: int
    n_test_engines_total: int
    train_engine_ids: np.ndarray
    val_engine_ids: np.ndarray
    cal_engine_ids: np.ndarray
    # Local fitted preprocessing (fit strictly on local train split)
    kmeans: Optional[KMeans]
    global_mean: np.ndarray
    global_std: np.ndarray
    cluster_means: Dict[int, np.ndarray]
    cluster_stds: Dict[int, np.ndarray]
    # Windowed datasets
    train: SplitTensors
    val: SplitTensors
    val_last: SplitTensors
    cal: SplitTensors
    cal_last: SplitTensors
    test_last: SplitTensors

    def summary(self) -> str:
        return (
            f"[{self.name}] engines(total train/test)={self.n_train_engines_total}/{self.n_test_engines_total} | "
            f"split(train/val/cal)={len(self.train_engine_ids)}/{len(self.val_engine_ids)}/{len(self.cal_engine_ids)} | "
            f"windows(train/val/cal/cal_last/test_last)="
            f"{len(self.train.X)}/{len(self.val.X)}/{len(self.cal.X)}/{len(self.cal_last.X)}/{len(self.test_last.X)} | "
            f"k={self.n_clusters} regime_norm={self.use_regime_norm} F={self.train.X.shape[-1]}"
        )


def _read_cmapss_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(ALL_COLS):
        raise ValueError(f"Expected {len(ALL_COLS)} columns in {path}, got {df.shape[1]}")
    df.columns = ALL_COLS
    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def _read_rul_file(path: Path) -> np.ndarray:
    arr = pd.read_csv(path, sep=r"\s+", header=None, engine="python").dropna(axis=1, how="all").values.ravel()
    return arr.astype(np.float32)


def _add_piecewise_train_rul(df: pd.DataFrame, max_rul: float = MAX_RUL) -> pd.DataFrame:
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    rul = (max_cycle - df["cycle"]).clip(upper=max_rul).astype(np.float32)
    out = df.copy()
    out["rul"] = rul
    return out


def _fit_local_normalizer(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    n_clusters: int,
    use_regime_norm: bool,
    seed: int,
    eps: float = 1e-6,
    min_cluster_samples: int = 5,
) -> Tuple[Optional[KMeans], np.ndarray, np.ndarray, Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    X_sens = train_df[feature_cols].values.astype(np.float64)
    global_mean = X_sens.mean(axis=0)
    global_std = np.where(X_sens.std(axis=0) < eps, 1.0, X_sens.std(axis=0))

    kmeans: Optional[KMeans] = None
    cluster_means: Dict[int, np.ndarray] = {}
    cluster_stds: Dict[int, np.ndarray] = {}

    if use_regime_norm and n_clusters > 1:
        X_op = train_df[OP_COLS].values.astype(np.float64)
        kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
        cids = kmeans.fit_predict(X_op)
        for cid in range(n_clusters):
            mask = cids == cid
            if np.sum(mask) < min_cluster_samples:
                cluster_means[cid] = global_mean.copy()
                cluster_stds[cid] = global_std.copy()
            else:
                mu = X_sens[mask].mean(axis=0)
                sd = X_sens[mask].std(axis=0)
                sd = np.where(sd < eps, global_std, sd)
                cluster_means[cid] = mu
                cluster_stds[cid] = sd
    elif use_regime_norm and n_clusters == 1:
        # Single operating regime: cluster 0 uses global train mean/std
        cluster_means[0] = global_mean.copy()
        cluster_stds[0] = global_std.copy()
    else:
        # Global z-score only (ablation mode); still keep cluster IDs for reporting if multi-regime
        if n_clusters > 1:
            X_op = train_df[OP_COLS].values.astype(np.float64)
            kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
            kmeans.fit(X_op)
        for cid in range(n_clusters):
            cluster_means[cid] = global_mean.copy()
            cluster_stds[cid] = global_std.copy()

    return kmeans, global_mean, global_std, cluster_means, cluster_stds


def _apply_local_normalizer(
    df: pd.DataFrame,
    feature_cols: List[str],
    n_clusters: int,
    use_regime_norm: bool,
    kmeans: Optional[KMeans],
    global_mean: np.ndarray,
    global_std: np.ndarray,
    cluster_means: Dict[int, np.ndarray],
    cluster_stds: Dict[int, np.ndarray],
    z_clip: Optional[float] = 6.0,
) -> Tuple[np.ndarray, np.ndarray]:
    X_sens = df[feature_cols].values.astype(np.float64)
    if kmeans is not None:
        X_op = df[OP_COLS].values.astype(np.float64)
        cids = kmeans.predict(X_op).astype(np.int64)
    else:
        cids = np.zeros(len(df), dtype=np.int64)

    X_norm = np.empty_like(X_sens, dtype=np.float32)
    if use_regime_norm and n_clusters > 1:
        for cid in range(n_clusters):
            mask = cids == cid
            if np.any(mask):
                X_norm[mask] = ((X_sens[mask] - cluster_means[cid]) / cluster_stds[cid]).astype(np.float32)
    else:
        X_norm = ((X_sens - global_mean) / global_std).astype(np.float32)

    if z_clip is not None and z_clip > 0.0:
        X_norm = np.clip(X_norm, -z_clip, z_clip)

    return X_norm, cids


def _build_windows(
    df: pd.DataFrame,
    X_norm: np.ndarray,
    cids: np.ndarray,
    y_all: np.ndarray,
    window_len: int = WINDOW_LEN,
    stride: int = STRIDE,
    last_only: bool = False,
) -> SplitTensors:
    xs, ys, cs, es = [], [], [], []
    engine_ids = df["engine_id"].values
    # Group indices preserving cycle order
    order = np.lexsort((df["cycle"].values, engine_ids))
    e_sorted = engine_ids[order]
    X_sorted = X_norm[order]
    c_sorted = cids[order]
    y_sorted = y_all[order]

    # Find boundaries per engine
    unique_e, start_idx = np.unique(e_sorted, return_index=True)
    end_idx = np.append(start_idx[1:], len(e_sorted))

    for eid, s, e in zip(unique_e, start_idx, end_idx):
        eng_x = X_sorted[s:e]
        eng_c = c_sorted[s:e]
        eng_y = y_sorted[s:e]
        L = len(eng_x)

        if last_only:
            if L < window_len:
                pad_len = window_len - L
                pad = np.repeat(eng_x[:1], pad_len, axis=0)
                win = np.concatenate([pad, eng_x], axis=0)
            else:
                win = eng_x[-window_len:]
            xs.append(win)
            ys.append(eng_y[-1])
            cs.append(eng_c[-1])
            es.append(eid)
        else:
            if L < window_len:
                pad_len = window_len - L
                pad = np.repeat(eng_x[:1], pad_len, axis=0)
                win = np.concatenate([pad, eng_x], axis=0)
                xs.append(win)
                ys.append(eng_y[-1])
                cs.append(eng_c[-1])
                es.append(eid)
            else:
                for end in range(window_len, L + 1, stride):
                    xs.append(eng_x[end - window_len : end])
                    ys.append(eng_y[end - 1])
                    cs.append(eng_c[end - 1])
                    es.append(eid)

    return SplitTensors(
        X=np.asarray(xs, dtype=np.float32),
        y=np.asarray(ys, dtype=np.float32),
        clusters=np.asarray(cs, dtype=np.int64),
        engine_ids=np.asarray(es, dtype=np.int64),
    )


def _split_engines(engine_ids: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Engine-wise 65% train / 15% val / 20% cal split."""
    rng = np.random.RandomState(seed)
    ids = np.array(sorted(np.unique(engine_ids)), dtype=np.int64)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(0.65 * n))
    n_val = int(round(0.15 * n))
    # Guarantee all remaining engines go to calibration
    train_ids = np.sort(ids[:n_train])
    val_ids = np.sort(ids[n_train : n_train + n_val])
    cal_ids = np.sort(ids[n_train + n_val :])
    assert len(set(train_ids) & set(val_ids)) == 0
    assert len(set(train_ids) & set(cal_ids)) == 0
    assert len(set(val_ids) & set(cal_ids)) == 0
    return train_ids, val_ids, cal_ids


def load_operator_clients(
    data_dir: str | Path,
    seed: int,
    use_regime_norm: bool = True,
    window_len: int = WINDOW_LEN,
    stride: int = STRIDE,
    max_rul: float = MAX_RUL,
    z_clip: Optional[float] = 6.0,
    verbose: bool = True,
) -> Dict[str, OperatorClient]:
    """Load all four C-MAPSS subsets as isolated OperatorClient objects."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"C-MAPSS data directory not found: {data_dir}")

    clients: Dict[str, OperatorClient] = {}
    if verbose:
        print(
            f"[DATA] Loading C-MAPSS from {data_dir} | seed={seed} | "
            f"use_regime_norm={use_regime_norm} | z_clip={z_clip} | common_sensors={len(COMMON_SENSORS)}",
            flush=True,
        )

    for subset in SUBSETS:
        train_path = data_dir / f"train_{subset}.txt"
        test_path = data_dir / f"test_{subset}.txt"
        rul_path = data_dir / f"RUL_{subset}.txt"
        for p in (train_path, test_path, rul_path):
            if not p.exists():
                raise FileNotFoundError(f"Missing required C-MAPSS file: {p}")

        raw_train = _add_piecewise_train_rul(_read_cmapss_file(train_path), max_rul=max_rul)
        raw_test = _read_cmapss_file(test_path)
        true_rul = _read_rul_file(rul_path)  # UNCAPPED NASA ground truth

        n_train_total = int(raw_train["engine_id"].nunique())
        n_test_total = int(raw_test["engine_id"].nunique())
        if len(true_rul) != n_test_total:
            raise ValueError(
                f"{subset}: mismatch between RUL entries ({len(true_rul)}) and test engines ({n_test_total})"
            )

        # Deterministic engine-wise 3-way split (use subset-specific offset so splits are independent)
        train_ids, val_ids, cal_ids = _split_engines(raw_train["engine_id"].values, seed=seed)

        tr_df = raw_train[raw_train["engine_id"].isin(train_ids)].reset_index(drop=True)
        va_df = raw_train[raw_train["engine_id"].isin(val_ids)].reset_index(drop=True)
        ca_df = raw_train[raw_train["engine_id"].isin(cal_ids)].reset_index(drop=True)

        # Check local train sensor variance (informational audit for zero leakage)
        tr_stds = tr_df[COMMON_SENSORS].std().values
        if np.any(tr_stds < 1e-8):
            zero_cols = [c for c, s in zip(COMMON_SENSORS, tr_stds) if s < 1e-8]
            print(f"[WARN] {subset}: near-zero-std sensors in local train: {zero_cols}", flush=True)

        n_clusters = REGIME_K_MAP[subset]
        kmeans, g_mu, g_sd, c_mu, c_sd = _fit_local_normalizer(
            tr_df, COMMON_SENSORS, n_clusters=n_clusters, use_regime_norm=use_regime_norm, seed=seed
        )

        # Transform splits using ONLY local-train normalizer
        X_tr, c_tr = _apply_local_normalizer(tr_df, COMMON_SENSORS, n_clusters, use_regime_norm, kmeans, g_mu, g_sd, c_mu, c_sd)
        X_va, c_va = _apply_local_normalizer(va_df, COMMON_SENSORS, n_clusters, use_regime_norm, kmeans, g_mu, g_sd, c_mu, c_sd)
        X_ca, c_ca = _apply_local_normalizer(ca_df, COMMON_SENSORS, n_clusters, use_regime_norm, kmeans, g_mu, g_sd, c_mu, c_sd)
        X_te, c_te = _apply_local_normalizer(raw_test, COMMON_SENSORS, n_clusters, use_regime_norm, kmeans, g_mu, g_sd, c_mu, c_sd)

        # Build test last-cycle targets (exact uncapped NASA RUL aligned by sorted engine_id)
        test_eids = raw_test["engine_id"].values
        uniq_test_eids = np.sort(np.unique(test_eids))
        rul_map = {int(eid): float(r) for eid, r in zip(uniq_test_eids, true_rul)}
        y_te_all = np.array([rul_map[int(eid)] for eid in test_eids], dtype=np.float32)

        client = OperatorClient(
            name=subset,
            n_clusters=n_clusters,
            feature_cols=list(COMMON_SENSORS),
            use_regime_norm=use_regime_norm,
            seed=seed,
            n_train_engines_total=n_train_total,
            n_test_engines_total=n_test_total,
            train_engine_ids=train_ids,
            val_engine_ids=val_ids,
            cal_engine_ids=cal_ids,
            kmeans=kmeans,
            global_mean=g_mu,
            global_std=g_sd,
            cluster_means=c_mu,
            cluster_stds=c_sd,
            train=_build_windows(tr_df, X_tr, c_tr, tr_df["rul"].values, window_len, stride, last_only=False),
            val=_build_windows(va_df, X_va, c_va, va_df["rul"].values, window_len, stride, last_only=False),
            val_last=_build_windows(va_df, X_va, c_va, va_df["rul"].values, window_len, stride, last_only=True),
            cal=_build_windows(ca_df, X_ca, c_ca, ca_df["rul"].values, window_len, stride, last_only=False),
            cal_last=_build_windows(ca_df, X_ca, c_ca, ca_df["rul"].values, window_len, stride, last_only=True),
            test_last=_build_windows(raw_test, X_te, c_te, y_te_all, window_len, stride, last_only=True),
        )
        clients[subset] = client
        if verbose:
            print("  " + client.summary(), flush=True)

    return clients
