"""Federated and baseline training loops: local_only, centralized, fedavg, fedprox, pfedavg.

Optimized with GPU-resident batching (dataset is ~228 MB total, easily fits in 4 GB VRAM)
so CPU->GPU transfer overhead does not bottleneck RTX 3050 Ti training.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .data_clients import OperatorClient, SUBSETS
from .metrics import rmse
from .models import (
    CNN_BiLSTM_Attn,
    CNN_BiLSTM_Attn_QR,
    CNN_LSTM,
    CNN_LSTM_QR,
    is_local_param_key,
    model_num_params_and_bytes,
    pinball_loss,
)
from .utils import seed_everything


_HUBER_LOSS = nn.HuberLoss(delta=5.0)


def predict_numpy(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    """Run batched inference on CUDA and return NumPy predictions."""
    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start : start + batch_size]).to(device, non_blocking=True)
            out = model(xb).detach().cpu().numpy()
            preds.append(out)
    return np.concatenate(preds, axis=0)


def _predict_tensor_on_device(model: nn.Module, X_gpu: torch.Tensor, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    n = X_gpu.shape[0]
    with torch.no_grad():
        for start in range(0, n, batch_size):
            out = model(X_gpu[start : start + batch_size]).detach().cpu().numpy()
            preds.append(out)
    return np.concatenate(preds, axis=0)


def _build_model(model_type: str, num_features: int, arch: str = "cnn_bilstm_attn") -> nn.Module:
    if arch == "cnn_lstm":
        if model_type == "point":
            return CNN_LSTM(num_features=num_features)
        elif model_type == "quantile":
            return CNN_LSTM_QR(num_features=num_features)
    elif arch == "cnn_bilstm_attn":
        if model_type == "point":
            return CNN_BiLSTM_Attn(num_features=num_features)
        elif model_type == "quantile":
            return CNN_BiLSTM_Attn_QR(num_features=num_features)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    raise ValueError(f"Unknown model_type: {model_type}")


def _compute_loss(model_type: str, preds: torch.Tensor, targets: torch.Tensor, loss_name: str = "huber") -> torch.Tensor:
    if model_type == "point":
        if loss_name == "huber":
            return _HUBER_LOSS(preds, targets)
        elif loss_name == "mse":
            return nn.functional.mse_loss(preds, targets)
        else:
            raise ValueError(f"Unknown loss_name: {loss_name}")
    else:
        return pinball_loss(preds, targets)


def _cosine_lr(base_lr: float, step: int, total_steps: int, eta_min: float = 1e-5) -> float:
    if total_steps <= 1:
        return base_lr
    t = min(max(step, 0), total_steps)
    return eta_min + 0.5 * (base_lr - eta_min) * (1.0 + math.cos(math.pi * t / total_steps))


def _shared_param_bytes(model: nn.Module) -> int:
    total = 0
    for k, v in model.state_dict().items():
        if not is_local_param_key(k):
            total += v.numel() * v.element_size()
    return total


def _val_rmse_gpu(
    model: nn.Module,
    X_val_gpu: torch.Tensor,
    y_val_np: np.ndarray,
    model_type: str,
) -> float:
    preds = _predict_tensor_on_device(model, X_val_gpu)
    y_hat = preds if model_type == "point" else preds[:, 1]
    return rmse(y_val_np, y_hat)


def _mean_val_rmse_gpu(
    model: nn.Module,
    val_gpu: Dict[str, Tuple[torch.Tensor, np.ndarray]],
    model_type: str,
) -> float:
    return float(np.mean([_val_rmse_gpu(model, val_gpu[s][0], val_gpu[s][1], model_type) for s in SUBSETS]))


def _train_local_epochs_gpu(
    model: nn.Module,
    X_gpu: torch.Tensor,
    y_gpu: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    model_type: str,
    epochs: int,
    batch_size: int = 256,
    global_params: Optional[List[torch.Tensor]] = None,
    mu: float = 0.0,
    loss_name: str = "huber",
) -> float:
    """Train model on GPU-resident tensors for `epochs` epochs with optional FedProx term."""
    model.train()
    n = X_gpu.shape[0]
    device = X_gpu.device
    total_loss = 0.0
    total_steps = 0
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_gpu[idx]
            yb = y_gpu[idx]
            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = _compute_loss(model_type, preds, yb, loss_name=loss_name)
            if global_params is not None and mu > 0.0:
                prox = 0.0
                for p, pg in zip(model.parameters(), global_params):
                    prox = prox + torch.sum((p - pg) ** 2)
                loss = loss + 0.5 * mu * prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item())
            total_steps += 1
    return total_loss / max(total_steps, 1)


def _fedavg_aggregate(
    global_model: nn.Module,
    local_states: List[Dict[str, torch.Tensor]],
    weights: List[float],
    shared_only: bool = False,
) -> None:
    """Sample-weighted synchronous aggregation of model state dicts (or backbone-only for pFedAvg)."""
    total_w = float(sum(weights))
    new_state: Dict[str, torch.Tensor] = {}
    cur_global = global_model.state_dict()
    for k in cur_global.keys():
        if shared_only and is_local_param_key(k):
            new_state[k] = cur_global[k]
            continue
        acc = None
        for st, w in zip(local_states, weights):
            t = st[k].float() * (w / total_w)
            acc = t if acc is None else acc + t
        new_state[k] = acc.to(local_states[0][k].dtype)
    global_model.load_state_dict(new_state)


def train_local_only(
    clients: Dict[str, OperatorClient],
    model_type: str,
    seed: int,
    device: torch.device,
    total_epochs: int = 80,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    arch: str = "cnn_bilstm_attn",
    loss_name: str = "huber",
) -> Tuple[Dict[str, nn.Module], Dict[str, object]]:
    """Train one independent model per operator using only its local train split."""
    t0 = time.perf_counter()
    models: Dict[str, nn.Module] = {}
    best_val_rmses: Dict[str, float] = {}
    num_features = clients[SUBSETS[0]].train.X.shape[-1]

    for idx, subset in enumerate(SUBSETS):
        seed_everything(seed + idx * 1000)
        client = clients[subset]
        X_tr_gpu = torch.from_numpy(client.train.X).to(device, non_blocking=True)
        y_tr_gpu = torch.from_numpy(client.train.y).to(device, non_blocking=True)
        X_va_gpu = torch.from_numpy(client.val.X).to(device, non_blocking=True)
        y_va_np = client.val.y

        model = _build_model(model_type, num_features, arch=arch).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs, eta_min=1e-5)

        best_val = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        for ep in range(1, total_epochs + 1):
            _train_local_epochs_gpu(
                model, X_tr_gpu, y_tr_gpu, opt, model_type,
                epochs=1, batch_size=batch_size, loss_name=loss_name,
            )
            sched.step()
            val_r = _val_rmse_gpu(model, X_va_gpu, y_va_np, model_type)
            if np.isnan(val_r):
                raise RuntimeError(f"NaN validation RMSE in local_only/{subset}")
            if val_r < best_val:
                best_val = val_r
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        models[subset] = model
        best_val_rmses[subset] = best_val
        del X_tr_gpu, y_tr_gpu, X_va_gpu

    elapsed = time.perf_counter() - t0
    num_params, num_bytes = model_num_params_and_bytes(models[SUBSETS[0]])
    info = {
        "train_time_sec": elapsed,
        "best_val_rmse_mean": float(np.mean(list(best_val_rmses.values()))),
        "best_val_rmse_per_op": best_val_rmses,
        "num_params": num_params,
        "model_size_mb": num_bytes / (1024 ** 2),
        "comm_mb_total": 0.0,
    }
    return models, info


def train_centralized(
    clients: Dict[str, OperatorClient],
    model_type: str,
    seed: int,
    device: torch.device,
    total_epochs: int = 80,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    arch: str = "cnn_bilstm_attn",
    loss_name: str = "huber",
) -> Tuple[Dict[str, nn.Module], Dict[str, object]]:
    """Upper-bound reference pooling all 4 operators' normalized train splits."""
    seed_everything(seed)
    t0 = time.perf_counter()
    X_all = np.concatenate([clients[s].train.X for s in SUBSETS], axis=0)
    y_all = np.concatenate([clients[s].train.y for s in SUBSETS], axis=0)
    num_features = X_all.shape[-1]

    X_tr_gpu = torch.from_numpy(X_all).to(device, non_blocking=True)
    y_tr_gpu = torch.from_numpy(y_all).to(device, non_blocking=True)
    val_gpu = {
        s: (torch.from_numpy(clients[s].val.X).to(device, non_blocking=True), clients[s].val.y)
        for s in SUBSETS
    }

    model = _build_model(model_type, num_features, arch=arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs, eta_min=1e-5)

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    for ep in range(1, total_epochs + 1):
        _train_local_epochs_gpu(
            model, X_tr_gpu, y_tr_gpu, opt, model_type,
            epochs=1, batch_size=batch_size, loss_name=loss_name,
        )
        sched.step()
        val_r = _mean_val_rmse_gpu(model, val_gpu, model_type)
        if np.isnan(val_r):
            raise RuntimeError("NaN validation RMSE in centralized")
        if val_r < best_val:
            best_val = val_r
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    per_op_val = {s: _val_rmse_gpu(model, val_gpu[s][0], val_gpu[s][1], model_type) for s in SUBSETS}
    del X_tr_gpu, y_tr_gpu, val_gpu

    elapsed = time.perf_counter() - t0
    num_params, num_bytes = model_num_params_and_bytes(model)
    models = {s: model for s in SUBSETS}
    info = {
        "train_time_sec": elapsed,
        "best_val_rmse_mean": best_val,
        "best_val_rmse_per_op": per_op_val,
        "num_params": num_params,
        "model_size_mb": num_bytes / (1024 ** 2),
        "comm_mb_total": 0.0,
    }
    return models, info


def train_federated(
    clients: Dict[str, OperatorClient],
    model_type: str,
    seed: int,
    device: torch.device,
    rounds: int = 40,
    local_epochs: int = 2,
    mu: float = 0.0,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    arch: str = "cnn_bilstm_attn",
    loss_name: str = "huber",
) -> Tuple[Dict[str, nn.Module], Dict[str, object]]:
    """Synchronous FedAvg (mu=0) or FedProx (mu>0) across the 4 private operators."""
    seed_everything(seed)
    t0 = time.perf_counter()
    num_features = clients[SUBSETS[0]].train.X.shape[-1]
    global_model = _build_model(model_type, num_features, arch=arch).to(device)
    local_model = _build_model(model_type, num_features, arch=arch).to(device)
    num_params, num_bytes = model_num_params_and_bytes(global_model)
    model_mb = num_bytes / (1024 ** 2)

    train_gpu = {
        s: (
            torch.from_numpy(clients[s].train.X).to(device, non_blocking=True),
            torch.from_numpy(clients[s].train.y).to(device, non_blocking=True),
        )
        for s in SUBSETS
    }
    val_gpu = {
        s: (torch.from_numpy(clients[s].val.X).to(device, non_blocking=True), clients[s].val.y)
        for s in SUBSETS
    }
    sample_counts = [float(len(clients[s].train.X)) for s in SUBSETS]
    total_equiv_epochs = rounds * local_epochs

    best_val = float("inf")
    best_state = copy.deepcopy(global_model.state_dict())
    best_round = 0
    comm_mb_total = 0.0

    for rnd in range(1, rounds + 1):
        round_lr = _cosine_lr(lr, (rnd - 1) * local_epochs, total_equiv_epochs, eta_min=1e-5)
        global_state = {k: v.clone() for k, v in global_model.state_dict().items()}
        global_params_ref = [p.detach().clone() for p in global_model.parameters()] if mu > 0.0 else None

        local_states: List[Dict[str, torch.Tensor]] = []
        for s in SUBSETS:
            local_model.load_state_dict(global_state)
            opt = torch.optim.AdamW(local_model.parameters(), lr=round_lr, weight_decay=weight_decay)
            _train_local_epochs_gpu(
                local_model,
                train_gpu[s][0],
                train_gpu[s][1],
                opt,
                model_type,
                epochs=local_epochs,
                batch_size=batch_size,
                global_params=global_params_ref,
                mu=mu,
                loss_name=loss_name,
            )
            local_states.append({k: v.detach().clone() for k, v in local_model.state_dict().items()})
            comm_mb_total += 2.0 * model_mb  # download + upload

        _fedavg_aggregate(global_model, local_states, sample_counts, shared_only=False)
        val_r = _mean_val_rmse_gpu(global_model, val_gpu, model_type)
        if np.isnan(val_r):
            raise RuntimeError(f"NaN validation RMSE in federated (mu={mu}) round {rnd}")
        if val_r < best_val:
            best_val = val_r
            best_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
            best_round = rnd

    global_model.load_state_dict(best_state)
    per_op_val = {s: _val_rmse_gpu(global_model, val_gpu[s][0], val_gpu[s][1], model_type) for s in SUBSETS}
    del train_gpu, val_gpu, local_model

    elapsed = time.perf_counter() - t0
    models = {s: global_model for s in SUBSETS}
    info = {
        "train_time_sec": elapsed,
        "best_val_rmse_mean": best_val,
        "best_val_rmse_per_op": per_op_val,
        "best_round": best_round,
        "num_params": num_params,
        "model_size_mb": model_mb,
        "comm_mb_total": comm_mb_total,
    }
    return models, info


def train_pfedavg(
    clients: Dict[str, OperatorClient],
    model_type: str,
    seed: int,
    device: torch.device,
    rounds: int = 40,
    local_epochs: int = 2,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    arch: str = "cnn_bilstm_attn",
    loss_name: str = "huber",
) -> Tuple[Dict[str, nn.Module], Dict[str, object]]:
    """Personalized FedAvg (pFedAvg): aggregate backbone only; keep local_norm & local_head local."""
    seed_everything(seed)
    t0 = time.perf_counter()
    num_features = clients[SUBSETS[0]].train.X.shape[-1]

    global_backbone_model = _build_model(model_type, num_features, arch=arch).to(device)
    init_state = {k: v.detach().clone() for k, v in global_backbone_model.state_dict().items()}

    num_params, num_bytes = model_num_params_and_bytes(global_backbone_model)
    model_mb = num_bytes / (1024 ** 2)
    shared_mb = _shared_param_bytes(global_backbone_model) / (1024 ** 2)

    local_models: Dict[str, nn.Module] = {}
    local_opts: Dict[str, torch.optim.Optimizer] = {}
    local_scheds: Dict[str, torch.optim.lr_scheduler.CosineAnnealingLR] = {}
    total_equiv_epochs = rounds * local_epochs

    for idx, s in enumerate(SUBSETS):
        m = _build_model(model_type, num_features, arch=arch).to(device)
        m.load_state_dict(init_state)
        local_models[s] = m
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=weight_decay)
        local_opts[s] = opt
        local_scheds[s] = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_equiv_epochs, eta_min=1e-5)

    train_gpu = {
        s: (
            torch.from_numpy(clients[s].train.X).to(device, non_blocking=True),
            torch.from_numpy(clients[s].train.y).to(device, non_blocking=True),
        )
        for s in SUBSETS
    }
    val_gpu = {
        s: (torch.from_numpy(clients[s].val.X).to(device, non_blocking=True), clients[s].val.y)
        for s in SUBSETS
    }
    sample_counts = [float(len(clients[s].train.X)) for s in SUBSETS]

    best_val = float("inf")
    best_states: Dict[str, Dict[str, torch.Tensor]] = {
        s: {k: v.detach().clone() for k, v in local_models[s].state_dict().items()} for s in SUBSETS
    }
    best_round = 0
    comm_mb_total = 0.0

    for rnd in range(1, rounds + 1):
        # Broadcast ONLY shared backbone parameters into each client's model (preserving local_norm & local_head)
        global_shared = {
            k: v.detach().clone()
            for k, v in global_backbone_model.state_dict().items()
            if not is_local_param_key(k)
        }
        local_states: List[Dict[str, torch.Tensor]] = []
        for s in SUBSETS:
            m = local_models[s]
            st = m.state_dict()
            for k, v in global_shared.items():
                st[k].copy_(v)
            _train_local_epochs_gpu(
                m,
                train_gpu[s][0],
                train_gpu[s][1],
                local_opts[s],
                model_type,
                epochs=local_epochs,
                batch_size=batch_size,
                loss_name=loss_name,
            )
            for _ in range(local_epochs):
                local_scheds[s].step()
            local_states.append({k: v.detach().clone() for k, v in m.state_dict().items()})
            comm_mb_total += 2.0 * shared_mb  # download + upload shared backbone ONLY

        # Aggregate ONLY shared backbone parameters
        _fedavg_aggregate(global_backbone_model, local_states, sample_counts, shared_only=True)

        # Evaluate each operator with its personalized local_norm & local_head + aggregated shared backbone
        agg_shared = {
            k: v.detach().clone()
            for k, v in global_backbone_model.state_dict().items()
            if not is_local_param_key(k)
        }
        per_op_r: List[float] = []
        for s in SUBSETS:
            m = local_models[s]
            # Evaluate on current personalized model after syncing latest shared backbone
            st_cur = m.state_dict()
            for k, v in agg_shared.items():
                st_cur[k].copy_(v)
            val_s = _val_rmse_gpu(m, val_gpu[s][0], val_gpu[s][1], model_type)
            if np.isnan(val_s):
                raise RuntimeError(f"NaN validation RMSE in pfedavg/{s} round {rnd}")
            per_op_r.append(val_s)
        val_r = float(np.mean(per_op_r))
        if val_r < best_val:
            best_val = val_r
            best_round = rnd
            best_states = {
                s: {k: v.detach().clone() for k, v in local_models[s].state_dict().items()} for s in SUBSETS
            }

    for s in SUBSETS:
        local_models[s].load_state_dict(best_states[s])
    per_op_val = {s: _val_rmse_gpu(local_models[s], val_gpu[s][0], val_gpu[s][1], model_type) for s in SUBSETS}
    del train_gpu, val_gpu, global_backbone_model

    elapsed = time.perf_counter() - t0
    info = {
        "train_time_sec": elapsed,
        "best_val_rmse_mean": best_val,
        "best_val_rmse_per_op": per_op_val,
        "best_round": best_round,
        "num_params": num_params,
        "model_size_mb": model_mb,
        "shared_backbone_mb": shared_mb,
        "comm_mb_total": comm_mb_total,
    }
    return local_models, info
