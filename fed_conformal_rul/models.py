"""Hybrid CNN-LSTM architectures for point and quantile RUL prediction."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn


class CNNLSTMBackbone(nn.Module):
    """Shared feature extractor: 1D Conv (64, k=3, ReLU) -> 2-layer LSTM (64, drop=0.2) -> LayerNorm."""

    def __init__(self, num_features: int, conv_filters: int = 64, lstm_hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=num_features, out_channels=conv_filters, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            input_size=conv_filters,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(lstm_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        h = x.transpose(1, 2)        # (B, F, T)
        h = self.conv(h)             # (B, C, T)
        h = h.transpose(1, 2)        # (B, T, C)
        h, _ = self.lstm(h)          # (B, T, H)
        last = h[:, -1, :]           # (B, H)
        return self.norm(last)


class CNN_LSTM(nn.Module):
    """Point prediction Hybrid CNN-LSTM: backbone -> MLP (64 -> 32 -> 1)."""

    def __init__(self, num_features: int, conv_filters: int = 64, lstm_hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.backbone = CNNLSTMBackbone(num_features, conv_filters, lstm_hidden, dropout)
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)).squeeze(-1)


class CNN_LSTM_QR(nn.Module):
    """Quantile Regression Hybrid CNN-LSTM outputting [q05, q50, q95]."""

    def __init__(
        self,
        num_features: int,
        conv_filters: int = 64,
        lstm_hidden: int = 64,
        dropout: float = 0.2,
        quantiles: Tuple[float, ...] = (0.05, 0.50, 0.95),
    ):
        super().__init__()
        self.quantiles = quantiles
        self.backbone = CNNLSTMBackbone(num_features, conv_filters, lstm_hidden, dropout)
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden, 32),
            nn.ReLU(),
            nn.Linear(32, len(quantiles)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def pinball_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    quantiles: Tuple[float, ...] = (0.05, 0.50, 0.95),
) -> torch.Tensor:
    """Multi-quantile pinball loss summed/averaged across quantiles and batch."""
    losses = []
    targets_exp = targets.unsqueeze(-1)
    for i, q in enumerate(quantiles):
        err = targets_exp - preds[:, i : i + 1]
        losses.append(torch.maximum(q * err, (q - 1.0) * err))
    return torch.cat(losses, dim=-1).mean()


def model_num_params_and_bytes(model: nn.Module) -> Tuple[int, int]:
    """Return total trainable parameter count and float32 byte size."""
    num_params = sum(p.numel() for p in model.parameters())
    num_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    return num_params, num_bytes


class TemporalAttentionPool(nn.Module):
    """Lightweight additive temporal attention pooling: 128 -> 64 -> Tanh -> 1 + softmax."""

    def __init__(self, embed_dim: int = 128, attn_dim: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, D)
        scores = self.proj(h)                      # (B, T, 1)
        weights = torch.softmax(scores, dim=1)     # (B, T, 1)
        return torch.sum(weights * h, dim=1)       # (B, D)


class CNNBiLSTMAttnBackbone(nn.Module):
    """Shared backbone: Conv1d(14->64, k=3) + ReLU + Dropout(0.15) -> 2-layer BiLSTM(64) -> AttnPool."""

    def __init__(
        self,
        num_features: int,
        conv_filters: int = 64,
        lstm_hidden: int = 64,
        conv_dropout: float = 0.15,
        lstm_dropout: float = 0.2,
        attn_dim: int = 64,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=num_features, out_channels=conv_filters, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(conv_dropout),
        )
        self.bilstm = nn.LSTM(
            input_size=conv_filters,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        self.attention = TemporalAttentionPool(embed_dim=lstm_hidden * 2, attn_dim=attn_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        h = x.transpose(1, 2)        # (B, F, T)
        h = self.conv(h)             # (B, C, T)
        h = h.transpose(1, 2)        # (B, T, C)
        h, _ = self.bilstm(h)        # (B, T, 2*H)
        return self.attention(h)     # (B, 2*H)


class CNN_BiLSTM_Attn(nn.Module):
    """Point prediction CNN-BiLSTM-Attention with clearly separated local_norm and local_head."""

    LOCAL_PREFIXES: Tuple[str, ...] = ("local_norm.", "local_head.")

    def __init__(
        self,
        num_features: int = 14,
        conv_filters: int = 64,
        lstm_hidden: int = 64,
        conv_dropout: float = 0.15,
        lstm_dropout: float = 0.2,
        attn_dim: int = 64,
    ):
        super().__init__()
        embed_dim = lstm_hidden * 2
        self.backbone = CNNBiLSTMAttnBackbone(
            num_features=num_features,
            conv_filters=conv_filters,
            lstm_hidden=lstm_hidden,
            conv_dropout=conv_dropout,
            lstm_dropout=lstm_dropout,
            attn_dim=attn_dim,
        )
        self.local_norm = nn.LayerNorm(embed_dim)
        self.local_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        feat = self.local_norm(feat)
        return self.local_head(feat).squeeze(-1)


class CNN_BiLSTM_Attn_QR(nn.Module):
    """Quantile Regression CNN-BiLSTM-Attention outputting [q05, q50, q95]."""

    LOCAL_PREFIXES: Tuple[str, ...] = ("local_norm.", "local_head.")

    def __init__(
        self,
        num_features: int = 14,
        conv_filters: int = 64,
        lstm_hidden: int = 64,
        conv_dropout: float = 0.15,
        lstm_dropout: float = 0.2,
        attn_dim: int = 64,
        quantiles: Tuple[float, ...] = (0.05, 0.50, 0.95),
    ):
        super().__init__()
        self.quantiles = quantiles
        embed_dim = lstm_hidden * 2
        self.backbone = CNNBiLSTMAttnBackbone(
            num_features=num_features,
            conv_filters=conv_filters,
            lstm_hidden=lstm_hidden,
            conv_dropout=conv_dropout,
            lstm_dropout=lstm_dropout,
            attn_dim=attn_dim,
        )
        self.local_norm = nn.LayerNorm(embed_dim)
        self.local_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, len(quantiles)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        feat = self.local_norm(feat)
        return self.local_head(feat)


def is_local_param_key(key: str) -> bool:
    """Return True if a state_dict key belongs to the personalized local modules."""
    return key.startswith("local_norm.") or key.startswith("local_head.")
