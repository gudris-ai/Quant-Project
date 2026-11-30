from __future__ import annotations

import math

import torch
from torch import nn


class TransformerStack(nn.Module):
    """Pre-norm transformer encoder with key-padding mask support (True = ignore)."""

    def __init__(self, d: int, n_layers: int, n_heads: int, ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=ff_mult * d, dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False) if n_layers > 0 else None
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.enc is not None:
            x = self.enc(x, src_key_padding_mask=pad_mask)
        return self.norm(x)


def sinusoidal(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n).float()[:, None]
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: d // 2])
    return pe


class MLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_hidden, d_out))

    def forward(self, x):
        return self.net(x)
