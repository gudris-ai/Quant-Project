"""Per-modality encoders. Each returns tokens [B, T_m, d] and a padding mask [B, T_m] (True = missing)."""
from __future__ import annotations

import torch
from torch import nn

from marketformer.models.layers import MLP, TransformerStack, sinusoidal


class PatchSeriesEncoder(nn.Module):
    """PatchTST-style encoder: split a [B, L, F] series into non-overlapping patches of length P, embed each
    patch (all channels jointly) as one token, add positional encoding and run a transformer."""

    def __init__(self, n_features: int, seq_len: int, patch_len: int, d: int, n_layers: int, n_heads: int,
                 dropout: float):
        super().__init__()
        assert seq_len % patch_len == 0, "seq_len must be a multiple of patch_len"
        self.P = patch_len
        self.n_patches = seq_len // patch_len
        self.proj = nn.Linear(patch_len * n_features, d)
        self.register_buffer("pos", sinusoidal(self.n_patches, d), persistent=False)
        self.mask_token = nn.Parameter(torch.zeros(d))
        self.tf = TransformerStack(d, n_layers, n_heads, dropout=dropout)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        B, L, F = x.shape
        return x.reshape(B, self.n_patches, self.P * F)

    def forward(self, x: torch.Tensor, patch_mask: torch.Tensor | None = None):
        tok = self.proj(self.patchify(x))
        if patch_mask is not None:  # masked-patch pretraining: replace selected patches by a learned token
            tok = torch.where(patch_mask[..., None], self.mask_token.expand_as(tok), tok)
        tok = self.tf(tok + self.pos)
        return tok, torch.zeros(tok.shape[:2], dtype=torch.bool, device=tok.device)


class LOBEncoder(nn.Module):
    """DeepLOB-inspired order-book encoder.

    Input ``[B, L, n_levels, C]``: per time step a depth profile over price levels with C channels (e.g. log
    depth, imbalance). A small CNN mixes neighbouring levels (capturing book shape), the level axis is
    flattened, and the resulting per-step vectors are concatenated with ``extra`` flow features ``[B, L, Fe]``
    before patch-transformer encoding over time.
    """

    def __init__(self, n_levels: int, n_channels: int, n_extra: int, seq_len: int, patch_len: int, d: int,
                 n_layers: int, n_heads: int, dropout: float, conv_ch: int = 16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_channels, conv_ch, kernel_size=2), nn.GELU(),
            nn.Conv1d(conv_ch, conv_ch, kernel_size=2), nn.GELU(),
        )
        lob_dim = conv_ch * (n_levels - 2)
        self.step = nn.Linear(lob_dim + n_extra, d)
        self.series = PatchSeriesEncoder(d, seq_len, patch_len, d, n_layers, n_heads, dropout)

    def forward(self, lob: torch.Tensor, extra: torch.Tensor | None = None, patch_mask=None):
        B, L, K, C = lob.shape
        z = self.conv(lob.reshape(B * L, K, C).transpose(1, 2)).reshape(B, L, -1)
        if extra is not None:
            z = torch.cat([z, extra], dim=-1)
        return self.series(self.step(z), patch_mask)


class NewsEncoder(nn.Module):
    """Daily news tokens over the last K days (most recent last). Days without news are masked out."""

    def __init__(self, n_features: int, window: int, d: int, n_layers: int, n_heads: int, dropout: float):
        super().__init__()
        self.proj = MLP(n_features, 2 * d, d, dropout)
        self.age = nn.Embedding(window, d)
        self.tf = TransformerStack(d, n_layers, n_heads, dropout=dropout)
        self.window = window

    def forward(self, x: torch.Tensor, present: torch.Tensor):
        B, K, _ = x.shape
        age = torch.arange(K - 1, -1, -1, device=x.device)
        tok = self.proj(x) + self.age(age)[None]
        pad = ~present
        # rows with no news at all: keep one dummy key so attention is well-defined, mask it later
        all_missing = pad.all(dim=1)
        pad_safe = pad.clone()
        pad_safe[all_missing, -1] = False
        tok = self.tf(tok, pad_safe)
        return tok, pad


class StaticEncoder(nn.Module):
    """Characteristics/fundamentals (+ missing indicators) and sector embedding -> one token."""

    def __init__(self, n_features: int, n_sectors: int, d: int, dropout: float):
        super().__init__()
        self.mlp = MLP(2 * n_features, 2 * d, d, dropout)
        self.sector = nn.Embedding(max(n_sectors, 1), d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, sector: torch.Tensor | None = None):
        miss = torch.isnan(x)
        z = torch.cat([torch.nan_to_num(x, nan=0.0), miss.float()], dim=-1)
        tok = self.mlp(z)
        if sector is not None:
            tok = tok + self.sector(sector)
        tok = self.norm(tok)[:, None]
        return tok, torch.zeros(tok.shape[:2], dtype=torch.bool, device=tok.device)
