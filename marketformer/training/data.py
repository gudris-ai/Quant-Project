"""Panel loader and date-sampled datasets.

A sample is one *date* (or bar): the full cross-section of tradable assets with their modality windows. Batches
stack several dates, padding the asset axis.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from marketformer.utils import load_json


class Panel:
    """Memory-mapped processed panel (equity or crypto) with standardized training targets."""

    def __init__(self, root: str | Path, mmap: bool = True, news_resid: bool = False):
        self.root = Path(root)
        mode = "r" if mmap else None
        ld = lambda n: np.load(self.root / f"{n}.npy", mmap_mode=mode)  # noqa: E731
        self.meta = load_json(self.root / "meta.json")
        self.dates = np.load(self.root / "dates.npy")
        self.tickers = json.loads((self.root / "tickers.json").read_text())
        self.seq = ld("seq")
        self.chars = ld("chars") if (self.root / "chars.npy").exists() else None
        self.market = np.load(self.root / "market.npy") if (self.root / "market.npy").exists() else None
        self.sector = np.load(self.root / "sector.npy")
        self.member = np.load(self.root / "member.npy")
        self.tradable = np.load(self.root / "tradable.npy")
        self.fwd = np.load(self.root / "fwd.npy")
        has_news = (self.root / "news_idx.npy").exists() and len(self.meta.get("news", [])) > 0
        self.news_idx = np.load(self.root / "news_idx.npy") if has_news else None
        self.news_feat = np.load(self.root / "news_feat.npy") if has_news else None
        self.lob = ld("lob") if (self.root / "lob.npy").exists() else None
        self.lob_extra = ld("lob_extra") if (self.root / "lob_extra.npy").exists() else None
        self.horizons = self.meta["horizons"]
        self.universe = self.member & self.tradable
        if news_resid and self.news_feat is not None and self.chars is not None:
            self.news_feat = residualize_news(self.news_idx, self.news_feat, self.chars, self.universe)
        self.target, self.target_mask = self._standardize_targets()

    def _standardize_targets(self, clip: float = 4.0):
        """Cross-sectionally demeaned, std-scaled and clipped forward returns (market-neutral targets)."""
        y = self.fwd.copy()
        m = self.universe[..., None] & np.isfinite(y)
        y = np.where(m, y, np.nan)
        mu = np.nanmean(y, axis=1, keepdims=True)
        sd = np.nanstd(y, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.clip((y - mu) / sd, -clip, clip)
        enough = m.sum(axis=1, keepdims=True) >= 5
        m = m & enough & np.isfinite(z)
        return np.nan_to_num(z, nan=0.0).astype(np.float32), m

    @property
    def n_dates(self) -> int:
        return len(self.dates)

    def date_index(self, d) -> int:
        return int(np.searchsorted(self.dates, np.datetime64(d, "D") if isinstance(d, str) else d))


class CrossSectionDataset(Dataset):
    def __init__(self, panel: Panel, date_idx: np.ndarray, seq_len: int, news_window: int = 0,
                 max_assets: int | None = None, train: bool = True, require_target: bool = True):
        self.p = panel
        self.L = seq_len
        self.K = news_window
        self.max_assets = max_assets
        self.train = train
        idx = np.asarray(date_idx)
        idx = idx[idx >= seq_len - 1]
        if require_target:
            idx = idx[panel.target_mask[idx].any(axis=(1, 2))]
        self.date_idx = idx[panel.universe[idx].sum(1) >= 5]

    def __len__(self) -> int:
        return len(self.date_idx)

    def __getitem__(self, k: int) -> dict:
        p, t, L = self.p, int(self.date_idx[k]), self.L
        assets = np.flatnonzero(p.universe[t])
        if self.max_assets and len(assets) > self.max_assets:
            if self.train:
                assets = np.sort(np.random.choice(assets, self.max_assets, replace=False))
            else:
                assets = assets[: self.max_assets]
        sl = slice(t - L + 1, t + 1)
        out = {
            "t": np.int64(t),
            "assets": assets.astype(np.int64),
            "price": np.asarray(p.seq[sl][:, assets]).transpose(1, 0, 2).astype(np.float32),
            "sector": p.sector[assets].astype(np.int64),
            "target": p.target[t, assets],
            "target_mask": p.target_mask[t, assets],
        }
        if p.chars is not None:
            out["static"] = np.asarray(p.chars[t, assets], dtype=np.float32)
        if p.market is not None:
            out["market"] = p.market[sl].astype(np.float32)
        if p.news_idx is not None and self.K:
            ni = p.news_idx[t - self.K + 1 : t + 1][:, assets].T  # [N, K]
            present = ni >= 0
            feat = p.news_feat[np.where(present, ni, 0)].astype(np.float32)
            feat[~present] = 0.0
            out["news"], out["news_present"] = feat, present
        if p.lob is not None:
            out["lob"] = np.asarray(p.lob[sl][:, assets]).transpose(1, 0, 2, 3).astype(np.float32)
            if p.lob_extra is not None:
                out["lob_extra"] = np.asarray(p.lob_extra[sl][:, assets]).transpose(1, 0, 2).astype(np.float32)
        return out


def collate(items: list[dict]) -> dict:
    G = len(items)
    N = max(len(it["assets"]) for it in items)
    out: dict = {"t": torch.tensor([it["t"] for it in items])}
    mask = torch.zeros(G, N, dtype=torch.bool)
    for g, it in enumerate(items):
        mask[g, : len(it["assets"])] = True
    out["stock_mask"] = mask
    for key in items[0]:
        if key == "t":
            continue
        if key == "market":
            out[key] = torch.from_numpy(np.stack([it[key] for it in items]))
            continue
        first = items[0][key]
        shape = (G, N, *first.shape[1:])
        fill = -1 if key == "assets" else (float("nan") if key == "static" else 0)
        arr = np.full(shape, fill, dtype=first.dtype)
        for g, it in enumerate(items):
            arr[g, : len(it[key])] = it[key]
        out[key] = torch.from_numpy(arr)
    out["target_mask"] = out["target_mask"] & mask[..., None]
    return out


def residualize_news(news_idx, news_feat, chars, universe, ridge: float = 1.0, min_obs: int = 20) -> np.ndarray:
    """"News shocks" (Didisheim, Kelly et al. 2026): per date, remove the part of each stock's news embedding
    that is linearly predictable from its characteristics, keeping only the surprising content.

    Uses only same-date cross-sectional information, so it introduces no look-ahead.
    """
    out = np.asarray(news_feat, dtype=np.float32).copy()
    for t in range(news_idx.shape[0]):
        a = np.flatnonzero((news_idx[t] >= 0) & universe[t])
        if len(a) < min_obs:
            continue
        rows = news_idx[t, a]
        x = np.nan_to_num(np.asarray(chars[t, a], dtype=np.float32))
        x = np.concatenate([np.ones((len(a), 1), np.float32), x], 1)
        y = out[rows]
        reg = ridge * np.eye(x.shape[1], dtype=np.float32)
        reg[0, 0] = 0
        beta = np.linalg.solve(x.T @ x + reg, x.T @ y)
        out[rows] = y - x @ beta
    return out
