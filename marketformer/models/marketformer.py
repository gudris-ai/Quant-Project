"""MarketFormer: modality encoders -> cross-modal fusion per asset -> cross-sectional attention -> heads."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from marketformer.models.encoders import LOBEncoder, NewsEncoder, PatchSeriesEncoder, StaticEncoder
from marketformer.models.layers import TransformerStack

MODALITIES = ["price", "lob", "news", "static", "market"]


@dataclass
class ModelDims:
    seq_len: int
    n_price: int
    n_horizons: int
    n_static: int = 0
    n_sectors: int = 1
    n_market: int = 0
    n_news: int = 0
    news_window: int = 0
    lob_levels: int = 0
    lob_channels: int = 0
    lob_extra: int = 0


@dataclass
class ModelConfig:
    d_model: int = 64
    n_heads: int = 4
    patch_len: int = 8
    price_layers: int = 2
    news_layers: int = 1
    market_layers: int = 1
    fusion_layers: int = 2
    cs_layers: int = 2
    dropout: float = 0.1
    modality_dropout: float = 0.1
    quantiles: list[float] = field(default_factory=lambda: [0.1, 0.25, 0.5, 0.75, 0.9])
    use_cross_section: bool = True
    market_gate: bool = True
    wide: bool = True  # linear skip path from static characteristics to score/median (wide & deep)
    disabled: list[str] = field(default_factory=list)


class MarketFormer(nn.Module):
    def __init__(self, dims: ModelDims, cfg: ModelConfig):
        super().__init__()
        self.dims, self.cfg = dims, cfg
        d = cfg.d_model
        self.enabled = {m: m not in cfg.disabled for m in MODALITIES}
        self.enabled["lob"] &= dims.lob_levels > 0
        self.enabled["news"] &= dims.n_news > 0
        self.enabled["static"] &= dims.n_static > 0 or dims.n_sectors > 1
        self.enabled["market"] &= dims.n_market > 0

        self.price_enc = PatchSeriesEncoder(dims.n_price, dims.seq_len, cfg.patch_len, d, cfg.price_layers,
                                            cfg.n_heads, cfg.dropout)
        if self.enabled["lob"]:
            self.lob_enc = LOBEncoder(dims.lob_levels, dims.lob_channels, dims.lob_extra, dims.seq_len,
                                      cfg.patch_len, d, cfg.price_layers, cfg.n_heads, cfg.dropout)
        if self.enabled["news"]:
            self.news_enc = NewsEncoder(dims.n_news, dims.news_window, d, cfg.news_layers, cfg.n_heads, cfg.dropout)
        if self.enabled["static"]:
            self.static_enc = StaticEncoder(max(dims.n_static, 1), dims.n_sectors, d, cfg.dropout)
        if self.enabled["market"]:
            self.market_enc = PatchSeriesEncoder(dims.n_market, dims.seq_len, cfg.patch_len, d, cfg.market_layers,
                                                 cfg.n_heads, cfg.dropout)
        # Market-guided feature gating (MASTER, Li et al. 2024): the latest market state rescales price features.
        self.market_gate = (nn.Sequential(nn.Linear(dims.n_market, d), nn.GELU(), nn.Linear(d, dims.n_price))
                            if self.enabled["market"] and cfg.market_gate else None)
        self.type_emb = nn.Embedding(len(MODALITIES) + 1, d)  # +1 for CLS
        self.cls = nn.Parameter(torch.randn(d) * 0.02)
        self.fusion = TransformerStack(d, cfg.fusion_layers, cfg.n_heads, dropout=cfg.dropout)
        self.cs = (TransformerStack(d, cfg.cs_layers, cfg.n_heads, dropout=cfg.dropout)
                   if cfg.use_cross_section else None)
        H, Q = dims.n_horizons, len(cfg.quantiles)
        self.q_head = nn.Linear(2 * d if self.cs is not None else d, H * Q)
        self.s_head = nn.Linear(2 * d if self.cs is not None else d, H)
        self.wide = None
        if cfg.wide and self.enabled["static"] and dims.n_static:
            self.wide = nn.Linear(2 * dims.n_static, 2 * H)
            nn.init.zeros_(self.wide.weight)
            nn.init.zeros_(self.wide.bias)
        # pretraining decoders
        self.dec_price = nn.Linear(d, cfg.patch_len * dims.n_price)
        self.dec_news = nn.Linear(d, dims.n_news) if self.enabled["news"] else None
        self.dec_static = nn.Linear(d, dims.n_static) if self.enabled["static"] and dims.n_static else None
        self.dec_lob = (nn.Linear(d, cfg.patch_len * (dims.lob_levels * dims.lob_channels + dims.lob_extra))
                        if self.enabled["lob"] else None)
        self.register_buffer("q_levels", torch.tensor(cfg.quantiles), persistent=False)

    # ------------------------------------------------------------------ encoding
    def _tokens(self, b: dict, masks: dict | None = None):
        """Encode all modalities for flattened assets. Returns tokens [M, T, d], pad [M, T], spans."""
        G, N = b["price"].shape[:2]
        M = G * N
        masks = masks or {}
        flat = lambda x: x.reshape(M, *x.shape[2:])  # noqa: E731
        toks, pads, spans = [], [], {}
        pos = 1

        def add(name, t, p):
            nonlocal pos
            t = t + self.type_emb.weight[MODALITIES.index(name)]
            toks.append(t)
            pads.append(p)
            spans[name] = (pos, pos + t.shape[1])
            pos += t.shape[1]

        price = b["price"]
        if self.market_gate is not None and self.enabled["market"]:
            gate = 2 * torch.sigmoid(self.market_gate(b["market"][:, -1]))  # [G, F], 1.0 at init-ish
            price = price * gate[:, None, None, :]
        t, p = self.price_enc(flat(price), masks.get("price"))
        add("price", t, p)
        if self.enabled["lob"]:
            t, p = self.lob_enc(flat(b["lob"]), flat(b["lob_extra"]) if "lob_extra" in b else None, masks.get("lob"))
            add("lob", t, p)
        if self.enabled["news"]:
            present, x = flat(b["news_present"]), flat(b["news"])
            if "news" in masks:
                present = present & ~masks["news"]
                x = x.masked_fill(masks["news"][..., None], 0.0)
            t, p = self.news_enc(x, present)
            add("news", t, p)
        if self.enabled["static"]:
            x = flat(b["static"]) if self.dims.n_static else torch.zeros(M, 1, device=b["price"].device)
            if "static" in masks:
                x = torch.where(masks["static"], torch.full_like(x, float("nan")), x)
            t, p = self.static_enc(x, flat(b["sector"]) if "sector" in b else None)
            add("static", t, p)
        if self.enabled["market"]:
            mt, _ = self.market_enc(b["market"])  # [G, P, d]
            mt = mt.mean(dim=1, keepdim=True)  # [G, 1, d]
            mt = mt[:, None].expand(G, N, 1, mt.shape[-1]).reshape(M, 1, -1)
            add("market", mt, torch.zeros(M, 1, dtype=torch.bool, device=mt.device))
        cls = (self.cls + self.type_emb.weight[-1]).expand(M, 1, -1)
        tok = torch.cat([cls, *toks], dim=1)
        pad = torch.cat([torch.zeros(M, 1, dtype=torch.bool, device=tok.device), *pads], dim=1)
        return tok, pad, spans

    def _modality_dropout(self, pad: torch.Tensor, spans: dict) -> torch.Tensor:
        p = self.cfg.modality_dropout
        if not self.training or p <= 0:
            return pad
        pad = pad.clone()
        for name, (a, z) in spans.items():
            if name == "price":
                continue
            drop = torch.rand(pad.shape[0], device=pad.device) < p
            pad[drop, a:z] = True
        return pad

    def encode(self, b: dict, masks: dict | None = None):
        G, N = b["price"].shape[:2]
        tok, pad, spans = self._tokens(b, masks)
        pad = self._modality_dropout(pad, spans)
        self._static_off = pad[:, spans["static"][0]].reshape(G, N) if "static" in spans else None
        fused = self.fusion(tok, pad)
        h = fused[:, 0].reshape(G, N, -1)
        if self.cs is not None:
            valid = b["stock_mask"]
            safe = valid.clone()
            safe[~valid.any(1), 0] = True
            z = self.cs(h, ~safe)
            h = torch.cat([h, z], dim=-1)
        return h, fused, spans

    def forward(self, b: dict) -> dict:
        h, _, _ = self.encode(b)
        G, N, _ = h.shape
        H, Q = self.dims.n_horizons, len(self.cfg.quantiles)
        raw = self.q_head(h).reshape(G, N, H, Q)
        mid = Q // 2
        med = raw[..., mid : mid + 1]
        up = nn.functional.softplus(raw[..., mid + 1 :]).cumsum(-1)
        down = nn.functional.softplus(raw[..., :mid]).flip(-1).cumsum(-1).flip(-1)
        q = torch.cat([med - down, med, med + up], dim=-1)  # monotone (non-crossing) quantiles
        score = self.s_head(h).reshape(G, N, H)
        if self.wide is not None and self._static_off is not None:
            x = b["static"]
            w = self.wide(torch.cat([torch.nan_to_num(x), torch.isnan(x).float()], -1)).reshape(G, N, 2, H)
            w = w * (~self._static_off)[..., None, None]  # follows static ablation / modality dropout
            score = score + w[..., 0, :]
            q = q + w[..., 1, :, None]
        return {"quantiles": q, "score": score, "embedding": h}

    # ------------------------------------------------------------------ self-supervised pretraining
    def pretrain_loss(self, b: dict, mask_ratio: float = 0.3) -> tuple[torch.Tensor, dict]:
        G, N = b["price"].shape[:2]
        M = G * N
        dev = b["price"].device
        n_p = self.price_enc.n_patches
        masks = {"price": torch.rand(M, n_p, device=dev) < mask_ratio}
        if self.enabled["lob"]:
            masks["lob"] = torch.rand(M, n_p, device=dev) < mask_ratio
        if self.enabled["news"]:
            draw = torch.rand(M, self.dims.news_window, device=dev) < mask_ratio
            masks["news"] = draw & b["news_present"].reshape(M, -1)
        if self.dec_static is not None:
            masks["static"] = torch.rand(M, self.dims.n_static, device=dev) < mask_ratio
        _, fused, spans = self.encode(b, masks)
        valid = b["stock_mask"].reshape(M)
        losses = {}
        a, z = spans["price"]
        target = self.price_enc.patchify(b["price"].reshape(M, *b["price"].shape[2:]))
        pred = self.dec_price(fused[:, a:z])
        m = masks["price"] & valid[:, None]
        losses["price"] = ((pred - target) ** 2).mean(-1)[m].mean() if m.any() else pred.sum() * 0
        if self.dec_news is not None:
            a, z = spans["news"]
            pred = self.dec_news(fused[:, a:z])
            tgt = b["news"].reshape(M, self.dims.news_window, -1)
            m = masks["news"] & valid[:, None]
            losses["news"] = ((pred - tgt) ** 2).mean(-1)[m].mean() if m.any() else pred.sum() * 0
        if self.dec_static is not None:
            pred = self.dec_static(fused[:, 0])
            tgt = b["static"].reshape(M, -1)
            m = masks["static"] & ~torch.isnan(tgt) & valid[:, None]
            losses["static"] = ((pred - torch.nan_to_num(tgt)) ** 2)[m].mean() if m.any() else pred.sum() * 0
        if self.dec_lob is not None:
            a, z = spans["lob"]
            lb = b["lob"].reshape(M, *b["lob"].shape[2:])
            Bm, L, K, C = lb.shape
            raw = lb.reshape(Bm, L, K * C)
            if "lob_extra" in b:
                raw = torch.cat([raw, b["lob_extra"].reshape(Bm, L, -1)], -1)
            tgt = raw.reshape(Bm, self.price_enc.n_patches, -1)
            pred = self.dec_lob(fused[:, a:z])
            m = masks["lob"] & valid[:, None]
            losses["lob"] = ((pred - tgt) ** 2).mean(-1)[m].mean() if m.any() else pred.sum() * 0
        return sum(losses.values()), {k: float(v.detach()) for k, v in losses.items()}
