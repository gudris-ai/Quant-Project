"""Training loops: self-supervised pretraining, supervised fine-tuning with early stopping, and inference."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from marketformer.evaluation.metrics import daily_ic
from marketformer.models.marketformer import MarketFormer, ModelConfig, ModelDims
from marketformer.training.data import CrossSectionDataset, Panel, collate
from marketformer.training.losses import SupervisedLoss
from marketformer.utils import get_logger

log = get_logger(__name__)


def model_dims(panel: Panel, cfg) -> ModelDims:
    meta = panel.meta
    lob_shape = panel.lob.shape if panel.lob is not None else None
    return ModelDims(
        seq_len=int(cfg.model.seq_len),
        n_price=panel.seq.shape[-1],
        n_horizons=len(panel.horizons),
        n_static=panel.chars.shape[-1] if panel.chars is not None else 0,
        n_sectors=int(meta.get("n_sectors", 1)),
        n_market=panel.market.shape[-1] if panel.market is not None else 0,
        n_news=panel.news_feat.shape[-1] if panel.news_feat is not None else 0,
        news_window=int(cfg.model.get("news_window", 0)) if panel.news_feat is not None else 0,
        lob_levels=lob_shape[2] if lob_shape else 0,
        lob_channels=lob_shape[3] if lob_shape else 0,
        lob_extra=panel.lob_extra.shape[-1] if panel.lob_extra is not None else 0,
    )


def build_model(panel: Panel, cfg) -> MarketFormer:
    mc = cfg.model
    keys = ModelConfig.__dataclass_fields__.keys()
    mcfg = ModelConfig(**{k: v for k, v in dict(mc).items() if k in keys})
    return MarketFormer(model_dims(panel, cfg), mcfg)


def to_device(b: dict, dev) -> dict:
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def make_loader(ds, batch_dates: int, shuffle: bool, workers: int) -> DataLoader:
    return DataLoader(ds, batch_size=batch_dates, shuffle=shuffle, collate_fn=collate, num_workers=workers,
                      persistent_workers=workers > 0, drop_last=False)


def cosine_lr(step: int, total: int, warmup: int, base: float, floor: float = 0.05) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))


def _datasets(panel: Panel, cfg, idx, train: bool, require_target: bool = True):
    tc = cfg.train
    return CrossSectionDataset(panel, idx, int(cfg.model.seq_len), int(cfg.model.get("news_window", 0)),
                               max_assets=int(tc.max_assets) if train and tc.get("max_assets") else None,
                               train=train, require_target=require_target)


def pretrain(model: MarketFormer, panel: Panel, cfg, train_idx: np.ndarray, dev="cpu") -> dict:
    pc = cfg.pretrain
    ds = _datasets(panel, cfg, train_idx, train=True, require_target=False)
    dl = make_loader(ds, int(cfg.train.batch_dates), True, int(cfg.train.workers))
    opt = torch.optim.AdamW(model.parameters(), lr=float(pc.lr), weight_decay=float(cfg.train.weight_decay))
    cap = int(pc.get("max_steps_per_epoch") or cfg.train.get("max_steps_per_epoch") or 10**9)
    steps_per_epoch = min(len(dl), cap)
    total = int(pc.epochs) * steps_per_epoch
    step, hist = 0, []
    model.train()
    for ep in range(int(pc.epochs)):
        t0, agg = time.time(), []
        for i, b in enumerate(dl):
            if i >= steps_per_epoch:
                break
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, total, max(1, total // 20), float(pc.lr))
            loss, parts = model.pretrain_loss(to_device(b, dev), float(pc.mask_ratio))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            agg.append(parts)
            if (i + 1) % 100 == 0:
                log.info("pretrain ep %d step %d/%d %.0fs loss %.4f", ep, i + 1, steps_per_epoch, time.time() - t0,
                         float(loss))
        mean = pd.DataFrame(agg).mean().to_dict()
        hist.append(mean)
        log.info("pretrain ep %d %.0fs %s", ep, time.time() - t0, {k: round(v, 4) for k, v in mean.items()})
    return {"history": hist}


@torch.no_grad()
def predict(model: MarketFormer, panel: Panel, cfg, idx: np.ndarray, dev="cpu") -> pd.DataFrame:
    ds = _datasets(panel, cfg, idx, train=False, require_target=False)
    dl = make_loader(ds, int(cfg.train.batch_dates), False, int(cfg.train.workers))
    model.eval()
    rows = []
    H = len(panel.horizons)
    qs = model.cfg.quantiles
    mid = len(qs) // 2
    for b in dl:
        out = model(to_device(b, dev))
        s = out["score"].cpu().numpy()
        q = out["quantiles"].cpu().numpy()
        for g in range(len(b["t"])):
            m = b["stock_mask"][g].numpy()
            a = b["assets"][g].numpy()[m]
            t = int(b["t"][g])
            d = {"t": np.full(len(a), t), "asset": a}
            for h in range(H):
                d[f"score_{h}"] = s[g, m, h]
                d[f"median_{h}"] = q[g, m, h, mid]
                d[f"iqr_{h}"] = q[g, m, h, -2] - q[g, m, h, 1] if len(qs) >= 4 else q[g, m, h, -1] - q[g, m, h, 0]
                for k in range(len(qs)):
                    d[f"q{h}_{k}"] = q[g, m, h, k]
            rows.append(pd.DataFrame(d))
    df = pd.concat(rows, ignore_index=True)
    df["date"] = panel.dates[df["t"].values]
    df["ticker"] = np.asarray(panel.tickers)[df["asset"].values]
    return df


def evaluate_ic(model, panel: Panel, cfg, idx, dev="cpu", horizon: int | None = None) -> dict:
    pred = predict(model, panel, cfg, idx, dev)
    out = {}
    for h in range(len(panel.horizons)):
        y = panel.target[pred["t"].values, pred["asset"].values, h]
        m = panel.target_mask[pred["t"].values, pred["asset"].values, h]
        ic = daily_ic(pred.loc[m, "t"].values, pred.loc[m, f"score_{h}"].values, y[m])
        out[f"ic_{h}"] = float(np.nanmean(ic)) if len(ic) else float("nan")
    return out


def fit(model: MarketFormer, panel: Panel, cfg, train_idx, val_idx, dev="cpu", ckpt: Path | None = None,
        epochs: int | None = None) -> dict:
    tc = cfg.train
    ds = _datasets(panel, cfg, train_idx, train=True)
    dl = make_loader(ds, int(tc.batch_dates), True, int(tc.workers))
    loss_fn = SupervisedLoss(model.cfg.quantiles, list(tc.horizon_weights), float(tc.ic_weight),
                             float(tc.get("listnet_weight", 0.0)), float(tc.get("quantile_weight", 1.0)))
    opt = torch.optim.AdamW(model.parameters(), lr=float(tc.lr), weight_decay=float(tc.weight_decay))
    steps_per_epoch = min(len(dl), int(tc.get("max_steps_per_epoch", 10**9)))
    epochs = int(epochs or tc.epochs)
    total = epochs * steps_per_epoch
    sel_h = int(tc.select_horizon)
    best, best_state, bad, step, hist = -np.inf, None, 0, 0, []
    for ep in range(epochs):
        model.train()
        t0, agg = time.time(), []
        for i, b in enumerate(dl):
            if i >= steps_per_epoch:
                break
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, total, max(1, total // 20), float(tc.lr))
            b = to_device(b, dev)
            out = model(b)
            loss, parts = loss_fn(out, b["target"], b["target_mask"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc.grad_clip))
            opt.step()
            step += 1
            agg.append({"loss": float(loss.detach()), **parts})
            if (i + 1) % 100 == 0:
                log.info("ep %d step %d/%d %.0fs loss %.4f", ep, i + 1, steps_per_epoch, time.time() - t0, float(loss))
        tr = pd.DataFrame(agg).mean().to_dict()
        val = evaluate_ic(model, panel, cfg, val_idx, dev)
        score = val[f"ic_{sel_h}"]
        hist.append({"epoch": ep, **tr, **{f"val_{k}": v for k, v in val.items()}})
        log.info("ep %d %.0fs loss %.4f val %s", ep, time.time() - t0, tr["loss"],
                 {k: round(v, 4) for k, v in val.items()})
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ckpt is not None:
                torch.save(best_state, ckpt)
        else:
            bad += 1
            if bad >= int(tc.patience):
                log.info("early stop at epoch %d (best val ic_%d %.4f)", ep, sel_h, best)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"history": hist, "best_val": best}
