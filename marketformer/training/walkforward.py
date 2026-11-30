"""Walk-forward (expanding window) training with purged/embargoed validation and test splits.

For each test year Y:
    train  = [first usable day, val_start - embargo)
    val    = [val_start, test_start - embargo)     (``val_days`` trading days)
    test   = all trading days in year Y
The embargo (>= longest target horizon + 1 day) guarantees no training/validation target overlaps a later split.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from marketformer.training.data import Panel
from marketformer.training.trainer import build_model, fit, predict, pretrain
from marketformer.utils import ensure_dir, get_logger, save_json, seed_everything

log = get_logger(__name__)


@dataclass
class Fold:
    name: str
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def make_folds(dates: np.ndarray, wf, seq_len: int, max_horizon: int) -> list[Fold]:
    d = pd.DatetimeIndex(dates)
    embargo = max(int(wf.get("embargo_days") or 0), max_horizon + 1)
    val_days = int(wf.val_days)
    freq = wf.get("test_freq", "year")
    first = pd.Timestamp(str(wf.first_test))
    last = pd.Timestamp(str(wf.last_test)) if wf.get("last_test") else d[-1]
    if freq == "year":
        starts = pd.date_range(first, last, freq="YS")
        if len(starts) == 0 or starts[0] != first:
            starts = starts.insert(0, first)
        bounds = list(starts) + [last + pd.Timedelta(days=1)]
    else:
        starts = pd.date_range(first, last, freq=freq)
        bounds = list(starts) + [last + pd.Timedelta(days=1)]
    train_years = wf.get("train_years")
    folds = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        ts = int(d.searchsorted(a))
        te = int(d.searchsorted(b))
        if te <= ts:
            continue
        ve = ts - embargo
        vs = ve - val_days
        tr_end = vs - embargo
        tr_start = seq_len
        if train_years:
            tr_start = max(tr_start, int(d.searchsorted(d[tr_end] - pd.DateOffset(years=int(train_years)))))
        if tr_end - tr_start < val_days:
            continue
        folds.append(Fold(a.strftime("%Y-%m-%d"), np.arange(tr_start, tr_end), np.arange(vs, ve), np.arange(ts, te)))
    return folds


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def run_walkforward(cfg, panel: Panel, run_dir: str | Path) -> pd.DataFrame:
    run_dir = ensure_dir(run_dir)
    torch.set_num_threads(int(cfg.train.get("threads", 8)))
    dev = resolve_device(cfg.train.get("device", "auto"))
    log.info("device: %s", dev)
    folds = make_folds(panel.dates, cfg.walkforward, int(cfg.model.seq_len), max(panel.horizons))
    log.info("%d folds: %s", len(folds), [f.name for f in folds])
    save_json({f.name: {"train": [str(panel.dates[f.train[0]]), str(panel.dates[f.train[-1]])],
                        "val": [str(panel.dates[f.val[0]]), str(panel.dates[f.val[-1]])],
                        "test": [str(panel.dates[f.test[0]]), str(panel.dates[f.test[-1]])]} for f in folds},
              run_dir / "folds.json")
    seeds = list(cfg.train.get("seeds", [0]))
    all_preds = []
    for seed in seeds:
        seed_everything(int(seed))
        model = build_model(panel, cfg).to(dev)
        log.info("model params: %.2fM", sum(p.numel() for p in model.parameters()) / 1e6)
        pre_ck = run_dir / f"pretrain_s{seed}.pt"
        if cfg.pretrain.get("enabled", False) and folds:
            if pre_ck.exists():
                model.load_state_dict(torch.load(pre_ck, map_location=dev), strict=False)
            else:
                hist = pretrain(model, panel, cfg, folds[0].train, dev)
                torch.save(model.state_dict(), pre_ck)
                save_json(hist, run_dir / f"pretrain_s{seed}.json")
        for k, f in enumerate(folds):
            pred_path = run_dir / f"preds_s{seed}_{f.name}.parquet"
            ck = run_dir / f"model_s{seed}_{f.name}.pt"
            if pred_path.exists() and ck.exists():
                model.load_state_dict(torch.load(ck, map_location=dev))
                all_preds.append(pd.read_parquet(pred_path))
                continue
            warm = k > 0 and cfg.walkforward.get("warm_start", True)
            epochs = int(cfg.train.get("finetune_epochs", cfg.train.epochs)) if warm else int(cfg.train.epochs)
            if k > 0 and not warm:
                seed_everything(int(seed) + k)
                model = build_model(panel, cfg).to(dev)
                if pre_ck.exists():
                    model.load_state_dict(torch.load(pre_ck, map_location=dev), strict=False)
            log.info("fold %s seed %s: train %d val %d test %d dates, %d epochs", f.name, seed, len(f.train),
                     len(f.val), len(f.test), epochs)
            res = fit(model, panel, cfg, f.train, f.val, dev=dev, ckpt=ck, epochs=epochs)
            save_json(res, run_dir / f"history_s{seed}_{f.name}.json")
            p = predict(model, panel, cfg, f.test, dev)
            p["fold"], p["seed"] = f.name, seed
            p.to_parquet(pred_path)
            all_preds.append(p)
    preds = pd.concat(all_preds, ignore_index=True)
    preds = ensemble_seeds(preds)
    preds.to_parquet(run_dir / "predictions.parquet")
    return preds


def ensemble_seeds(preds: pd.DataFrame) -> pd.DataFrame:
    if preds["seed"].nunique() <= 1:
        return preds
    score_cols = [c for c in preds.columns if re.match(r"(score|median|iqr)_\d+$|q\d+_\d+$", c)]
    z = preds.copy()
    for c in score_cols:
        if c.startswith("score_"):
            z[c] = z.groupby(["seed", "t"])[c].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
    keys = ["t", "asset", "date", "ticker", "fold"]
    return z.groupby(keys, as_index=False)[score_cols].mean().assign(seed=-1)
