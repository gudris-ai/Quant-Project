"""Baselines evaluated on the same walk-forward folds: classic factors, ridge regression and LightGBM."""
from __future__ import annotations

import numpy as np
import pandas as pd

from marketformer.training.data import Panel
from marketformer.utils import get_logger

log = get_logger(__name__)

FACTOR_SIGNALS = {
    "momentum_12_1": [("mom_12_1", 1.0)],
    "reversal_1m": [("rev_1m", -1.0)],
    "low_vol": [("ivol_3m", -1.0)],
    "value": [("book_to_market", 1.0), ("earnings_yield", 1.0), ("sales_to_price", 1.0)],
    "quality": [("roa", 1.0), ("gross_margin", 1.0), ("accruals", -1.0)],
    "composite": [("mom_12_1", 1.0), ("rev_1m", -1.0), ("ivol_3m", -1.0), ("book_to_market", 1.0),
                  ("earnings_yield", 1.0), ("roa", 1.0)],
}


def factor_predictions(panel: Panel, test_idx: np.ndarray) -> pd.DataFrame:
    names = panel.meta["chars"]
    rows = []
    for t in test_idx:
        a = np.flatnonzero(panel.universe[t])
        if len(a) < 10:
            continue
        x = np.asarray(panel.chars[t, a], dtype=np.float32)
        d = {"t": np.full(len(a), t), "asset": a}
        for sig, comps in FACTOR_SIGNALS.items():
            vals = [w * x[:, names.index(c)] for c, w in comps if c in names]
            if vals:
                d[sig] = np.nanmean(np.stack(vals), axis=0) if len(vals) > 1 else vals[0]
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def tabular_features(
    panel: Panel, t_idx: np.ndarray, news_window: int = 5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Flattened per-(date, asset) features summarizing every modality (for ridge/GBM baselines)."""
    feats, ts, assets = [], [], []
    for t in t_idx:
        a = np.flatnonzero(panel.universe[t])
        if len(a) < 10 or t < 20:
            continue
        seq = np.asarray(panel.seq[t - 19 : t + 1][:, a], dtype=np.float32)  # [20, N, F]
        parts = [seq[-1], seq[-5:].mean(0), seq.mean(0)]
        if panel.chars is not None:
            c = np.asarray(panel.chars[t, a], dtype=np.float32)
            parts += [np.nan_to_num(c), np.isnan(c).astype(np.float32)]
        if panel.news_idx is not None:
            ni = panel.news_idx[t - news_window + 1 : t + 1][:, a]
            present = ni >= 0
            nf = panel.news_feat[np.where(present, ni, 0)].astype(np.float32)
            nf[~present] = 0
            cnt = present.sum(0, keepdims=True).T.astype(np.float32)
            parts += [nf.sum(0) / np.maximum(cnt, 1), cnt, nf[-1]]
        if panel.market is not None:
            parts.append(np.repeat(panel.market[t][None], len(a), 0))
        feats.append(np.concatenate(parts, 1))
        ts.append(np.full(len(a), t))
        assets.append(a)
    names = [f"f{i}" for i in range(feats[0].shape[1])]
    return np.concatenate(feats), np.concatenate(ts), np.concatenate(assets), names


def _xy(panel: Panel, idx, h, stride=1):
    X, t, a, _ = tabular_features(panel, idx[::stride])
    y = panel.target[t, a, h]
    m = panel.target_mask[t, a, h]
    return X[m], y[m]


def ml_predictions(panel: Panel, train_idx, val_idx, test_idx, kinds=("ridge", "lgbm"), stride: int = 2,
                   lgbm_params: dict | None = None) -> pd.DataFrame:
    from sklearn.linear_model import Ridge

    Xte, tte, ate, _ = tabular_features(panel, test_idx)
    out = pd.DataFrame({"t": tte, "asset": ate})
    for h in range(len(panel.horizons)):
        Xtr, ytr = _xy(panel, train_idx, h, stride)
        if "ridge" in kinds:
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            best, best_ic = None, -np.inf
            Xva, yva = _xy(panel, val_idx, h, stride)
            for alpha in (1.0, 100.0, 10000.0):
                m = Ridge(alpha=alpha).fit((Xtr - mu) / sd, ytr)
                ic = np.corrcoef(m.predict((Xva - mu) / sd), yva)[0, 1]
                if ic > best_ic:
                    best, best_ic = m, ic
            out[f"ridge_{h}"] = best.predict((Xte - mu) / sd)
        if "lgbm" in kinds:
            import lightgbm as lgb

            Xva, yva = _xy(panel, val_idx, h, stride)
            params = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=500,
                          feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0,
                          verbose=-1, num_threads=8)
            params.update(lgbm_params or {})
            dtr = lgb.Dataset(Xtr, ytr)
            dva = lgb.Dataset(Xva, yva, reference=dtr)
            m = lgb.train(params, dtr, num_boost_round=1000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
            out[f"lgbm_{h}"] = m.predict(Xte, num_iteration=m.best_iteration)
        log.info("baselines h=%d trained on %d rows", panel.horizons[h], len(ytr))
    return out
