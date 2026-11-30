"""Vectorised technical features on wide [dates x tickers] frames."""
from __future__ import annotations

import numpy as np
import pandas as pd


def log_ret(px: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    return np.log(px / px.shift(n))


def ema(x: pd.DataFrame, span: int) -> pd.DataFrame:
    return x.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def rolling_beta(r: pd.DataFrame, rm: pd.Series, n: int = 252, min_periods: int = 120) -> pd.DataFrame:
    rm_ = rm.reindex(r.index)
    cov = r.mul(rm_, axis=0).rolling(n, min_periods=min_periods).mean() - r.rolling(
        n, min_periods=min_periods).mean().mul(rm_.rolling(n, min_periods=min_periods).mean(), axis=0)
    var = rm_.rolling(n, min_periods=min_periods).var(ddof=0)
    return cov.div(var, axis=0)


def daily_sequence_features(o, h, l, c, v, rm: pd.Series) -> dict[str, pd.DataFrame]:
    """Per-day features consumed as sequences by the price encoder (all scale-free)."""
    r1 = log_ret(c)
    vol20 = r1.rolling(20, min_periods=10).std()
    vol60 = r1.rolling(60, min_periods=20).std()
    dv = (c * v).replace(0, np.nan)
    rng = (h - l).replace(0, np.nan)
    ma50 = c.rolling(50, min_periods=25).mean()
    feats = {
        "r1": r1,
        "r1_volnorm": r1 / vol60,
        "r1_excess": r1.sub(rm.reindex(r1.index), axis=0),
        "intraday": np.log(c / o),
        "gap": np.log(o / c.shift(1)),
        "hl_range": np.log(h / l),
        "close_loc": (c - l) / rng - 0.5,
        "dvol_rel": np.log(dv / dv.rolling(20, min_periods=5).mean()),
        "log_vol20": np.log(vol20),
        "r5": log_ret(c, 5),
        "r20": log_ret(c, 20),
        "ma50_dist": np.log(c / ma50),
        "rsi14": (rsi(c, 14) - 50) / 50,
        "macd": (ema(c, 12) - ema(c, 26)) / c,
    }
    return feats


def characteristic_features(c, v, rm: pd.Series) -> dict[str, pd.DataFrame]:
    """Slow-moving, factor-style characteristics (consumed by the static encoder)."""
    r1 = log_ret(c)
    dv = c * v
    beta = rolling_beta(r1, rm, 252)
    resid = r1 - beta.mul(rm.reindex(r1.index), axis=0)
    return {
        "mom_12_1": log_ret(c, 231).shift(21),
        "mom_6_1": log_ret(c, 105).shift(21),
        "rev_1m": log_ret(c, 21),
        "high52_prox": np.log(c / c.rolling(252, min_periods=120).max()),
        "beta_1y": beta,
        "ivol_3m": resid.rolling(63, min_periods=30).std(),
        "vol_1y": r1.rolling(252, min_periods=120).std(),
        "log_dvol_3m": np.log(dv.rolling(63, min_periods=20).mean().replace(0, np.nan)),
        "amihud": np.log((r1.abs() / dv.replace(0, np.nan)).rolling(63, min_periods=20).mean() + 1e-15),
        "max_ret_1m": r1.rolling(21, min_periods=10).max(),
        "skew_3m": r1.rolling(63, min_periods=30).skew(),
    }


def cs_rank(df: pd.DataFrame, mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """Cross-sectional rank scaled to [-1, 1]; NaN where missing or outside mask."""
    x = df.where(mask) if mask is not None else df
    r = x.rank(axis=1, pct=True)
    n = x.notna().sum(axis=1)
    return ((r - 0.5 / n.values[:, None]) * 2 - 1).clip(-1, 1)
