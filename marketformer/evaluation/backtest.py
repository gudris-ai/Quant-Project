"""Daily cross-sectional backtests of model/baseline scores.

Signal formed at the close of day t; positions are traded at the open of t+1 and held to the open of t+2, so
the realized return for a position decided on day t is the 1-day open-to-open forward return ``fwd[t, :, 0]``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from marketformer.evaluation.metrics import daily_ic, ic_summary, perf_stats


@dataclass
class BacktestConfig:
    quantile: float = 0.1
    cost_bps: float = 5.0
    smooth_halflife: float = 0.0
    weighting: str = "equal"  # equal | rank
    periods_per_year: float = 252.0


def _wide(preds: pd.DataFrame, col: str) -> pd.DataFrame:
    return preds.pivot_table(index="t", columns="asset", values=col, aggfunc="mean").sort_index()


def target_weights(score: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    if cfg.smooth_halflife and cfg.smooth_halflife > 0:
        z = score.sub(score.mean(1), axis=0).div(score.std(1) + 1e-12, axis=0)
        score = z.ewm(halflife=cfg.smooth_halflife, ignore_na=True).mean().where(score.notna())
    r = score.rank(axis=1, pct=True)
    n = score.notna().sum(axis=1)
    if cfg.weighting == "rank":
        w = r.sub(r.mean(1), axis=0)
        w = w.div(w.abs().sum(1) / 2, axis=0)
    else:
        long = (r > 1 - cfg.quantile).astype(float)
        short = (r <= cfg.quantile).astype(float)
        w = long.div(long.sum(1).replace(0, np.nan), axis=0) - short.div(short.sum(1).replace(0, np.nan), axis=0)
    return w.where(n >= 10, 0.0).fillna(0.0)


def run_backtest(preds: pd.DataFrame, fwd1: np.ndarray, col: str, cfg: BacktestConfig) -> tuple[pd.DataFrame, dict]:
    score = _wide(preds, col)
    w = target_weights(score, cfg)
    t = w.index.values
    ret = np.expm1(fwd1[np.ix_(t, w.columns.values)])
    ret = pd.DataFrame(np.nan_to_num(ret, nan=0.0), index=w.index, columns=w.columns)
    gross = (w * ret).sum(1)
    # drift weights by realized returns, then trade to the new target
    drifted = (w * (1 + ret)).shift(1)
    drifted = drifted.div(drifted.abs().sum(1).replace(0, np.nan) / w.abs().sum(1).shift(1).replace(0, np.nan), axis=0)
    turnover = (w - drifted.fillna(0.0)).abs().sum(1)
    turnover.iloc[0] = w.iloc[0].abs().sum()
    net = gross - turnover * cfg.cost_bps / 1e4
    daily = pd.DataFrame({"gross": gross, "net": net, "turnover": turnover})
    stats = {"gross": perf_stats(daily["gross"], cfg.periods_per_year),
             "net": perf_stats(daily["net"], cfg.periods_per_year),
             "avg_turnover": float(turnover.mean())}
    return daily, stats


def decile_returns(preds: pd.DataFrame, fwd1: np.ndarray, col: str, n_bins: int = 10) -> pd.Series:
    df = preds[["t", "asset", col]].dropna().copy()
    df["r"] = fwd1[df["t"].values, df["asset"].values]
    df = df.dropna()
    df["bin"] = df.groupby("t")[col].transform(lambda s: pd.qcut(s.rank(method="first"), n_bins, labels=False))
    df["r_x"] = df["r"] - df.groupby("t")["r"].transform("mean")
    return df.groupby("bin")["r_x"].mean() * 252


def ic_report(preds: pd.DataFrame, fwd: np.ndarray, universe: np.ndarray, horizons: list[int], col_fmt: str,
              periods_per_year: float = 252) -> dict:
    out = {}
    for h, hz in enumerate(horizons):
        col = col_fmt.format(h=h)
        if col not in preds:
            continue
        t, a = preds["t"].values, preds["asset"].values
        y = fwd[t, a, h]
        m = np.isfinite(y) & np.isfinite(preds[col].values)
        ic = daily_ic(t[m], preds[col].values[m], y[m])
        dates = np.unique(t[m])
        s = pd.Series(ic, index=dates[: len(ic)])
        out[f"h{hz}"] = ic_summary(s, periods_per_year, overlap=hz)
    return out


def ic_by_year(preds: pd.DataFrame, fwd: np.ndarray, col: str, h: int, dates: np.ndarray) -> pd.Series:
    t, a = preds["t"].values, preds["asset"].values
    y = fwd[t, a, h]
    m = np.isfinite(y) & np.isfinite(preds[col].values)
    df = pd.DataFrame({"t": t[m], "s": preds[col].values[m], "y": y[m]})
    ics = df.groupby("t").apply(lambda g: g["s"].rank().corr(g["y"].rank()) if len(g) >= 10 else np.nan)
    years = pd.DatetimeIndex(dates[ics.index.values]).year
    return ics.groupby(years).mean()
