from __future__ import annotations

import numpy as np
import pandas as pd


def _rank(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank().values


def daily_ic(t: np.ndarray, score: np.ndarray, y: np.ndarray, method: str = "spearman", min_n: int = 10) -> np.ndarray:
    """Per-date cross-sectional correlation between score and realized target."""
    return daily_ic_series(t, score, y, method, min_n).values


def daily_ic_series(t: np.ndarray, score: np.ndarray, y: np.ndarray, method: str = "spearman",
                    min_n: int = 10) -> pd.Series:
    """Like ``daily_ic`` but indexed by date; dates with fewer than ``min_n`` assets are dropped."""
    df = pd.DataFrame({"t": t, "s": score, "y": y}).dropna()
    df = df[df.groupby("t")["t"].transform("size") >= min_n]
    if df.empty:
        return pd.Series([], dtype=float)
    g = df.groupby("t", sort=True)
    if method == "spearman":
        df[["s", "y"]] = g[["s", "y"]].rank()
    x = df[["s", "y"]] - g[["s", "y"]].transform("mean")
    prods = x.assign(ss=x["s"] ** 2, yy=x["y"] ** 2, sy=x["s"] * x["y"])
    sums = prods.groupby(df["t"], sort=True)[["ss", "yy", "sy"]].sum()
    den = np.sqrt(sums["ss"] * sums["yy"]).values
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.Series(np.where(den > 0, sums["sy"].values / den, np.nan), index=sums.index)


def ic_summary(ic: pd.Series, periods_per_year: float = 252, overlap: int = 1) -> dict:
    ic = ic.dropna()
    if len(ic) == 0:
        return {"ic_mean": np.nan, "ic_std": np.nan, "icir": np.nan, "t_stat": np.nan, "hit": np.nan, "n": 0}
    mu, sd = ic.mean(), ic.std()
    n_eff = len(ic) / max(overlap, 1)
    return {
        "ic_mean": float(mu), "ic_std": float(sd),
        "icir": float(mu / sd * np.sqrt(periods_per_year / max(overlap, 1))) if sd > 0 else np.nan,
        "t_stat": float(mu / sd * np.sqrt(n_eff)) if sd > 0 else np.nan,
        "hit": float((ic > 0).mean()), "n": int(len(ic)),
    }


def perf_stats(r: pd.Series, periods_per_year: float = 252) -> dict:
    r = r.dropna()
    if len(r) == 0:
        return {}
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    ann = (1 + r).prod() ** (periods_per_year / len(r)) - 1
    vol = r.std() * np.sqrt(periods_per_year)
    down = r[r < 0].std() * np.sqrt(periods_per_year)
    return {
        "ann_return": float(ann), "ann_vol": float(vol),
        "sharpe": float(r.mean() / r.std() * np.sqrt(periods_per_year)) if r.std() > 0 else np.nan,
        "sortino": float(r.mean() * periods_per_year / down) if down > 0 else np.nan,
        "max_drawdown": float(dd.min()), "calmar": float(ann / -dd.min()) if dd.min() < 0 else np.nan,
        "hit_rate": float((r > 0).mean()), "n_periods": int(len(r)),
    }


def probabilistic_sharpe(r: np.ndarray, sr_benchmark: float = 0.0) -> float:
    """PSR (Bailey & Lopez de Prado 2012): P(true per-period Sharpe > benchmark) given skew/kurtosis of returns."""
    from scipy.stats import kurtosis, norm, skew

    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 10 or r.std() == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    den = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12))
    return float(norm.cdf((sr - sr_benchmark) * np.sqrt(len(r) - 1) / den))


def deflated_sharpe(r: np.ndarray, trial_sharpes: np.ndarray) -> float:
    """DSR (Bailey & Lopez de Prado 2014): PSR against the expected max Sharpe of ``len(trial_sharpes)`` null trials.

    ``trial_sharpes`` are per-period (non-annualized) Sharpe ratios of every configuration that was tried.
    """
    from scipy.stats import norm

    t = np.asarray(trial_sharpes, dtype=float)
    t = t[np.isfinite(t)]
    n = len(t)
    if n < 2:
        return probabilistic_sharpe(r)
    gamma = 0.5772156649
    sr0 = t.std(ddof=1) * ((1 - gamma) * norm.ppf(1 - 1 / n) + gamma * norm.ppf(1 - 1 / (n * np.e)))
    return probabilistic_sharpe(r, sr0)
