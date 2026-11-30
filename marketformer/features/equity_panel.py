"""Build the aligned equity panel used for training and evaluation.

Output (``data/processed/equity``):
  dates.npy [T], tickers.json [N]
  seq.npy      [T, N, Fp]  daily sequence features (robust-scaled, clipped)
  chars.npy    [T, N, Fc]  cross-sectionally ranked characteristics + fundamentals (NaN = missing)
  market.npy   [T, Fm]     market-wide context features
  sector.npy   [N]         sector id (SIC 2-digit bucket, 0 = unknown)
  member.npy   [T, N]      point-in-time index membership
  tradable.npy [T, N]      price present at t and next open
  fwd.npy      [T, N, H]   forward open-to-open log returns (entry at open t+1), raw
  news_idx.npy [T, N]      row into news_feat.npy or -1
  news_feat.npy [R, Fn]    per (day, ticker) news embedding + log count
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from marketformer.data.fundamentals import build_fundamentals, fundamental_features
from marketformer.data.universe import load_membership_snapshots, membership_matrix
from marketformer.features.technical import characteristic_features, cs_rank, daily_sequence_features, log_ret
from marketformer.utils import ensure_dir, get_logger, load_json, save_json

log = get_logger(__name__)

MARKET_SYMBOLS = ["SPY", "^VIX", "^TNX", "^IRX", "QQQ", "IWM", "TLT", "GLD", "USO", "HYG"]


def robust_scale(x: np.ndarray, fit_rows: slice, clip: float = 5.0) -> tuple[np.ndarray, dict]:
    """Per-feature median/IQR scaling with stats from ``fit_rows`` (time axis 0) only."""
    sample = x[fit_rows].reshape(-1, x.shape[-1])
    med = np.nanmedian(sample, axis=0)
    q75, q25 = np.nanpercentile(sample, [75, 25], axis=0)
    scale = (q75 - q25) / 1.349
    scale = np.where(scale > 1e-12, scale, 1.0)
    out = np.clip((x - med) / scale, -clip, clip)
    return out.astype(np.float32), {"median": med.tolist(), "scale": scale.tolist()}


def _wide(df: pd.DataFrame, col: str, dates, tickers) -> pd.DataFrame:
    return df.pivot(index="date", columns="ticker", values=col).reindex(index=dates, columns=tickers)


def sector_ids(t2sic: dict[str, str], tickers: list[str]) -> tuple[np.ndarray, dict]:
    sic2 = {t: (s[:2] if s and s.isdigit() else "") for t, s in t2sic.items()}
    vocab = sorted({v for v in sic2.values() if v})
    idx = {v: i + 1 for i, v in enumerate(vocab)}
    return np.array([idx.get(sic2.get(t, ""), 0) for t in tickers], dtype=np.int64), idx


def build_equity_panel(cfg) -> Path:
    raw = Path(cfg.paths.raw)
    out = ensure_dir(Path(cfg.paths.processed) / "equity")
    dcfg = cfg.data
    horizons = list(dcfg.horizons)

    prices = pd.read_parquet(raw / "prices" / "prices_clean.parquet")
    prices["date"] = pd.to_datetime(prices["date"])
    spy = prices[prices["ticker"] == "SPY"].set_index("date").sort_index()
    dates = spy.index[(spy.index >= pd.Timestamp(dcfg.start)) & (spy.index <= pd.Timestamp(dcfg.end))]
    snaps = load_membership_snapshots(raw / "universe" / "sp500_components.csv")
    eq = prices[~prices["ticker"].isin(MARKET_SYMBOLS)]
    member_all = membership_matrix(snaps, dates, sorted(eq["ticker"].unique()))
    tickers = [t for t in member_all.columns if member_all[t].any()]
    log.info("panel: %d dates %s..%s, %d tickers", len(dates), dates[0].date(), dates[-1].date(), len(tickers))
    member = member_all[tickers]

    o, h, l, c, v, rc = (_wide(eq, k, dates, tickers) for k in ("open", "high", "low", "close", "volume", "raw_close"))
    mkt = {s: prices[prices["ticker"] == s].set_index("date")["close"].reindex(dates).ffill() for s in MARKET_SYMBOLS}
    rm = log_ret(mkt["SPY"].to_frame()).iloc[:, 0]

    # ---- forward returns: enter at open t+1, exit at open t+1+h
    fwd = np.stack([np.log(o.shift(-1 - hz) / o.shift(-1)).values for hz in horizons], axis=-1).astype(np.float32)
    tradable = (c.notna() & (c > float(dcfg.min_price))).values  # known at t; missing labels are masked separately

    # ---- sequence features
    sf = daily_sequence_features(o, h, l, c, v, rm)
    seq_names = list(sf)
    seq = np.stack([sf[k].replace([np.inf, -np.inf], np.nan).values for k in seq_names], axis=-1)
    fit_end = int(dates.searchsorted(pd.Timestamp(dcfg.norm_fit_end)))
    seq, seq_stats = robust_scale(seq, slice(0, fit_end))
    seq = np.nan_to_num(seq, nan=0.0)

    # ---- characteristics: technical + fundamentals, ranked cross-sectionally among members
    chars = characteristic_features(c, v, rm)
    if dcfg.use_fundamentals:
        cache = Path(cfg.paths.interim) / "fundamentals.parquet"
        key = {"tickers": tickers, "start": str(dates[0].date()), "end": str(dates[-1].date())}
        if cache.exists() and load_json(cache.with_suffix(".json")).get("key") == key:
            fund = pd.read_parquet(cache)
            t2sic = load_json(cache.with_suffix(".json"))["t2sic"]
        else:
            fund, t2sic = build_fundamentals(raw / "sec", tickers, dates)
            ensure_dir(cache.parent)
            fund.to_parquet(cache)
            save_json({"key": key, "t2sic": t2sic}, cache.with_suffix(".json"))
        fund = fund.set_index(["date", "ticker"])
        rc_long = rc.stack(future_stack=True).rename("raw_close")
        fund = fund.join(rc_long, how="left")
        ff = fundamental_features(fund, fund["raw_close"])
        for k in ff.columns:
            chars[k] = ff[k].unstack("ticker").reindex(index=dates, columns=tickers)
    else:
        t2sic = {}
    char_names = list(chars)
    rank_mask = member & pd.DataFrame(tradable, index=dates, columns=tickers)
    char_arr = np.stack([cs_rank(chars[k].replace([np.inf, -np.inf], np.nan), rank_mask).values
                         for k in char_names], axis=-1).astype(np.float32)

    # ---- market context
    mf = {}
    for s in ["SPY", "QQQ", "IWM", "TLT", "GLD", "USO", "HYG"]:
        r = log_ret(mkt[s].to_frame()).iloc[:, 0]
        mf[f"{s}_r1"] = r
        mf[f"{s}_r20"] = log_ret(mkt[s].to_frame(), 20).iloc[:, 0]
    mf["SPY_vol20"] = np.log(rm.rolling(20).std())
    mf["VIX"] = np.log(mkt["^VIX"])
    mf["VIX_chg"] = np.log(mkt["^VIX"]).diff()
    mf["TNX"] = mkt["^TNX"] / 10
    mf["TNX_chg20"] = mkt["^TNX"].diff(20)
    mf["term"] = (mkt["^TNX"] - mkt["^IRX"]) / 10
    r1w = log_ret(c).where(member)
    mf["xs_disp"] = np.log(r1w.std(axis=1))
    mf["breadth"] = (c > c.rolling(50, min_periods=25).mean()).where(member).mean(axis=1) - 0.5
    mf["xs_mean_r1"] = r1w.mean(axis=1)
    mkt_names = list(mf)
    market = np.stack([pd.Series(mf[k]).replace([np.inf, -np.inf], np.nan).values for k in mkt_names], -1)
    market, mkt_stats = robust_scale(market[:, None, :], slice(0, fit_end))
    market = np.nan_to_num(market[:, 0, :], nan=0.0)

    sector, sector_vocab = sector_ids(t2sic, tickers)

    # ---- news
    news_names: list[str] = []
    news_idx = np.full((len(dates), len(tickers)), -1, dtype=np.int32)
    news_feat = np.zeros((1, 1), dtype=np.float16)
    if dcfg.use_news:
        from marketformer.data.news import build_news

        p = build_news(raw, Path(cfg.paths.interim), tickers, dates, dcfg.start, dcfg.news_model,
                       int(dcfg.news_pca_dim), dcfg.norm_fit_end)
        nd = pd.read_parquet(p)
        nd = nd[nd["day"].isin(dates) & nd["ticker"].isin(tickers)].reset_index(drop=True)
        di = dates.get_indexer(nd["day"])
        ti = pd.Index(tickers).get_indexer(nd["ticker"])
        news_idx[di, ti] = np.arange(len(nd), dtype=np.int32)
        emb_cols = [k for k in nd.columns if k.startswith("n") and k[1:].isdigit()]
        nf = nd[emb_cols].values.astype(np.float32)
        nf = np.clip(nf, -5, 5)
        news_feat = np.concatenate([nf, np.log1p(nd[["count"]].values.astype(np.float32))], axis=1)
        news_feat = news_feat.astype(np.float16)
        news_names = emb_cols + ["log_count"]
        log.info("news rows %d covering %.1f%% of member-days", len(nd),
                 100 * (news_idx[member.values] >= 0).mean())

    np.save(out / "dates.npy", dates.values.astype("datetime64[D]"))
    (out / "tickers.json").write_text(json.dumps(tickers))
    np.save(out / "seq.npy", seq.astype(np.float16))
    np.save(out / "chars.npy", char_arr.astype(np.float16))
    np.save(out / "market.npy", market.astype(np.float32))
    np.save(out / "sector.npy", sector)
    np.save(out / "member.npy", member.values)
    np.save(out / "tradable.npy", tradable)
    np.save(out / "fwd.npy", fwd)
    np.save(out / "news_idx.npy", news_idx)
    np.save(out / "news_feat.npy", news_feat)
    save_json({"seq": seq_names, "chars": char_names, "market": mkt_names, "news": news_names,
               "horizons": horizons, "seq_stats": seq_stats, "market_stats": mkt_stats,
               "sector_vocab": sector_vocab, "n_sectors": len(sector_vocab) + 1}, out / "meta.json")
    log.info("saved equity panel to %s", out)
    return out
