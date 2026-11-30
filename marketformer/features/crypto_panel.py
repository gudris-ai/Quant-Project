"""Crypto intraday panel (Binance USD-M perpetuals) with an order-book modality.

Bars of ``bar`` minutes. Per bar and symbol:
  seq       : price/volume/flow features (returns, range, volume, taker-buy imbalance, OI change, L/S ratios)
  lob       : [n_levels=10, channels=2] -> (log depth within the band relative to its rolling mean, bid/ask
              imbalance of the matching +/- band, broadcast to both sides)
  lob_extra : order-flow features aligned to the bar
Targets are forward log returns from the close of bar t+1 (one-bar execution delay) over ``horizons`` bars.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from marketformer.data.crypto import DEPTH_LEVELS, depth_columns, load_symbol
from marketformer.features.equity_panel import robust_scale
from marketformer.utils import ensure_dir, get_logger, save_json

log = get_logger(__name__)


def build_crypto_panel(cfg) -> Path:
    c = cfg.data
    out = ensure_dir(Path(cfg.paths.processed) / c.get("panel", "crypto"))
    syms = list(c.symbols)
    frames = {}
    for s in syms:
        df = load_symbol(s, cfg.paths.raw, c.bar)
        if df.empty:
            log.warning("no data for %s", s)
            continue
        frames[s] = df
        log.info("%s: %d bars %s..%s", s, len(df), df.index[0], df.index[-1])
    syms = list(frames)
    idx = pd.date_range(max(min(f.index[0] for f in frames.values()), pd.Timestamp(c.start)),
                        min(max(f.index[-1] for f in frames.values()), pd.Timestamp(c.end)), freq=c.bar)
    F = {s: f.reindex(idx) for s, f in frames.items()}

    def wide(col):
        return pd.DataFrame({s: F[s][col] if col in F[s] else np.nan for s in syms}, index=idx)

    close, high, low, vol = wide("close"), wide("high"), wide("low"), wide("quote_volume")
    taker = wide("taker_buy_volume") / wide("volume").replace(0, np.nan)
    oi = wide("sum_open_interest_value")
    r = np.log(close / close.shift(1))
    day = int(pd.Timedelta("1D") / pd.Timedelta(c.bar))
    seqf = {
        "r": r,
        "r_xs": r.sub(r.mean(1), axis=0),
        "range": np.log(high / low),
        "log_vol_rel": np.log(vol / vol.rolling(day, min_periods=day // 4).mean()),
        "taker_imb": taker - 0.5,
        "oi_chg": np.log(oi / oi.shift(1)),
        "oi_chg_1h": np.log(oi / oi.shift(max(1, day // 24))),
        "top_ls": np.log(wide("sum_toptrader_long_short_ratio")),
        "acct_ls": np.log(wide("count_long_short_ratio")),
        "taker_ls": np.log(wide("sum_taker_long_short_vol_ratio")),
        "vol_1d": np.log(r.rolling(day, min_periods=day // 4).std()),
        "r_1h": np.log(close / close.shift(max(1, day // 24))),
    }
    seq_names = list(seqf)
    seq = np.stack([seqf[k].replace([np.inf, -np.inf], np.nan).values for k in seq_names], -1)
    fit_end = int(idx.searchsorted(pd.Timestamp(c.norm_fit_end)))
    seq, seq_stats = robust_scale(seq, slice(0, fit_end))
    seq = np.nan_to_num(seq, nan=0.0)

    dcols = depth_columns()
    depth = np.stack([wide(k).values for k in dcols], -1)  # [T, N, 10] cumulative depth (base units)
    notional_scale = close.values[..., None]
    depth = depth * notional_scale  # quote currency
    ldepth = np.log(np.clip(depth, 1.0, None))
    flat = pd.DataFrame(ldepth.reshape(len(idx), -1))
    ref = flat.rolling(day, min_periods=day // 4).mean().values.reshape(ldepth.shape)
    rel = ldepth - ref
    half = len(DEPTH_LEVELS) // 2
    bid, ask = depth[..., :half][..., ::-1], depth[..., half:]  # both ordered 1%..5%
    imb = (bid - ask) / (bid + ask + 1e-9)
    imb_full = np.concatenate([imb[..., ::-1], imb], -1)
    lob = np.stack([rel, imb_full], -1)
    lob_ok = np.isfinite(lob).all(axis=(2, 3))
    lob = np.nan_to_num(np.clip(lob, -5, 5), nan=0.0).astype(np.float16)
    extra = np.stack([np.nan_to_num(np.clip(seqf[k].values * s, -5, 5)) for k, s in
                      [("taker_imb", 4.0), ("oi_chg", 100.0), ("r", 100.0)]], -1).astype(np.float16)

    horizons = list(c.horizons)
    fwd = np.stack([np.log(close.shift(-1 - h) / close.shift(-1)).values for h in horizons], -1).astype(np.float32)
    tradable = (close.notna() & close.shift(-1).notna()).values & lob_ok
    member = np.ones_like(tradable, dtype=bool)

    mkt = {
        "xs_mean_r": r.mean(1), "xs_disp": np.log(r.std(1)), "btc_vol": seqf["vol_1d"].get("BTCUSDT", r.std(1)),
        "xs_taker": taker.mean(1) - 0.5, "xs_oi": seqf["oi_chg"].mean(1),
        "hour_sin": pd.Series(np.sin(2 * np.pi * idx.hour / 24), index=idx),
        "hour_cos": pd.Series(np.cos(2 * np.pi * idx.hour / 24), index=idx),
    }
    mkt_names = list(mkt)
    market = np.stack([pd.Series(mkt[k]).replace([np.inf, -np.inf], np.nan).values for k in mkt_names], -1)
    market, mkt_stats = robust_scale(market[:, None, :], slice(0, fit_end))
    market = np.nan_to_num(market[:, 0, :])

    np.save(out / "dates.npy", idx.values.astype("datetime64[m]"))
    (out / "tickers.json").write_text(json.dumps(syms))
    np.save(out / "seq.npy", seq.astype(np.float16))
    np.save(out / "lob.npy", lob)
    np.save(out / "lob_extra.npy", extra)
    np.save(out / "market.npy", market.astype(np.float32))
    np.save(out / "sector.npy", np.arange(1, len(syms) + 1, dtype=np.int64))
    np.save(out / "member.npy", member)
    np.save(out / "tradable.npy", tradable)
    np.save(out / "fwd.npy", fwd)
    save_json({"seq": seq_names, "chars": [], "market": mkt_names, "news": [], "horizons": horizons,
               "lob_channels": ["rel_log_depth", "band_imbalance"], "lob_levels": DEPTH_LEVELS,
               "seq_stats": seq_stats, "market_stats": mkt_stats, "n_sectors": len(syms) + 1, "bar": c.bar},
              out / "meta.json")
    log.info("crypto panel: %d bars x %d symbols -> %s", len(idx), len(syms), out)
    return out
