"""Evaluate a walk-forward run against baselines and write metrics + a self-contained HTML report."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from marketformer.evaluation.backtest import (  # noqa: E402
    BacktestConfig,
    decile_returns,
    ic_by_year,
    ic_report,
    run_backtest,
)
from marketformer.evaluation.metrics import deflated_sharpe, probabilistic_sharpe  # noqa: E402
from marketformer.training.data import Panel  # noqa: E402
from marketformer.utils import ensure_dir, get_logger, save_json  # noqa: E402

log = get_logger(__name__)


def _img(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def quantile_coverage(mp: pd.DataFrame, panel: Panel, levels: list[float]) -> pd.DataFrame:
    rows = {}
    t, a = mp["t"].values, mp["asset"].values
    for h, hz in enumerate(panel.horizons):
        if f"q{h}_0" not in mp:
            continue
        y = panel.target[t, a, h]
        m = panel.target_mask[t, a, h]
        rows[f"h{hz}"] = {f"{lv:.2f}": float((y[m] < mp[f"q{h}_{k}"].values[m]).mean()) for k, lv in enumerate(levels)}
    return pd.DataFrame(rows).T


def _signals(model_preds: pd.DataFrame, base_preds: pd.DataFrame | None, horizons: list[int]) -> dict:
    """name -> (DataFrame with t, asset, s) for every model horizon and baseline signal."""
    sig = {}
    for h, hz in enumerate(horizons):
        sig[f"MarketFormer h{hz}"] = model_preds[["t", "asset", f"score_{h}"]].rename(columns={f"score_{h}": "s"})
    if base_preds is not None:
        base_preds = base_preds[base_preds["t"].isin(model_preds["t"].unique())]
        for c in base_preds.columns:
            if c in ("t", "asset", "fold"):
                continue
            name = c
            if c.rsplit("_", 1)[-1].isdigit() and c.split("_")[0] in ("ridge", "lgbm"):
                name = f"{c.split('_')[0]} h{horizons[int(c.rsplit('_', 1)[-1])]}"
            sig[name] = base_preds[["t", "asset", c]].rename(columns={c: "s"})
    for hz in horizons:  # equal-weight blend of cross-sectional ranks: MarketFormer + LightGBM
        a, b = sig.get(f"MarketFormer h{hz}"), sig.get(f"lgbm h{hz}")
        if a is None or b is None:
            continue
        m = a.merge(b, on=["t", "asset"], suffixes=("_a", "_b")).dropna()
        r = m.groupby("t")[["s_a", "s_b"]].rank(pct=True)
        sig[f"blend h{hz}"] = m[["t", "asset"]].assign(s=r.mean(axis=1).values)
    return sig


def evaluate_run(cfg) -> dict:
    panel = Panel(Path(cfg.paths.processed) / cfg.data.get("panel", "equity"),
                  news_resid=bool(cfg.data.get("news_resid", False)))
    run_dir = Path(cfg.paths.runs) / cfg.name
    mp = pd.read_parquet(run_dir / "predictions.parquet")
    bp_path = Path(cfg.paths.runs) / f"{cfg.name}_baselines" / "predictions.parquet"
    bp = pd.read_parquet(bp_path) if bp_path.exists() else None
    ppy = float(cfg.get_path("backtest.periods_per_year", 252))
    hz = panel.horizons
    fwd = panel.fwd
    fwd1 = fwd[..., 0]
    step = int(hz[0])  # rebalance every hz[0] periods so booked returns never overlap
    signals = _signals(mp, bp, hz)
    bcfg = BacktestConfig(quantile=float(cfg.backtest.quantile), cost_bps=float(cfg.backtest.cost_bps),
                          smooth_halflife=float(cfg.backtest.get("smooth_halflife", 0)), periods_per_year=ppy / step)
    rows, curves, deciles = [], {}, {}
    for name, df in signals.items():
        df = df.dropna()
        ics = ic_report(df, fwd, panel.universe, hz, "s", ppy)
        bt = df[df["t"] % step == 0] if step > 1 else df
        row = {"signal": name}
        for k, v in ics.items():
            row[f"IC {k}"] = v["ic_mean"]
            row[f"ICIR {k}"] = v["icir"]
        if bt.empty:  # holdout shorter than one rebalance period: IC only
            rows.append(row)
            continue
        daily, st = run_backtest(bt, fwd1, "s", bcfg)
        curves[name] = daily
        row["PSR (net)"] = probabilistic_sharpe(daily["net"].values)
        row.update({"LS Sharpe (gross)": st["gross"].get("sharpe"), "LS Sharpe (net)": st["net"].get("sharpe"),
                    "LS ann. ret (net)": st["net"].get("ann_return"), "max DD (net)": st["net"].get("max_drawdown"),
                    "turnover/day": st["avg_turnover"]})
        rows.append(row)
        if name.startswith("MarketFormer") or name.startswith("lgbm"):
            deciles[name] = decile_returns(df, fwd1, "s")
    table = pd.DataFrame(rows).set_index("signal")
    trial_sr = np.array([curves[n]["net"].mean() / curves[n]["net"].std() for n in curves])
    table["DSR (net)"] = [deflated_sharpe(curves[n]["net"].values, trial_sr) if n in curves else np.nan
                          for n in table.index]
    coverage = quantile_coverage(mp, panel, list(cfg.model.quantiles))
    out = ensure_dir(run_dir / "report")
    table.to_csv(out / "summary.csv")

    prim = f"MarketFormer h{hz[int(cfg.backtest.primary_horizon)]}"
    yearly = {}
    for name in [prim] + [n for n in signals if n.startswith("lgbm") or n == "composite"]:
        if name in signals:
            hidx = int(cfg.backtest.primary_horizon)
            yearly[name] = ic_by_year(signals[name].dropna(), fwd, "s", hidx, panel.dates)
    yearly_df = pd.DataFrame(yearly)
    yearly_df.to_csv(out / "ic_by_year.csv")
    coverage.to_csv(out / "quantile_coverage.csv")
    save_json({"summary": table.reset_index().to_dict(orient="records"), "ic_by_year": yearly_df.to_dict(),
               "quantile_coverage": coverage.to_dict()},
              out / "metrics.json")

    imgs = {}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for name, d in curves.items():
        shown = ("lgbm h5", "ridge h5", "composite", "momentum_12_1", "reversal_1m")
        if name.startswith("MarketFormer") or name in shown:
            idx = pd.DatetimeIndex(panel.dates[d.index.values])
            ax.plot(idx, d["net"].cumsum(), label=name, lw=1.6 if name == prim else 1)
    ax.set_title(f"Long-short decile portfolio, cumulative net return ({bcfg.cost_bps:.0f} bps/side)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    imgs["curves"] = _img(fig)
    if deciles:
        fig, ax = plt.subplots(figsize=(10, 3.5))
        dd = pd.DataFrame(deciles)
        dd.plot.bar(ax=ax)
        ax.set_title("Annualized excess return by score decile (1-day holding)")
        ax.set_xlabel("decile (0 = lowest score)")
        ax.grid(alpha=0.3)
        imgs["deciles"] = _img(fig)
    if not yearly_df.empty:
        fig, ax = plt.subplots(figsize=(10, 3.5))
        yearly_df.plot.bar(ax=ax)
        ax.set_title(f"Mean daily rank IC by year (horizon {hz[int(cfg.backtest.primary_horizon)]}d)")
        ax.grid(alpha=0.3)
        imgs["yearly"] = _img(fig)
    html = ["<html><head><meta charset='utf-8'><title>MarketFormer report</title>",
            "<style>body{font-family:system-ui;margin:24px;max-width:1150px}table{border-collapse:collapse;font-size:12px}"
            "td,th{border:1px solid #ddd;padding:4px 6px;text-align:right}th{background:#f4f4f4}</style></head><body>",
            f"<h1>MarketFormer walk-forward report: {cfg.name}</h1>",
            f"<p>Test period {panel.dates[mp['t'].min()]} to {panel.dates[mp['t'].max()]}; "
            f"{mp['asset'].nunique()} assets. IC = mean daily Spearman correlation between signal and realized "
            "open-to-open forward return. ICIR annualized with overlap adjustment.</p>",
            table.to_html(float_format=lambda x: f"{x:.4f}")]
    for k in ("curves", "deciles", "yearly"):
        if k in imgs:
            html.append(f"<img src='data:image/png;base64,{imgs[k]}' style='max-width:100%'>")
    html.append("<h3>IC by year</h3>" + yearly_df.to_html(float_format=lambda x: f"{x:.4f}"))
    html.append("<h3>Quantile calibration</h3><p>Share of realized standardized returns below each predicted "
                "quantile (well calibrated = equal to the level).</p>"
                + coverage.to_html(float_format=lambda x: f"{x:.3f}"))
    html.append("</body></html>")
    (out / "report.html").write_text("\n".join(html))
    log.info("\n%s", table.to_string(float_format=lambda x: f"{x:.4f}"))
    return {"summary": table}
