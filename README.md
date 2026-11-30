# MarketFormer

A multimodal transformer that predicts the distribution and cross-sectional ranking of stock returns at several horizons,
trained and evaluated strictly walk-forward.

```
prices + indicators ─► patch time-series transformer ─┐
order book depth    ─► CNN over levels + patch transformer ─┤
news headlines      ─► sentence embeddings (publish-time stamped) ─► transformer ─┼─► fusion transformer (per stock)
fundamentals        ─► MLP (point-in-time SEC filings) ─┤            │
market context      ─► patch transformer, also gates price features ─┘            ▼
                                                    cross-sectional transformer (all stocks, same date)
                                                                    │
                                     return quantiles (non-crossing) + ranking score, horizons 1/5/20 days
```

## Two tracks

| | Equity (daily) | Crypto (intraday) |
|---|---|---|
| Universe | Historical S&P 500 members (point in time), 2004+ | 12 Binance USD-M perpetuals, 2023+ |
| Prices | Yahoo Finance, gaps filled from FNSPID for delisted names | Binance 1-minute klines, 15-minute bars |
| Order book | not available free for US stocks | Binance book depth at ±1..5% bands |
| News | FNSPID headlines (~15M), MiniLM embeddings → PCA | – |
| Company info | SEC EDGAR XBRL facts, first-filed values, available from filing date + 1 day | – |
| Targets | open-to-open log returns, entry at next open | close-to-close from bar t+1 |

Every modality is optional: missing inputs become masked tokens, and modality dropout trains the model to cope.

## Pipeline

```bash
pip install -e .
scripts/download_bulk.sh                                   # FNSPID + SEC bulk files (~30 GB)
python -m marketformer.cli download-equity --config configs/equity.yaml
python -m marketformer.cli build-equity    --config configs/equity.yaml
python -m marketformer.cli train           --config configs/equity.yaml   # masked pretraining + walk-forward fine-tuning
python -m marketformer.cli baselines       --config configs/equity.yaml   # factors, ridge, LightGBM on the same folds
python -m marketformer.cli evaluate        --config configs/equity.yaml   # runs/<name>/report/report.html
```

Any config value can be overridden on the command line, e.g. `train.epochs=3 model.disabled=[news]`.
The crypto track uses `download-crypto`, `build-crypto` and `configs/crypto.yaml`.

## Leakage controls

- **Walk-forward:** expanding training window, validation year, test year; an embargo of the longest horizon between
  each. Feature scaling statistics and news PCA are fit only on data before `data.norm_fit_end`.
- **Survivorship:** the universe on each date is that date's index membership; delisted names are kept.
- **Fundamentals:** values are used only after their filing date; later restatements never overwrite the original.
- **News:** headlines published after the 16:00 ET close count toward the next trading day; returns are measured
  from the next open.
- **Known gaps:** the sentence model was trained on text that postdates early test years; about 20% of historical
  members have no price history from either source; FNSPID news coverage starts in 2009 and is sparse before 2015.

## Evaluation

Daily rank IC and ICIR per horizon, decile long-short portfolios with 5 bps per-side costs, turnover, drawdown,
probabilistic and deflated Sharpe ratios, quantile calibration, IC by year, and modality ablations.

## Layout

```
marketformer/data/        universe, prices, SEC fundamentals, news, Binance downloads
marketformer/features/    technical indicators, equity and crypto panel builders
marketformer/models/      encoders, MarketFormer
marketformer/training/    dataset, losses, trainer, walk-forward
marketformer/evaluation/  metrics, backtest, baselines, report
docs/research.md          papers and cross-disciplinary ideas behind the design
```
