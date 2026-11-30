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

## Results (CPU run, equity track)

`configs/equity.yaml`, 8 walk-forward folds with 2-year test blocks, out-of-sample 2012-01 to 2026-11, about 500
historical S&P 500 members a day, 1 seed, 0.47M parameters, about 1.5 hours on 8 CPU cores. Daily rank IC is against open-to-open
forward returns. Long-short is top minus bottom decile, 5 bps per side.

| signal | IC 1d | IC 5d | IC 20d | ICIR 20d | net Sharpe, daily rebalance | net Sharpe, score EWMA hl=5 |
|---|---|---|---|---|---|---|
| MarketFormer h5 | 0.006 | 0.011 | 0.013 | 0.29 | -0.26 | 0.08 |
| MarketFormer h1, trained without news | 0.009 | 0.016 | 0.023 | 0.45 | -0.03 | 0.30 |
| LightGBM h5 | 0.013 | 0.017 | 0.027 | 0.62 | -0.08 | 0.40 |
| Ridge h20 | 0.007 | 0.012 | 0.020 | 0.66 | -0.16 | 0.37 |
| blend h5 (MarketFormer + LightGBM ranks) | 0.012 | 0.017 | 0.024 | 0.59 | -0.23 | 0.36 |
| composite factor | 0.010 | 0.012 | 0.012 | 0.33 | -0.25 | -0.04 |

- No signal is statistically significant after costs. Every deflated Sharpe ratio is below 0.6, against a usual bar
  of 0.95.
- Quantiles are well calibrated. Realized coverage of the 10/25/50/75/90% quantiles is 10/25/49/74/90%.
- **News hurts.** The model trained without news has about twice the IC of the model trained with it.
  - The news model still relies on news: removing news at test time drops its 20-day IC from 0.011 to about 0.
  - So the news features (20% coverage, PCA'd MiniLM headline embeddings) give the model something to overfit,
    rather than signal it can use out of sample.
- **Fundamentals drive the 1-day IC.** In the no-news model, removing fundamentals at test time cuts IC at 1/5/20
  days from 0.008/0.013/0.018 to 0.001/0.005/0.013.
- Across folds, validation IC usually peaks after the first epoch. The model overfits fast at this data size.
- Cross-sectional prediction on large-cap US equities is hard. On this setup the multimodal transformer does not beat
  gradient-boosted trees on the same inputs.

## Results (CPU run, crypto track)

`configs/crypto_cpu.yaml`, 12 Binance USD-M perpetuals, 15-minute bars, horizons of 4/16/48 bars (1h/4h/12h).
Five half-year walk-forward folds with out-of-sample data from 2024-07 to 2026-11, about 1 hour on 8 CPU cores.
Long-short is top minus bottom quantile, 4 bps per side, rebalanced every 4 bars.

| signal | IC 1h | IC 4h | IC 12h | net Sharpe, hourly, decile | net Sharpe, EWMA hl=12, tercile |
|---|---|---|---|---|---|
| MarketFormer h4 | 0.022 | 0.036 | 0.053 | -4.4 | 0.29 |
| Ridge h48 | 0.023 | 0.036 | 0.054 | -6.0 | 0.48 |
| LightGBM h48 | 0.012 | 0.020 | 0.029 | -4.5 | 0.10 |
| blend h4 | 0.029 | 0.038 | 0.049 | -13.3 | -0.41 |

- **ICs look large, but costs dominate.** With 12 assets the decile book holds 1 coin per side. Trading it hourly
  loses everything to costs.
- **Smoothed and tercile settings were chosen after seeing the results.** No deflated Sharpe exceeds 0.08.
- **Order-book depth adds nothing.** Removing it at test time leaves IC unchanged (0.022/0.036/0.053), and so does
  removing market context. Fundamentals do not exist here; the static token is only the symbol embedding.
- Quantile coverage is 11/25/49/74/90% for the 10/25/50/75/90% levels.

## Layout

```
marketformer/data/        universe, prices, SEC fundamentals, news, Binance downloads
marketformer/features/    technical indicators, equity and crypto panel builders
marketformer/models/      encoders, MarketFormer
marketformer/training/    dataset, losses, trainer, walk-forward
marketformer/evaluation/  metrics, backtest, baselines, report
docs/research.md          papers and cross-disciplinary ideas behind the design
```
