# Research notes: what informed the design

Each entry: the idea, where it came from, and what this repo does with it.

## Finance and machine learning

| Idea | Source | Used here |
|---|---|---|
| Neural nets on many firm characteristics beat linear factor models out of sample, mainly through interactions | Gu, Kelly & Xiu, "Empirical Asset Pricing via Machine Learning" (RFS 2020) | Ranked characteristics + SEC fundamentals form the company-info modality; ridge and LightGBM on the same features are baselines |
| Attention across stocks, alternating intra-stock (time) and inter-stock aggregation; market state gates which features matter | MASTER, Li et al. (AAAI 2024), arXiv:2312.15235 | Fusion over a stock's tokens, then a cross-sectional transformer over all stocks on a date; `market_gate` rescales price features from the latest market state |
| Daily cross-sectional z-scoring of labels turns regression into ranking | MASTER; Yang et al. (2020) | Targets are de-meaned, standardized per date (`training/data.py`); IC loss trains the ranking directly |
| Loss choice matters for stock ranking (pointwise vs pairwise vs listwise) | "On Evaluating Loss Functions for Stock Ranking", arXiv:2510.14156 | Pinball (distribution) + IC (correlation) by default, optional ListNet |
| Patch-based masked pretraining on stock series improves IC/ICIR after fine-tuning; vanilla transformer encoders already strong | CI-STHPAN (AAAI 2024); PatchTST (Nie et al. 2023) | `PatchSeriesEncoder` + masked patch reconstruction across all modalities before supervised fine-tuning |
| Pretraining that reconstructs diverse indicators transfers across markets; big financial foundation models do not scale reliably | DIVINE, arXiv:2610.02866 | Pretraining targets include every engineered indicator, not raw prices; model size kept small |
| LLM embeddings of news predict returns; markets under-react to news text; purging the part of news predictable from characteristics ("news shocks") doubles predictive power | Chen, Kelly & Xiu (2023/2026); Didisheim, Kelly et al. NBER w35093 | Headline embeddings stamped to the trading day by publish time; `news_resid` option orthogonalizes news features to characteristics per date |
| Chronologically consistent language models avoid look-ahead from pretraining corpora | He et al., arXiv:2502.21206 | Documented limitation: the sentence model was trained on text after the test periods (see README) |
| Deep models on raw limit order books (CNN over levels, then temporal model) | DeepLOB (Zhang et al. 2019), TransLOB | `LOBEncoder`: convolution over depth levels, then patch transformer over time |

## Forecast evaluation and overfitting

| Idea | Source | Used here |
|---|---|---|
| Purging and embargo between train and test when labels overlap in time | López de Prado, *Advances in Financial Machine Learning* (2018) | `make_folds` embargoes by the longest horizon between train, validation and test |
| Sharpe ratios of the best of N trials are inflated; correct with PSR / Deflated Sharpe | Bailey & López de Prado (2012, 2014) | `probabilistic_sharpe`, `deflated_sharpe` in the report, deflating by every configuration tried |

## Cross-disciplinary

| Idea | Source field | Used here |
|---|---|---|
| Train with a strictly proper scoring rule (CRPS) so the predicted distribution is calibrated, not just the mean | Weather forecasting: GenCast (Nature 2024), FGN (arXiv:2506.10772), AIFS-CRPS | Pinball loss averaged over quantile levels is a discretized CRPS; quantile coverage is reported |
| Ensembles of independently trained models beat any one member under uncertainty | Weather ensembles (ECMWF ENS, GenCast) | Seed ensembles per walk-forward fold (`train.seeds`) |
| One model that degrades gracefully when inputs are missing: per-modality tokens + modality dropout instead of imputation | Medical multimodal learning (TCGA survival with Perceiver IO + modality dropout; MICCAI 2025 modality dropout) | Missing modalities are padding-masked tokens; modality dropout during training; ablations disable each modality at test time |
| Distribution shift: normalize each input window, adapt only normalization statistics at test time | Time-series forecasting (RevIN, ICLR 2022; test-time adaptation, arXiv:2602.00073) | Volatility-normalized returns and robust scaling fit only on early data; warm-start refits each walk-forward fold |
