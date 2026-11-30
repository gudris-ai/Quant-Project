import numpy as np
import pandas as pd
import torch

from marketformer.config import load_config
from marketformer.evaluation.backtest import BacktestConfig, run_backtest
from marketformer.evaluation.metrics import daily_ic, perf_stats
from marketformer.features.technical import cs_rank
from marketformer.models.marketformer import MarketFormer, ModelConfig, ModelDims
from marketformer.training.losses import SupervisedLoss, masked_corr, pinball
from marketformer.training.walkforward import make_folds


def _batch(G=2, N=7, L=16, Fp=5, Fs=4, Fm=3, K=4, Fn=6, lob=False):
    b = {
        "price": torch.randn(G, N, L, Fp),
        "static": torch.randn(G, N, Fs),
        "sector": torch.randint(0, 3, (G, N)),
        "market": torch.randn(G, L, Fm),
        "news": torch.randn(G, N, K, Fn),
        "news_present": torch.rand(G, N, K) > 0.5,
        "stock_mask": torch.ones(G, N, dtype=torch.bool),
        "target": torch.randn(G, N, 2),
        "target_mask": torch.ones(G, N, 2, dtype=torch.bool),
    }
    b["static"][0, 0, 1] = float("nan")
    if G > 1:
        b["stock_mask"][1, -2:] = False
        b["target_mask"][1, -2:] = False
    if lob:
        b["lob"] = torch.randn(G, N, L, 10, 2)
        b["lob_extra"] = torch.randn(G, N, L, 3)
    return b


def _model(lob=False, **kw):
    dims = ModelDims(seq_len=16, n_price=5, n_horizons=2, n_static=4, n_sectors=3, n_market=3, n_news=6,
                     news_window=4, lob_levels=10 if lob else 0, lob_channels=2 if lob else 0,
                     lob_extra=3 if lob else 0)
    return MarketFormer(dims, ModelConfig(d_model=32, n_heads=4, patch_len=4, **kw))


def test_forward_shapes_and_monotone_quantiles():
    m = _model()
    out = m(_batch())
    assert out["score"].shape == (2, 7, 2)
    q = out["quantiles"]
    assert q.shape == (2, 7, 2, 5)
    assert (q.diff(dim=-1) >= 0).all()
    assert torch.isfinite(q).all()


def test_backward_and_pretrain_with_lob():
    m = _model(lob=True)
    b = _batch(lob=True)
    loss, parts = SupervisedLoss(m.cfg.quantiles, [1.0, 1.0])(m(b), b["target"], b["target_mask"])
    loss.backward()
    assert torch.isfinite(loss)
    m.zero_grad()
    pl, pp = m.pretrain_loss(b)
    pl.backward()
    assert set(pp) >= {"price", "news", "static", "lob"}


def test_padding_does_not_change_valid_outputs():
    torch.manual_seed(0)
    m = _model().eval()
    b = _batch(G=1, N=5)
    b["news_present"][:] = True
    b2 = {k: v.clone() for k, v in b.items()}
    b2["stock_mask"][0, 3:] = False
    b2["price"][0, 3:] = 100.0
    out_masked = m(b2)["score"][0, :3]
    b3 = {k: v[:, :3].clone() if v.dim() > 1 and k != "market" else v for k, v in b.items()}
    out3 = m(b3)["score"][0]
    assert torch.allclose(out_masked, out3, atol=1e-5)


def test_cross_section_disabled_is_per_asset():
    m = _model(use_cross_section=False).eval()
    b = _batch(G=1, N=4)
    s_full = m(b)["score"][0, 0]
    b1 = {k: (v[:, :1] if v.dim() > 1 and k != "market" else v) for k, v in b.items()}
    assert torch.allclose(s_full, m(b1)["score"][0, 0], atol=1e-5)


def test_losses():
    lv = torch.tensor([0.1, 0.5, 0.9])
    y = torch.zeros(4)
    q = torch.zeros(4, 3)
    assert pinball(q, y, lv, torch.ones(4, dtype=torch.bool)) == 0
    x = torch.randn(3, 50)
    c, n = masked_corr(x, 2 * x + 1, torch.ones(3, 50, dtype=torch.bool))
    assert torch.allclose(c, torch.ones(3), atol=1e-4)


def test_folds_are_embargoed_and_ordered():
    dates = pd.bdate_range("2010-01-01", "2016-12-31").values.astype("datetime64[D]")
    wf = load_config.__globals__["Config"]({"first_test": "2014-01-01", "val_days": 200, "embargo_days": 22,
                                           "test_freq": "year"})
    folds = make_folds(dates, wf, seq_len=64, max_horizon=20)
    assert [f.name for f in folds] == ["2014-01-01", "2015-01-01", "2016-01-01"]
    for f in folds:
        assert f.train.max() + 22 <= f.val.min()
        assert f.val.max() + 22 <= f.test.min()
        assert pd.Timestamp(dates[f.test[0]]).year == pd.Timestamp(f.name).year


def test_daily_ic_and_backtest_perfect_signal():
    rng = np.random.default_rng(0)
    T, N = 60, 40
    fwd1 = rng.normal(0, 0.01, (T, N))
    t, a = np.meshgrid(np.arange(T), np.arange(N), indexing="ij")
    preds = pd.DataFrame({"t": t.ravel(), "asset": a.ravel(), "s": fwd1.ravel()})
    ic = daily_ic(preds["t"].values, preds["s"].values, fwd1.ravel())
    assert np.allclose(ic, 1.0)
    daily, st = run_backtest(preds, np.log1p(fwd1), "s", BacktestConfig(cost_bps=0))
    assert (daily["gross"] > 0).all()
    assert st["gross"]["sharpe"] > 5


def test_perf_stats_drawdown():
    r = pd.Series([0.1, -0.5, 0.1])
    assert perf_stats(r)["max_drawdown"] < -0.49


def test_cs_rank_range():
    df = pd.DataFrame(np.random.randn(5, 30))
    r = cs_rank(df)
    assert r.min().min() >= -1 and r.max().max() <= 1
    assert abs(r.mean(1)).max() < 1e-9


def test_psr_dsr():
    from marketformer.evaluation.metrics import deflated_sharpe, probabilistic_sharpe

    rng = np.random.default_rng(1)
    good = rng.normal(0.002, 0.01, 2000)
    assert probabilistic_sharpe(good) > 0.99
    assert probabilistic_sharpe(-good) < 0.01
    trials = rng.normal(0, 0.05, 200)
    assert deflated_sharpe(good, trials) <= probabilistic_sharpe(good)
