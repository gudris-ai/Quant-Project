import numpy as np
import pandas as pd

from marketformer.data.fundamentals import _ttm_series, asof_panel
from marketformer.data.news import assign_trading_day, drop_generic
from marketformer.data.universe import membership_matrix


def test_news_after_close_rolls_to_next_trading_day():
    cal = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"])
    ts = pd.Series(pd.to_datetime(["2020-01-02 20:00", "2020-01-02 22:00", "2020-01-03 23:30"], utc=True))
    # 15:00 ET (before close) -> same day; 17:00 ET -> next day; Friday 18:30 ET -> Monday
    out = assign_trading_day(ts, cal)
    assert list(out.dt.strftime("%Y-%m-%d")) == ["2020-01-02", "2020-01-03", "2020-01-06"]


def test_drop_generic():
    df = pd.DataFrame({"title": ["a", "a", "a", "a", "b"], "ticker": ["X", "Y", "Z", "W", "X"]})
    assert list(drop_generic(df, 3)["title"]) == ["b"]


def test_membership_is_point_in_time():
    snaps = pd.Series([frozenset({"A", "B"}), frozenset({"A", "C"})],
                      index=pd.to_datetime(["2020-01-01", "2020-06-01"]))
    dates = pd.to_datetime(["2019-12-31", "2020-03-01", "2020-07-01"])
    m = membership_matrix(snaps, pd.DatetimeIndex(dates), ["A", "B", "C"])
    assert m.loc["2019-12-31"].sum() == 0
    assert m.loc["2020-03-01", "B"] and not m.loc["2020-03-01", "C"]
    assert m.loc["2020-07-01", "C"] and not m.loc["2020-07-01", "B"]


def test_ttm_from_ytd_and_availability():
    rows = pd.DataFrame([
        # FY2019 quarters (discrete) and FY
        {"start": "2019-01-01", "end": "2019-03-31", "val": 10, "filed": "2019-05-01", "form": "10-Q"},
        {"start": "2019-01-01", "end": "2019-06-30", "val": 25, "filed": "2019-08-01", "form": "10-Q"},
        {"start": "2019-01-01", "end": "2019-09-30", "val": 45, "filed": "2019-11-01", "form": "10-Q"},
        {"start": "2019-01-01", "end": "2019-12-31", "val": 70, "filed": "2020-02-15", "form": "10-K"},
        # restatement filed much later must not replace the original value
        {"start": "2019-01-01", "end": "2019-12-31", "val": 999, "filed": "2021-02-15", "form": "10-K"},
    ])
    s = _ttm_series(rows)
    fy = s[s["end"] == pd.Timestamp("2019-12-31")]
    assert float(fy["val"].iloc[0]) == 70
    p = asof_panel({"revenue": s}, pd.DatetimeIndex(["2020-02-14", "2020-02-17", "2022-01-01"]))
    assert np.isnan(p["revenue"].iloc[0])
    assert p["revenue"].iloc[1] == 70 and p["revenue"].iloc[2] == 70


def test_residualize_news_removes_characteristic_component():
    from marketformer.training.data import residualize_news

    rng = np.random.default_rng(0)
    T, N, C, D = 3, 60, 4, 5
    chars = rng.normal(size=(T, N, C)).astype(np.float32)
    news_idx = np.arange(T * N).reshape(T, N)
    news_idx[:, ::7] = -1
    beta = rng.normal(size=(C, D))
    shock = rng.normal(size=(T * N, D))
    feat = (chars.reshape(-1, C) @ beta + shock).astype(np.float32)
    out = residualize_news(news_idx, feat, chars, np.ones((T, N), bool), ridge=1e-6)
    for t in range(T):
        a = np.flatnonzero(news_idx[t] >= 0)
        r = out[news_idx[t, a]]
        assert np.abs(chars[t, a].T @ r).max() < 1e-2
        assert np.corrcoef(r[:, 0], shock[news_idx[t, a], 0])[0, 1] > 0.9
