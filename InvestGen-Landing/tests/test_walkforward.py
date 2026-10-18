import numpy as np
import pandas as pd
import pytest

from backend import regime, walkforward as wf


@pytest.fixture(scope="module")
def six_years():
    """Synthetic 2000-2005 daily prices with alternating drift/volatility blocks."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2000-01-03", "2005-12-30")
    blocks = []
    while sum(len(b) for b in blocks) < len(idx):
        blocks += [rng.normal(.002, .008, 120), rng.normal(0, .004, 120), rng.normal(-.002, .015, 120)]
    r = np.concatenate(blocks)[: len(idx)]
    close = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * .99, "close": close,
                         "volume": 1000.0}, index=idx)


def _line(values, start="2010-01-01"):
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(values, index=idx, dtype=float)


def test_answer_key_uses_trend_around_the_day_scaled_by_volatility():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.01, 400)                               # normal daily moves of about 1%
    flat = 100 * np.exp(np.cumsum(noise))
    up = flat.copy(); up[300:] = up[300:] * np.exp(np.arange(100) * 0.02)       # strong rise after day 300
    down = flat.copy(); down[300:] = down[300:] * np.exp(-np.arange(100) * 0.02)
    a_up, a_down = wf.actual_regimes(_line(up)), wf.actual_regimes(_line(down))
    assert a_up.iloc[340] == "Bullish" and a_down.iloc[340] == "Bearish"
    # the answer key needs H days after the day: unknown for the last H days
    assert a_up.iloc[-wf.TRUTH_HALF_WINDOW:].isna().all()
    assert a_up.iloc[-wf.TRUTH_HALF_WINDOW - 1] in wf.LABELS


def test_flat_prices_are_sideways_and_scale_is_per_stock():
    rng = np.random.default_rng(2)
    calm = _line(100 * np.exp(np.cumsum(rng.normal(0, 0.002, 400))))
    labels = wf.actual_regimes(calm).dropna()
    assert set(labels.unique()) <= set(wf.LABELS)
    # the same 3% move counts as a trend for a calm stock but not for a jumpy one
    jumpy_scale = wf.regime_scale(_line(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 400))))).iloc[-1]
    calm_scale = wf.regime_scale(calm).iloc[-1]
    assert 0.03 > wf.TRUTH_K * calm_scale and 0.03 < wf.TRUTH_K * jumpy_scale


def test_simple_rule_uses_only_the_past():
    rng = np.random.default_rng(3)
    s = _line(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400))))
    a = wf.simple_rule_regimes(s)
    b = wf.simple_rule_regimes(s.iloc[:300])
    pd.testing.assert_series_equal(a.iloc[:300], b)               # future rows change nothing


def test_test_years_need_enough_training(six_years):
    # data start 2000 + 2 training years -> first test year 2002, last = last data year
    assert wf.test_years(six_years, first_test_year=2001, min_train_years=2) == [2002, 2003, 2004, 2005]
    assert wf.test_years(six_years, first_test_year=2004, min_train_years=2) == [2004, 2005]


def test_forward_filter_matches_hmmlearn_on_last_day(six_years):
    pytest.importorskip("hmmlearn")
    feats = regime._features(six_years)
    fold = wf.fit_fold(feats.loc[:"2002-12-31"], seeds=[0])
    model = fold["members"][0][0]
    X = (feats.values - fold["mu"]) / fold["sd"]
    filt = wf.forward_filter(model, X)
    # For the final day, forward-backward has no future to use, so it must equal the filter.
    for t in (300, 900, len(X) - 1):
        assert np.allclose(filt[t], model.predict_proba(X[: t + 1])[-1], atol=1e-8)


def test_appending_future_data_changes_nothing(six_years):
    pytest.importorskip("hmmlearn")
    cut = "2004-06-30"
    short, _ = wf.walk_forward("SYN", six_years.loc[:cut], first_test_year=2003, min_train_years=2, seeds=[0, 1])
    full, _ = wf.walk_forward("SYN", six_years, first_test_year=2003, min_train_years=2, seeds=[0, 1])
    full = full[full["as_of"] <= cut].reset_index(drop=True)
    assert len(short) == len(full) > 0
    assert (short["regime"] == full["regime"]).all()
    cols = ["p_bearish", "p_sideways", "p_bullish"]
    assert np.allclose(short[cols].values, full[cols].values)


def test_model_is_trained_only_on_earlier_years(six_years):
    pytest.importorskip("hmmlearn")
    rows, folds = wf.walk_forward("SYN", six_years, first_test_year=2003, min_train_years=2, seeds=[0])
    for f in folds:
        assert f["train_end"] < f"{f['test_year']}-01-01"
        assert (rows.loc[rows["test_year"] == f["test_year"], "as_of"] >= f"{f['test_year']}-01-01").all()


def test_calibration_uses_only_resolved_earlier_predictions(six_years):
    pytest.importorskip("hmmlearn")
    rows, _ = wf.walk_forward("SYN", six_years, first_test_year=2002, min_train_years=2, seeds=[0])
    cal = wf.add_walkforward_calibration(rows, min_samples=50)
    first = cal["test_year"].min()
    assert cal.loc[cal["test_year"] == first, "p_platt"].isna().all()       # nothing earlier to learn from
    for y in sorted(cal["test_year"].unique())[1:]:
        n_used = cal.loc[cal["test_year"] == y, "cal_train_n"].iloc[0]
        allowed = rows[(rows["test_year"] < y) & rows["hit"].notna() & (rows["outcome_date"] < f"{y}-01-01")]
        assert n_used == len(allowed)
        p = cal.loc[cal["test_year"] == y, "p_platt"]
        assert ((p >= 0) & (p <= 1)).all()


def test_score_has_baselines_confusion_and_kappa(six_years):
    pytest.importorskip("hmmlearn")
    rows, folds = wf.walk_forward("SYN", six_years, first_test_year=2003, min_train_years=2, seeds=[0])
    s = wf.score(wf.add_walkforward_calibration(rows, min_samples=50))
    assert set(s["accuracy"]) == {"hmm", "simple_trend_rule", "always_most_common_regime", "most_common_regime"}
    assert -1 <= s["kappa"]["hmm"] <= 1
    cm = s["confusion_matrix"]
    assert sum(v for row in cm.values() for v in row.values()) == s["resolved"]
    # hit means "label equals the answer key"
    res = rows[rows["hit"].notna()]
    assert ((res["regime"] == res["actual_regime"]).astype(int) == res["hit"].astype(int)).all()
    assert s["hindsight_agreement"] is not None and 0 <= s["hindsight_agreement"] <= 1
    assert len(wf.score_by_year(rows.assign(p_platt_regime=np.nan), folds)) == len(folds)


def test_kappa_zero_for_guessing_and_one_for_perfect():
    act = pd.Series(["Bullish", "Bearish", "Sideways"] * 50)
    assert wf._kappa(act, act) == 1.0
    assert abs(wf._kappa(pd.Series(["Bullish"] * 150), act)) < 1e-9


def test_detection_delay_counts_days_until_label_matches():
    rows = pd.DataFrame({"ticker": "X", "as_of": pd.bdate_range("2020-01-01", periods=30).strftime("%Y-%m-%d"),
                         "actual_regime": ["Bullish"] * 30,
                         "regime": ["Bearish"] * 4 + ["Bullish"] * 26})
    d = wf.detection_delay(rows)
    assert d["episodes"] == 1 and d["median_delay_days"] == 4 and d["caught_pct"] == 1.0
