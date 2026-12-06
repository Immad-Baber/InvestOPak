"""Regression tests for the Dec 2026 HMM / GA fixes."""
import numpy as np
import pandas as pd
import pytest

from backend import config, ga, price_adjust, regime, walkforward as wf


def _prices(n=900, seed=3, start="2010-01-01"):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * .99, "close": close,
                         "volume": rng.integers(1000, 5000, n).astype(float)}, index=idx)


# ---- corporate actions ---------------------------------------------------------------------------

def test_split_is_removed_but_real_moves_and_last_price_are_kept():
    df = _prices()
    df.iloc[500:, :4] = df.iloc[500:, :4] / 5           # 5-for-1 split on day 500
    df.iloc[300, df.columns.get_loc("close")] *= 1.09  # a real +9% day (inside the circuit limit)
    adj = price_adjust.adjust_prices(df)
    r = np.log(adj["close"]).diff()
    assert abs(r.iloc[500]) < 0.05                      # the -80% "crash" is gone
    assert price_adjust.discontinuity_days(df["close"]).sum() == 1
    assert adj["close"].iloc[-1] == df["close"].iloc[-1]  # latest price unchanged
    assert np.isclose(adj["close"].iloc[300] / adj["close"].iloc[299], df["close"].iloc[300] / df["close"].iloc[299])


def test_cheap_stock_rs1_circuit_floor_is_not_a_split():
    s = pd.Series([3.0, 3.0, 3.9, 3.9], index=pd.bdate_range("2020-01-01", periods=4))   # +Rs0.9 = +30%
    assert not price_adjust.discontinuity_days(s).any()


# ---- live regime ---------------------------------------------------------------------------------

def test_failed_hmm_is_never_faked(monkeypatch):
    monkeypatch.setattr(regime, "_fit_one", lambda X, mom, seed: None)      # every seed fails
    regime._mem.clear()
    res = regime.detect("FAILX", _prices())
    assert res["decision_source"] == "trend_rule_fallback" and res["n_models"] == 0


def test_todays_label_is_not_delayed_by_smoothing():
    pytest.importorskip("hmmlearn")
    df = _prices(seed=11)
    df.iloc[-6:, :4] = df.iloc[-6:, :4].values * np.exp(np.cumsum([0.06] * 6))[:, None]   # sharp new up-move
    regime._mem.clear()
    res = regime.detect("NEWUP", df)
    p = res["probs"].iloc[-1]
    assert res["labels"].iloc[-1] == p.idxmax()          # today's label = today's decision, not the old run


def test_stacker_roundtrip_matches_sklearn():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, len(regime.STACKER_FEATURES)))
    y = np.array(regime.LABELS)[(X[:, 3] > 0.5).astype(int) + (X[:, 3] > -0.5).astype(int)]
    st = wf._fit_stacker(X, y)
    mu, sd = np.array(st["mean"]), np.array(st["scale"])
    ref = LogisticRegression(max_iter=1000).fit((X - mu) / sd, y).predict_proba((X - mu) / sd)
    ours = regime.apply_stacker(st, X)
    order = [list(st["classes"]).index(l) for l in regime.LABELS]
    assert np.allclose(ours, ref[:, order], atol=1e-6)


def test_walkforward_stacking_uses_only_answers_known_before_the_year():
    rng = np.random.default_rng(1)
    rows = []
    for y in (2010, 2011, 2012):
        for d in pd.bdate_range(f"{y}-01-01", f"{y}-12-31"):
            m = rng.normal()
            rows.append({"test_year": y, "as_of": d.strftime("%Y-%m-%d"), "ticker": "A",
                         "regime": "Sideways", "confidence": .5, "hit": 0,
                         "actual_regime": regime.LABELS[int(np.clip(round(m), -1, 1)) + 1],
                         "outcome_date": (d + pd.Timedelta(days=14)).strftime("%Y-%m-%d"),
                         "p_bearish": .3, "p_sideways": .4, "p_bullish": .3,
                         "mom5": m, "mom10": m, "mom20": m, "mom60": 0.0})
    rows = pd.DataFrame(rows)
    out = wf.add_walkforward_stacking(rows, min_rows=200)
    assert out.loc[out.test_year == 2010, "stacked_regime"].isna().all()        # nothing earlier to learn from
    assert out.loc[out.test_year == 2011, "stacked_regime"].notna().all()
    # the 2011 stacker must not change if 2011/2012 answers are altered (they were unknown at the time)
    rows2 = rows.copy()
    rows2.loc[rows2.test_year >= 2011, "actual_regime"] = "Bearish"
    out2 = wf.add_walkforward_stacking(rows2, min_rows=200)
    assert (out.loc[out.test_year == 2011, "stacked_regime"].values == out2.loc[out2.test_year == 2011, "stacked_regime"].values).all()
    assert (out["hmm_regime"] == "Sideways").all()                                # plain HMM kept for comparison


# ---- GA ------------------------------------------------------------------------------------------

def test_old_saved_genomes_keep_their_behaviour():
    g = ga.repair({"rsi_period": 14})                    # genome saved before the new genes existed
    assert g["vote_pct"] == 50 and g["regime_mode"] == 0


def test_default_search_space_is_the_original_one():
    df = _prices(n=700, seed=4)
    res = ga.optimize(df, pop=4, generations=2, seed=3)
    assert res["best_genome"]["vote_pct"] == 50 and res["best_genome"]["regime_mode"] == 0


def test_regime_filter_keeps_strategy_flat_in_bearish_regime():
    df = _prices(seed=7)
    g = ga.repair({"use_ema": 1, "regime_mode": 1})
    bear = pd.Series("Bearish", index=df.index)
    assert ga.strategy(df, g, {"stock": bear, "market": None}).sum() == 0
    g0 = dict(g, regime_mode=0)
    assert ga.strategy(df, g0, {"stock": bear, "market": None}).sum() > 0


def test_ga_uses_adjusted_prices_and_never_selects_on_holdout():
    df = _prices(n=700, seed=9)
    df.iloc[600:, :4] = df.iloc[600:, :4] / 5            # split inside the holdout
    res = ga.optimize(df, pop=4, generations=1, seed=1)
    assert res["holdout_used_for_selection"] is False and res["selected_strategy"] in res["validation_scores"]
    assert res["results"]["buy_and_hold"]["test"]["total_return"] > -0.5     # no fake -80% split loss
    assert "1 corporate-action" in res["prices"]


def test_docs_dir_points_at_saved_results():
    assert (config.DOCS_DIR / "ga_results").exists() or (config.DOCS_DIR / "walkforward").exists() \
        or not (config.PROJECT_DIR.parent / "docs").exists()
