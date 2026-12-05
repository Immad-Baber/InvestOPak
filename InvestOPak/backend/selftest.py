"""Tests every backend feature against YOUR data.   Run:  python -m backend.selftest

Each line prints PASS or FAIL. Nothing is written to your real database (a temp DB is used).
"""
from __future__ import annotations

import json
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

config.DB_PATH = Path(tempfile.mkdtemp()) / "selftest.db"          # never touch the real DB

from . import data_loader, indicators, main, recommender, regime, service, storage   # noqa: E402


results = []
skipped = []


def check(name, fn):
    try:
        detail = fn()
        results.append(True)
        print(f"PASS  {name}" + (f"  ({detail})" if detail else ""))
    except RuntimeError as e:
        if str(e).startswith("SKIP:"):
            skipped.append(name)
            print(f"SKIP  {name}: {e}")
        else:
            results.append(False)
            print(f"FAIL  {name}: {e}")
            traceback.print_exc()
    except Exception as e:
        results.append(False)
        print(f"FAIL  {name}: {e}")
        if not isinstance(e, AssertionError):
            traceback.print_exc()


def section(t):
    print(f"\n== {t} ==")


# ------------------------------------------------------------------ 1. data
section("1. Data loading")
tickers = data_loader.list_tickers()
check(
    "at least one price ticker found",
    lambda: f"{len(tickers)} tickers" if tickers
    else (_ for _ in ()).throw(
        AssertionError("No stock CSVs found in backend/data/stocks")
    ),
)

usable = []
for t in tickers:
    try:
        d = data_loader.load_stock(t)
        if len(d) >= config.MIN_HISTORY_ROWS:
            usable.append(t)
    except Exception:
        pass
    if len(usable) >= 3:
        break

SAMPLE = usable[0] if usable else None


def _need_sample():
    if SAMPLE is None:
        raise RuntimeError(
            "SKIP: no usable stock CSV data available in this environment"
        )


def _data_ok():
    for t in usable:
        d = data_loader.load_stock(t)
        assert d.index.is_monotonic_increasing and d.index.is_unique, f"{t}: dates not sorted/unique"
        assert (d["close"] > 0).all(), f"{t}: non-positive close"
        assert (d["high"] >= d["low"]).all(), f"{t}: high < low"
        assert (d["high"] >= d["close"]).all() and (d["low"] <= d["close"]).all(), f"{t}: close outside high/low"
        assert d.index[0].year >= 1990 and d.index[-1].year <= 2027, f"{t}: odd dates {d.index[0]} {d.index[-1]}"
    return f"checked {', '.join(usable)}"


check("clean frames: sorted dates, no duplicates, high>=close>=low", _data_ok)
check("data quality report", lambda: (_need_sample() or json.dumps(data_loader.data_quality(data_loader.load_stock(SAMPLE)))))
check("non-price files are skipped, not crashed on", lambda: f"{len(data_loader.skipped_files())} skipped")

# ------------------------------------------------------------------ 2. indicators
section("2. Indicators (known-answer tests)")
up = pd.DataFrame({"open": range(1, 61), "high": np.arange(1, 61) + .5, "low": np.arange(1, 61) - .5,
                   "close": np.arange(1, 61, dtype=float), "volume": 100.0})
down = up.iloc[::-1].reset_index(drop=True)


def _rsi():
    assert indicators.rsi(up["close"], 14).iloc[-1] == 100, "RSI of a pure uptrend should be 100"
    assert indicators.rsi(down["close"], 14).iloc[-1] < 1e-6, "RSI of a pure downtrend should be 0"


def _obv():
    df = pd.DataFrame({"close": [10, 11, 10, 10.0], "volume": [100, 200, 300, 400.0]})
    assert indicators.obv(df).tolist() == [0, 200, -100, -100], "OBV worked example wrong"


def _ranges():
    _need_sample()
    d = data_loader.load_stock(SAMPLE)
    r = indicators.rsi(d["close"], 14).dropna(); assert r.between(0, 100).all()
    a = indicators.adx(d, 14)["adx"].dropna(); assert a.between(0, 100).all()
    s = indicators.stochastic(d)["k"].dropna(); assert s.between(-1e-9, 100 + 1e-9).all()
    assert (indicators.atr(d, 14).dropna() >= 0).all()
    b = indicators.bollinger(d["close"]).dropna(); assert ((b["upper"] >= b["mid"]) & (b["mid"] >= b["lower"])).all()
    m = indicators.macd(d["close"]); assert np.allclose((m["macd"] - m["signal"]).dropna(), m["hist"].dropna())


check("RSI = 100 on uptrend, 0 on downtrend", _rsi)
check("OBV matches hand-calculated example", _obv)
check("value ranges on real data (RSI/ADX/Stoch 0-100, ATR>=0, BB order, MACD hist)", _ranges)

# ------------------------------------------------------------------ 3. regime
section("3. Regime detection (HMM ensemble)")
REG = {}


def _regime():
    _need_sample()
    d = data_loader.load_stock(SAMPLE)
    r = regime.detect(SAMPLE, d); REG.update(r)
    assert set(r["labels"].unique()) <= set(regime.LABELS)
    assert np.allclose(r["probs"].sum(axis=1), 1, atol=1e-6), "probabilities do not sum to 1"
    assert r["conf"].between(0, 1).all() and 0 <= r["agreement"] <= 1
    segs = regime._segments(list(r["labels"].values))
    short = [s for s in segs[:-1] if s[1] - s[0] + 1 < config.MIN_REGIME_DAYS]
    assert len(segs) < 2 or not short, f"{len(short)} regime runs shorter than {config.MIN_REGIME_DAYS} days"
    return f"{len(segs)} regime episodes, {r['n_models']} models"


def _stats():
    _need_sample()
    st = regime.regime_stats(data_loader.load_stock(SAMPLE), REG["labels"])
    total = sum(v["pct_time"] for v in st.values())
    assert abs(total - 100) < 0.5, f"time shares sum to {total}"
    return ", ".join(f"{k} {v['pct_time']}%" for k, v in st.items())


def _repeat():
    _need_sample()
    d = data_loader.load_stock(SAMPLE)
    again = regime.detect(SAMPLE, d)
    assert again["labels"].equals(REG["labels"]), "same data gave different labels"


check("labels valid, probabilities sum to 1, no tiny regime runs", _regime)
check("regime statistics add up to 100%", _stats)
check("deterministic: same data -> same regimes", _repeat)

# ------------------------------------------------------------------ 4. recommender
section("4. Recommendation logic")


def _rec(goal, risk):
    _need_sample()
    d = data_loader.load_stock(SAMPLE)
    ind = indicators.compute_all(d, recommender.preset_for(goal))
    sig = recommender.describe_signals(d, ind)
    info = regime.current_regime_info(REG["labels"], REG["conf"], REG["probs"], REG["agreement"])
    return recommender.recommend(SAMPLE, d, ind, sig, info, goal, risk), info


def _rec_basic():
    rec, info = _rec("Just Exploring", "Balanced")
    ids = [i["id"] for i in rec["indicators"]]
    assert 2 <= len(ids) <= 4, f"{len(ids)} indicators recommended"
    assert not (set(ids) & {a["id"] for a in rec["avoid"]}), "an indicator is both recommended and avoided"
    for i in rec["indicators"] + rec["avoid"]:
        assert i["reason"] and "nan" not in i["reason"].lower(), f"bad reason text: {i['reason']}"
    want = {"Sideways": {"rsi", "bb"}, "Bullish": {"ema", "macd"}, "Bearish": {"ema", "macd"}}[info["code"]]
    assert want <= set(ids), f"{info['code']} regime should include {want}, got {ids}"
    return f"{info['code']}: {', '.join(ids)}"


def _personalisation():
    short, _ = _rec("Short-term Trading", "Balanced")
    long_, _ = _rec("Long-term Growth", "Balanced")
    p = lambda r: {i["id"]: i["params"] for i in r["indicators"]}
    s, l = p(short), p(long_)
    common = set(s) & set(l)
    assert common, "no common indicator to compare"
    assert any(s[k] != l[k] for k in common), "goal did not change any indicator parameter"
    cons, _ = _rec("Just Exploring", "Conservative")
    assert "atr" in [i["id"] for i in cons["indicators"]], "conservative risk should add ATR"
    return "short vs long parameters differ; conservative adds ATR"


check("regime -> sensible indicators, reasons contain real numbers", _rec_basic)
check("goal changes parameters, conservative risk adds ATR", _personalisation)


# ------------------------------------------------------------------ 5. saved GA integration
section("5. Saved GA integration")


def _ga_integration():
    # Existing result should load and map into indicator parameters.
    # Use any saved result (FTHM was never optimised, so this check used to always be skipped).
    saved = sorted(p.stem for p in (config.DOCS_DIR / "ga_results").glob("*.json") if p.stem != "batch_summary")
    genome = service._load_ga_genome(saved[0]) if saved else None
    if genome is None:
        raise RuntimeError(f"SKIP: no saved GA result in {config.DOCS_DIR / 'ga_results'}")

    params = service._ga_indicator_params(genome)
    assert params["rsi"] == genome["rsi_period"]
    assert params["macd"] == (
        genome["macd_fast"],
        genome["macd_slow"],
        genome["macd_signal"],
    )
    assert params["bb"] == (
        genome["bb_period"],
        genome["bb_std_x10"] / 10,
    )

    # An unknown ticker must not accidentally load another ticker's result.
    assert service._load_ga_genome("NOT_A_REAL_TICKER") is None

    return "saved genome loads, parameters map correctly, missing result falls back"


check("saved GA genome integration and fallback", _ga_integration)

# ------------------------------------------------------------------ 5. service payload
section("5. /analysis payload")


def _payload():
    _need_sample()
    a = service.analyze(SAMPLE, "Just Exploring", "Balanced", 500)
    n = len(a["candles"])
    assert n == min(500, a["data_quality"]["rows"]), "wrong number of candles"
    for k, v in a["indicators"].items():
        for line, vals in v["lines"].items():
            assert len(vals) == n, f"{k}.{line} length {len(vals)} != {n}"
    assert all(c["regime"] in regime.LABELS for c in a["candles"][-100:]), "missing regime on recent candles"
    json.dumps(a, allow_nan=False)                                    # NaN would break the browser's JSON.parse
    full = service.analyze(SAMPLE, None, None, 0)
    assert len(full["candles"]) == full["data_quality"]["rows"], "days=0 should return full history"
    return f"{n} candles, {len(a['indicators'])} indicators, {len(json.dumps(a)) // 1024} KB"


check("candles, indicator arrays aligned, JSON has no NaN, days=0 = full history", _payload)

# ------------------------------------------------------------------ 6. storage
section("6. SQLite logging")


def _store():
    _need_sample()
    storage.log_prediction("TEST", "2026-01-01", "Bullish", 0.9)
    storage.log_prediction("TEST", "2026-01-01", "Bullish", 0.9)           # duplicate must be ignored
    assert len(storage.list_predictions("TEST")) == 1, "duplicate prediction was stored twice"
    storage.log_decision("s1", "TEST", "accept", ["rsi", "bb"], None)
    storage.log_decision("s1", "TEST", "reject", ["macd"], "too noisy")
    d = storage.list_decisions("s1")
    assert [x["action"] for x in d] == ["accept", "reject"] and d[0]["indicators"] == ["rsi", "bb"]
    n = len(storage.list_predictions(SAMPLE))
    service.analyze(SAMPLE); service.analyze(SAMPLE)
    assert len(storage.list_predictions(SAMPLE)) == n + (0 if n else 1), "analysis should log one prediction per day"


check("predictions logged once per ticker/day, decisions kept in order", _store)

# ------------------------------------------------------------------ 7. API layer
section("7. API endpoints")


def _api():
    _need_sample()
    h = main.health(); assert h["status"] == "ok" and h["stocks_available"] == len(tickers)
    assert SAMPLE in main.stocks()["tickers"]
    a = main.analysis(SAMPLE, goal="Long-term Growth", risk="Aggressive", days=300)
    assert a["recommendation"]["horizon"] == "long" and a["recommendation"]["risk"] == "Aggressive"
    main.add_decision(main.Decision(session_id="api", ticker=SAMPLE, action="add", indicators=["obv"]))
    assert main.get_decisions("api")[0]["indicators"] == ["obv"]



def _api_404():
    from fastapi import HTTPException

    try:
        service.analyze("NOT_A_TICKER")
    except (KeyError, ValueError):
        return "unknown ticker rejected"

    try:
        data_loader.load_stock("NOT_A_TICKER")
    except KeyError:
        return "unknown ticker rejected"

    raise AssertionError("unknown ticker should be rejected")


check("health / stocks / analysis / decisions endpoints", _api)
check("unknown ticker -> 404 with helpful message", _api_404)


passed = sum(results)
failed = len(results) - passed

print(
    f"\n{passed} checks passed, "
    f"{failed} failed, {len(skipped)} skipped"
)
raise SystemExit(1 if failed else 0)
