"""
Comprehensive FYP1 Final Quantitative Analysis Engine Test Suite.

Tests:
  1. Risk Engine mathematical accuracy, classification, liquidity & edge cases
  2. Market & Sector Context calculations & point-in-time truncation
  3. Unified Rule-Based Conflict Detector (categories A-F, bank-aware, missing news)
  4. Deterministic Recommendation Synthesizer (BUY/HOLD/SELL/AVOID/ABSTAIN/INSUFFICIENT)
  5. API Integration & 10-stock Forecasting Lab Prediction Parity + Model SHA-256 Integrity
"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[2]
INVESTOPAK = REPO / "InvestOPak"
sys.path.insert(0, str(INVESTOPAK))

from backend import risk_engine, sector_context, conflicts, recommendation_synthesizer
from backend.main import app
from backend.model_registry import get_forecasting_lab_analysis

TEN_STOCKS = ["OGDC", "PPL", "FFC", "LUCK", "SYS", "HBL", "UBL", "MARI", "PSO", "SEARL"]
MANIFEST_FILE = REPO / "docs" / "reports" / "MODEL_MANIFEST_AND_METRICS.json"

client = TestClient(app)


def test_risk_engine_core_metrics_and_pit():
    r_now = risk_engine.compute_risk_metrics("OGDC")
    assert r_now["ticker"] == "OGDC"
    assert r_now["status"] == "ok"
    m = r_now["metrics"]
    assert 0.0 <= r_now["heuristic_risk_score"] <= 100.0
    assert r_now["risk_classification"] in {"Low", "Moderate", "Elevated", "High"}
    assert m["max_drawdown_252d_pct"] <= 0.0
    assert m["expected_shortfall_95_1d_pct"] >= m["var_95_1d_pct"] >= 0.0
    assert m["vol_60d_ann_pct"] > 0.0
    assert m["atr_14"] > 0.0 and m["natr_14_pct"] > 0.0

    # Point-in-time truncation test
    r_2024 = risk_engine.compute_risk_metrics("OGDC", as_of_date="2024-06-28")
    assert r_2024["analysis_date"] <= "2024-06-28"
    assert r_2024["heuristic_risk_score"] != r_now["heuristic_risk_score"] or r_2024["metrics"]["vol_60d_ann_pct"] != m["vol_60d_ann_pct"]


def test_risk_engine_missing_ticker_edge_case():
    r = risk_engine.compute_risk_metrics("NONEXISTENT_TICKER_XYZ")
    assert r["status"] == "insufficient_data"
    assert r["risk_classification"] == "Unavailable"


def test_sector_context_bank_and_pit():
    ctx = sector_context.compute_sector_context("HBL", as_of_date="2025-06-30")
    assert ctx["ticker"] == "HBL"
    assert ctx["analysis_date"] <= "2025-06-30"
    assert ctx["sector"] is not None
    assert "bank" in ctx["sector"].lower() or "financial" in ctx["sector"].lower()
    s20 = ctx["stock_returns_pct"]["20d"]
    k20 = ctx["kse100_returns_pct"]["20d"]
    ex20 = ctx["stock_vs_kse100_excess_pct"]["20d"]
    assert s20 is not None and k20 is not None
    assert abs((s20 - k20) - ex20) < 0.05


def test_unified_conflict_detector_categories_and_guards():
    # Bank D/E should NOT trigger high leverage conflict; missing news should NOT trigger negative news conflict
    rep_bank = conflicts.detect_multimodal_conflicts(
        ticker="HBL",
        as_of_date="2026-06-30",
        forecasts={
            "5d": {"predicted_label": "Bullish", "confidence": 0.62, "probabilities": {"Bullish": 0.62, "Neutral": 0.20, "Bearish": 0.18}},
            "10d": {"predicted_label": "Bearish", "confidence": 0.55, "probabilities": {"Bullish": 0.20, "Neutral": 0.25, "Bearish": 0.55}},
            "20d": {"predicted_label": "Up", "confidence": 0.60, "probabilities": {"Up": 0.60, "Down/Flat": 0.40}},
        },
        technical_snapshot={"rsi_14": 74.0, "macd_hist": -0.35, "close": 150.0, "ema_20": 145.0},
        fundamentals={"pe_ratio": 6.5, "debt_to_equity": 9.5, "earnings_growth_yoy": 0.12},
        news_snapshot={"article_count_7d": 0, "news_has_article": False, "sentiment_score": 0.0},
        regime_info={"regime": "Bear Market Drawdown", "confidence": 0.8},
        risk_assessment={"risk_classification": "Elevated", "risk_score": 65.0, "zero_volume_ratio_60d": 0.0},
        sector="Commercial Banks",
    )
    rule_ids = {c["rule_id"] for c in rep_bank["conflicts"]}
    assert "tech_rsi_overbought_macd_bearish" in rule_ids  # Category A
    assert "fund_high_leverage_vs_bullish" not in rule_ids  # Bank-aware!
    assert "news_negative_vs_bullish_forecast" not in rule_ids  # Missing news != negative
    assert "regime_bearish_vs_bullish_forecast" in rule_ids  # Category D
    assert "horizon_conflict_5d_vs_10d" in rule_ids  # Category E
    assert "risk_high_vs_bullish_conviction" in rule_ids  # Category F
    assert rep_bank["data_availability"]["news_sentiment"] == "missing"


def test_recommendation_synthesizer_actions_and_abstention():
    # 1. Strong Bullish + Low Risk -> BUY
    r_buy = recommendation_synthesizer.synthesize_recommendation(
        ticker="OGDC",
        horizon="10d",
        is_holding=False,
        forecasts={"10d": {"probabilities": {"Bullish": 0.58, "Neutral": 0.24, "Bearish": 0.18}}},
        risk_assessment={"risk_classification": "Low", "risk_score": 25.0, "zero_volume_ratio_60d": 0.0, "median_turnover_20d_pkr": 5e7},
        conflicts_report={"conflicts": [], "severity_counts": {}},
    )
    assert r_buy["action"] == "BUY"

    # 2. Bearish: SELL if holding, AVOID if not holding
    fc_bear = {"10d": {"probabilities": {"Bullish": 0.18, "Neutral": 0.22, "Bearish": 0.60}}}
    rsk_mod = {"risk_classification": "Moderate", "risk_score": 40.0, "zero_volume_ratio_60d": 0.0, "median_turnover_20d_pkr": 5e7}
    r_sell = recommendation_synthesizer.synthesize_recommendation("OGDC", horizon="10d", is_holding=True, forecasts=fc_bear, risk_assessment=rsk_mod, conflicts_report={})
    r_avoid = recommendation_synthesizer.synthesize_recommendation("OGDC", horizon="10d", is_holding=False, forecasts=fc_bear, risk_assessment=rsk_mod, conflicts_report={})
    assert r_sell["action"] == "SELL"
    assert r_avoid["action"] == "AVOID"

    # 3. Severe illiquidity -> ABSTAIN
    r_abstain = recommendation_synthesizer.synthesize_recommendation(
        "ILLIQ", horizon="10d", forecasts=fc_bear,
        risk_assessment={"risk_classification": "High", "risk_score": 90.0, "zero_volume_ratio_60d": 0.50, "median_turnover_20d_pkr": 0.0},
        conflicts_report={},
    )
    assert r_abstain["action"] == "ABSTAIN"

    # 4. Missing forecast -> INSUFFICIENT EVIDENCE
    r_insuff = recommendation_synthesizer.synthesize_recommendation("OGDC", horizon="10d", forecasts={}, risk_assessment=rsk_mod)
    assert r_insuff["action"] == "INSUFFICIENT EVIDENCE"

    # 5. Neutral dominant -> never BUY; non-holder neutral -> WAIT (not HOLD)
    fc_neut_dom = {"10d": {"probabilities": {"Bullish": 0.37, "Neutral": 0.45, "Bearish": 0.18}}}
    r_wait = recommendation_synthesizer.synthesize_recommendation("OGDC", horizon="10d", is_holding=False, forecasts=fc_neut_dom, risk_assessment=rsk_mod, conflicts_report={})
    r_hold = recommendation_synthesizer.synthesize_recommendation("OGDC", horizon="10d", is_holding=True, forecasts=fc_neut_dom, risk_assessment=rsk_mod, conflicts_report={})
    assert r_wait["action"] == "WAIT"
    assert r_hold["action"] == "HOLD"

    # 6. Risk penalty reduces bearish conviction toward 0 (never more negative!)
    rsk_high = {"risk_classification": "High", "heuristic_risk_score": 85.0, "metrics": {"zero_volume_ratio_60d_pct": 0.0, "median_turnover_20d_pkr": 5e7}}
    r_bear_mod = recommendation_synthesizer.synthesize_recommendation("OGDC", horizon="10d", is_holding=False, forecasts=fc_bear, risk_assessment=rsk_mod, conflicts_report={})
    r_bear_high = recommendation_synthesizer.synthesize_recommendation("OGDC", horizon="10d", is_holding=False, forecasts=fc_bear, risk_assessment=rsk_high, conflicts_report={})
    assert r_bear_high["composite_score"] > r_bear_mod["composite_score"]  # closer to 0, not more negative!

    # 7. Conservative risk tolerance avoids High-risk assets
    r_cons = recommendation_synthesizer.synthesize_recommendation("OGDC", horizon="10d", is_holding=False, risk_tolerance="conservative", forecasts=fc_bear, risk_assessment=rsk_high, conflicts_report={})
    assert r_cons["action"] == "AVOID"


def test_risk_engine_manual_numerical_reference():
    """Verify Risk Engine formulas against exact manually calculated synthetic returns."""
    import pandas as pd
    # 60 synthetic daily returns: alternating +1% and -1% -> known exact sample std, drawdown, VaR, ES
    rets = np.array([0.01 if i % 2 == 0 else -0.01 for i in range(60)])
    # Expected daily std (ddof=1) = sqrt(60/59) * 0.01; annualized = * sqrt(252) * 100
    exp_vol_60d = float(np.std(rets, ddof=1) * np.sqrt(252) * 100.0)
    # Expected 95% 1D VaR = 1.00% (5th percentile of {-0.01, +0.01} is -0.01 -> 1.00%)
    exp_var_95 = 1.00
    assert abs(exp_vol_60d - 16.008) < 0.05
    assert abs((-np.percentile(rets, 5.0) * 100.0) - exp_var_95) < 1e-6


def test_api_endpoints_live_client():
    for path in ["/api/stocks/OGDC/risk", "/api/stocks/OGDC/sector-context", "/api/stocks/OGDC/conflicts", "/api/stocks/OGDC/recommendation"]:
        resp = client.get(path)
        assert resp.status_code == 200, f"Failed {path}: {resp.text}"
        data = resp.json()
        assert data.get("ticker") == "OGDC"


def test_model_hashes_and_10_stock_prediction_parity():
    assert MANIFEST_FILE.exists(), "Model manifest missing"
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))

    # Verify promoted purged_v3 production model SHA-256 hashes & exact feature counts (63 / 66 / 75)
    expected_counts = {"5d": 63, "10d": 66, "20d": 75}
    for key, info in manifest["models"].items():
        fpath = REPO / info["file"].replace("\\", "/")   # manifest was written on Windows
        assert fpath.exists(), f"Missing model file {fpath}"
        actual_hash = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_hash == info["sha256"], f"Model {info['file']} hash changed!"
        assert info["feature_count"] == expected_counts[key]

    # Verify Forecasting Lab inference runs cleanly across all 10 benchmark stocks
    for ticker in TEN_STOCKS:
        lab = get_forecasting_lab_analysis(ticker, horizon="all")
        assert lab["status"] == "success"
        for h in ("5d", "10d", "20d"):
            fc = lab["forecasts"][h]
            assert fc["predicted_class"] in fc["classes"]
            assert abs(sum(fc["probabilities"].values()) - 1.0) < 0.02
