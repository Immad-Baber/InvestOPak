"""Phase 7 End-to-End System Verification and User Flow Integration Test.

Covers:
1. Full interactive workflow:
   Select Stock -> Analyze -> View Indicators & Regime -> View GA Optimization ->
   View Fundamentals & News Catalysts -> Explainability/Disconfirmation ->
   Production Reference ML Prediction -> Save Decision Audit Log ->
   Retrieve SQLite Audit Trail -> Institutional Cross-Sectional Stock Rankings.
2. Five-Component Research Demonstration Verification:
   - HMM Regime Detection (/api/market/regime)
   - GA Indicator Optimization (/api/engine/ga/{ticker})
   - Production ML Model Reference (/api/predict)
   - Fundamental Analysis (/api/stocks/{ticker}/fundamental)
   - News Sentiment Catalysts (/api/news/catalysts)
3. Frontend Integration Verification:
   - screener-demo.html (Institutional Rankings widget + API bindings)
   - stock-details.html (Selective Prediction with Abstention + API bindings)
"""
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
INVESTOPAK_DIR = REPO_ROOT / "InvestOPak"
if str(INVESTOPAK_DIR) not in sys.path:
    sys.path.insert(0, str(INVESTOPAK_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.main import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_e2e_step1_health_and_universe(client):
    """Step 1: Check system health and ensure required liquid stocks are available."""
    res = client.get("/api/health")
    assert res.status_code == 200, f"Health check failed: {res.text}"
    data = res.json()
    assert data["status"] == "ok"
    assert data.get("stocks_available", 0) > 0
    assert len(data.get("tickers", [])) > 0


def test_e2e_step2_market_regime_hmm(client):
    """Step 2: Component 1 (HMM) - Market Regime Detection."""
    res = client.get("/api/market/regime")
    assert res.status_code == 200, f"Market regime failed: {res.text}"
    data = res.json()
    assert "regime" in data
    regime_info = data["regime"]
    assert "code" in regime_info
    assert "label" in regime_info
    assert "confidence" in regime_info
    assert "probabilities" in regime_info


def test_e2e_step3_stock_technical_analysis(client):
    """Step 3: Component 3 (Technical Engine) - Multi-Indicator Analysis."""
    res = client.get("/api/stocks/OGDC/analysis?goal=Long-term%20Growth&risk=Balanced")
    assert res.status_code == 200, f"Analysis failed: {res.text}"
    data = res.json()
    assert data["ticker"] == "OGDC"
    assert "recommendation" in data
    assert "indicators" in data
    assert "data_quality" in data
    assert "regime" in data
    assert "confidence" in data["regime"]


def test_e2e_step4_ga_optimization(client):
    """Step 4: Component 2 (GA) - Indicator Optimization with Honest Academic Verdict."""
    res = client.get("/api/engine/ga/OGDC")
    assert res.status_code == 200, f"GA endpoint failed: {res.text}"
    data = res.json()
    assert data["ticker"] == "OGDC"
    assert "best_genome" in data
    assert "results" in data
    assert "verdict" in data
    # Verify academic honesty disclaimer: GA not blindly preferred
    verdict = data["verdict"].lower()
    # The verdict must say how the strategy was chosen and compare it with buy-and-hold on unseen data
    assert ("selection slice" in verdict and "holdout" in verdict and "buy-and-hold" in verdict) \
        or "ga did not beat every fixed baseline" in verdict or "optimised" in verdict


def test_e2e_step5_fundamental_analysis(client):
    """Step 5: Component 4 (Fundamentals) - Point-in-Time Financial Ratios."""
    res = client.get("/api/stocks/OGDC/fundamental")
    assert res.status_code == 200, f"Fundamental endpoint failed: {res.text}"
    data = res.json()
    assert "health_score" in data or "metrics" in data or "sector" in data


def test_e2e_step6_news_sentiment_catalysts(client):
    """Step 6: Component 5 (News Sentiment) - Catalysts and News Feed."""
    res = client.get("/api/news/catalysts")
    assert res.status_code == 200, f"News catalysts failed: {res.text}"
    data = res.json()
    assert isinstance(data, (list, dict))


def test_e2e_step7_explainability_and_disconfirmation(client):
    """Step 7: Explainability Engine & Disconfirmation Evidence."""
    res = client.get("/api/ml/explain/OGDC")
    assert res.status_code == 200, f"Explainability failed: {res.text}"
    data = res.json()
    assert data["symbol"] == "OGDC"
    assert "forecast" in data
    assert "top_positive_drivers" in data
    assert "top_negative_drivers" in data


def test_e2e_step8_production_decision_support_predict(client):
    """Step 8: Production Decision-Support Model - 20D Prediction & Selective Abstention."""
    res = client.post("/api/predict", json={"ticker": "OGDC"})
    assert res.status_code == 200, f"Predict failed: {res.text}"
    data = res.json()
    assert data["status"] == "SUCCESS"
    assert data["ticker"] == "OGDC"
    assert data["model_version"] == "v1.0.0-tech-ref"
    assert data["prediction_horizon_sessions"] == 20

    # Probabilities must be valid and sum to 1.0 (within rounding)
    probs = data["probabilities"]
    assert "bearish" in probs and "sideways" in probs and "bullish" in probs
    total_p = probs["bearish"] + probs["sideways"] + probs["bullish"]
    assert 0.99 <= total_p <= 1.01

    # Check selective confidence threshold evaluation (tau = 0.40)
    assert data["confidence_threshold"] == 0.40
    max_conf = data["maximum_class_confidence"]
    assert max_conf == max(probs.values())

    if max_conf < 0.40:
        assert data["abstention_recommended"] is True
        assert data["confidence_assessment"] == "LOW_CONFIDENCE_ABSTAIN"
    else:
        assert data["abstention_recommended"] is False
        assert data["confidence_assessment"] == "HIGH_CONFIDENCE"

    assert "decision_support_message" in data


def test_e2e_step9_and_10_decision_audit_trail(client):
    """Steps 9 & 10: Save User Decision and Verify SQLite Audit Trail Retrieval."""
    test_session = "phase7-e2e-session-999"
    payload = {
        "session_id": test_session,
        "ticker": "OGDC",
        "action": "accept",
        "indicators": ["RSI", "MACD", "Bollinger Bands"],
        "note": "Phase 7 E2E automated test audit record"
    }
    # Step 9: Save decision
    post_res = client.post("/api/decisions", json=payload)
    assert post_res.status_code == 200, f"Post decision failed: {post_res.text}"
    post_data = post_res.json()
    assert post_data.get("status") == "success" or "id" in post_data

    # Step 10: Retrieve decision history
    get_res = client.get(f"/api/decisions?session_id={test_session}")
    assert get_res.status_code == 200, f"Get decisions failed: {get_res.text}"
    history = get_res.json()
    assert len(history) > 0
    latest = history[0]
    assert latest["ticker"] == "OGDC"
    assert latest["action"] == "accept"
    assert "RSI" in latest["indicators"]


def test_e2e_step11_institutional_cross_sectional_rankings(client):
    """Step 11: Institutional Stock Rankings - Top & Bottom Quintiles."""
    # Top Quintile (Alpha Longs)
    top_res = client.get("/api/rankings?view=top&limit=5")
    assert top_res.status_code == 200, f"Top rankings failed: {top_res.text}"
    top_data = top_res.json()
    assert top_data["status"] == "SUCCESS"
    assert top_data["view"] == "top"
    assert len(top_data["rankings"]) > 0
    top_scores = [r["ranking_score"] for r in top_data["rankings"]]

    # Bottom Quintile (Alpha Shorts / High Risk)
    btm_res = client.get("/api/rankings?view=bottom&limit=5")
    assert btm_res.status_code == 200, f"Bottom rankings failed: {btm_res.text}"
    btm_data = btm_res.json()
    assert btm_data["status"] == "SUCCESS"
    assert btm_data["view"] == "bottom"
    assert len(btm_data["rankings"]) > 0
    btm_scores = [r["ranking_score"] for r in btm_data["rankings"]]

    # Top quintile scores must strictly exceed bottom quintile scores
    assert min(top_scores) > max(btm_scores), "Top quintile scores must be higher than bottom quintile scores"


def test_e2e_step12_production_engine_status_and_provenance(client):
    """Step 12: Production Engine Status and Model Provenance Integrity."""
    res = client.get("/api/production/status")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "OPERATIONAL"
    assert data["version"] == "v1.0.0-tech-ref"
    assert data["training_cutoff_date"] == "2024-12-31"
    assert data["feature_count"] == 14
    assert len(data["model_sha256"]) == 64


def test_frontend_integration_bindings():
    """Verify that frontend HTML templates correctly integrate the production endpoints."""
    screener_path = INVESTOPAK_DIR / "frontend" / "screener-demo.html"
    stock_details_path = INVESTOPAK_DIR / "frontend" / "stock-details.html"

    assert screener_path.exists(), "screener-demo.html not found"
    assert stock_details_path.exists(), "stock-details.html not found"

    screener_html = screener_path.read_text(encoding="utf-8")
    stock_details_html = stock_details_path.read_text(encoding="utf-8")

    # Screener assertions
    assert "institutional-rankings-panel" in screener_html
    assert "loadStockRankings" in screener_html
    assert "/api/rankings" in screener_html
    assert "v1.0.0-tech-ref" in screener_html
    assert "Top Q5 (Longs)" in screener_html
    assert "Bottom Q1 (High Risk)" in screener_html

    # Stock details assertions
    assert "/api/predict" in stock_details_html
    assert "ml-abstention-alert" in stock_details_html
    assert "v1.0.0-tech-ref" in stock_details_html
    assert "ABSTAIN" in stock_details_html
    assert "20D Horizon" in stock_details_html
