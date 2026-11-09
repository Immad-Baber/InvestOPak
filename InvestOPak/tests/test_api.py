import pathlib
import tempfile
import uuid
from unittest.mock import patch
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend import calibration, config, data_loader, regime, storage
from backend.main import app

client = TestClient(app)


def _synthetic_stock_df(n=300):
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    base = 100.0 + np.cumsum(np.random.RandomState(42).randn(n) * 1.5)
    base = np.maximum(base, 10.0)
    return pd.DataFrame({
        "open": base,
        "high": base + 1.5,
        "low": base - 1.5,
        "close": base,
        "volume": np.full(n, 10000.0)
    }, index=dates)


def test_api_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "stocks_available" in data
    assert "tickers" in data


def test_api_stocks():
    res = client.get("/api/stocks")
    assert res.status_code == 200
    assert "tickers" in res.json()


def test_api_market_regime():
    with patch.object(data_loader, "load_stock", return_value=_synthetic_stock_df(300)):
        res = client.get("/api/market/regime")
        assert res.status_code == 200
        data = res.json()
        assert data["index"] == "KSE100"
        assert "regime" in data
        assert "code" in data["regime"]
        assert "confidence" in data["regime"]


def test_api_analysis_unknown_ticker():
    res = client.get("/api/stocks/NONEXISTENT_TICKER_123/analysis")
    assert res.status_code == 404
    assert "detail" in res.json()


def test_api_analysis_bad_goal_and_risk(monkeypatch=None):
    with patch.object(data_loader, "load_stock", return_value=_synthetic_stock_df(300)):
        res_goal = client.get("/api/stocks/LUCK/analysis?goal=invalid_goal_xyz")
        assert res_goal.status_code == 422
        assert "Invalid goal" in res_goal.json()["detail"]

        res_risk = client.get("/api/stocks/LUCK/analysis?risk=super_reckless")
        assert res_risk.status_code == 422
        assert "Invalid risk" in res_risk.json()["detail"]


def test_api_analysis_too_little_data(monkeypatch=None):
    with patch.object(data_loader, "load_stock", return_value=_synthetic_stock_df(10)):
        res = client.get("/api/stocks/TINY/analysis")
        assert res.status_code == 400
        assert "rows of history" in res.json()["detail"]


def test_api_analysis_success(monkeypatch=None, tmp_path=None):
    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "test.db"
        with patch.object(config, "DB_PATH", db_path):
            df = _synthetic_stock_df(300)
            mock_reg = {
                "labels": pd.Series(["Bullish"] * 300, index=df.index),
                "conf": pd.Series([0.85] * 300, index=df.index),
                "probs": pd.DataFrame({"Bullish": [0.85] * 300, "Sideways": [0.10] * 300, "Bearish": [0.05] * 300}, index=df.index),
                "agreement": 1.0,
                "n_models": 5
            }
            with patch.object(data_loader, "load_stock", return_value=df):
                with patch.object(regime, "detect", return_value=mock_reg):
                    res = client.get("/api/stocks/LUCK/analysis?goal=Long-term%20Growth&risk=Balanced")
                    assert res.status_code == 200
                    data = res.json()
                    assert data["ticker"] == "LUCK"
                    assert "regime" in data
                    assert data["regime"]["confidence"] == 85
                    assert "calibration" in data
                    assert "raw_state_confidence" in data["calibration"]
                    assert "calibrated_outcome_prob" in data["calibration"]
                    assert data["calibration"]["raw_state_confidence"] == 0.85
                    assert 0.0 <= data["calibration"]["calibrated_outcome_prob"] <= 1.0
                    assert "recommendation" in data
                    assert "conflicts" in data
                    assert isinstance(data["conflicts"], list)
                    assert "indicators" in data
                    assert "candles" in data


def test_api_decisions_post_and_get(tmp_path=None, monkeypatch=None):
    with tempfile.TemporaryDirectory() as td:
        db_path = pathlib.Path(td) / "test_decisions.db"
        with patch.object(config, "DB_PATH", db_path):
            session_id = f"test-session-{uuid.uuid4().hex[:8]}"

            post_res = client.post("/api/decisions", json={
                "session_id": session_id,
                "ticker": "LUCK",
                "action": "accept",
                "indicators": ["rsi", "macd", "bb"],
                "note": "Agreed with suggested indicators"
            })
            assert post_res.status_code == 200
            assert "id" in post_res.json()

            get_res = client.get(f"/api/decisions?session_id={session_id}")
            assert get_res.status_code == 200
            decisions = get_res.json()
            assert len(decisions) == 1
            assert decisions[0]["session_id"] == session_id
            assert decisions[0]["ticker"] == "LUCK"
            assert decisions[0]["action"] == "accept"
            assert decisions[0]["indicators"] == ["rsi", "macd", "bb"]


def test_api_calibration_endpoint(monkeypatch):
    monkeypatch.setattr(config, "USE_DISK_CACHE", False)
    calibration.clear_calibration_cache()
    test_record = [{
        "id": 1, "ticker": "LUCK", "as_of": "2024-01-01", "regime": "Bullish",
        "confidence": 0.85, "fwd_return_20d": 0.04, "hit": 1, "resolved": 1, "source": "walkforward"
    }]
    monkeypatch.setattr(storage, "list_resolved_predictions", lambda ticker=None, source=None, limit=10000: test_record)
    res = client.get("/api/calibration")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["resolved_count"] == 1
    assert data["hit_rate"] == 1.0
    assert "reliability_table" in data
    assert len(data["reliability_table"]) == 10
    assert "per_regime" in data
    assert data["per_regime"]["Bullish"]["count"] == 1


def test_api_technical_and_fundamental_endpoints():
    with patch.object(data_loader, "load_stock", return_value=_synthetic_stock_df(300)):
        # 1. Technical endpoint
        res_tech = client.get("/api/stocks/OGDC/technical")
        assert res_tech.status_code == 200
        data_tech = res_tech.json()
        assert data_tech["symbol"] == "OGDC"
        assert "total_score" in data_tech
        assert "subscores" in data_tech

        # 2. Fundamental endpoint
        res_fund = client.get("/api/stocks/OGDC/fundamental?as_of_date=2026-11-01")
        assert res_fund.status_code == 200
        data_fund = res_fund.json()
        assert data_fund["symbol"] == "OGDC"
        assert "total_score" in data_fund
        assert "subscores" in data_fund

        # 3. Multi-factor composite score endpoint
        res_multi = client.get("/api/stocks/OGDC/multi-factor-score?as_of_date=2026-11-01")
        assert res_multi.status_code == 200
        data_multi = res_multi.json()
        assert data_multi["symbol"] == "OGDC"
        assert "composite_score" in data_multi
        assert "technical" in data_multi
        assert "fundamental" in data_multi


def test_api_ml_endpoints():
    with patch("backend.ml_engine.predict_stock_ml", return_value={
        "symbol": "OGDC",
        "current_price": 310.0,
        "ml_prediction": {
            "direction": "Bullish",
            "probabilities": {"Bullish": 65.0, "Sideways": 25.0, "Bearish": 10.0},
            "expected_return_20d_pct": 5.4
        },
        "technical_analysis": {"score": 75.0, "rating": "Bullish"},
        "fundamental_analysis": {"score": 82.0, "rating": "Strong Fundamental Health"}
    }):
        res = client.get("/api/ml/predict/OGDC?price=310.0")
        assert res.status_code == 200
        data = res.json()
        assert data["symbol"] == "OGDC"
        assert data["ml_prediction"]["direction"] == "Bullish"
        assert data["ml_prediction"]["expected_return_20d_pct"] == 5.4
        assert "technical_analysis" in data
        assert "fundamental_analysis" in data


def test_api_ml_explain_endpoints():
    with patch("backend.explainability_engine.explain_stock_prediction", return_value={
        "symbol": "OGDC",
        "current_price": 310.0,
        "forecast": {"direction": "Bullish", "expected_return_pct": 5.4},
        "narrative": {"headline": "INVESTOPAK AI Bullish", "primary_pillar": "Valuation"},
        "factor_category_breakdown": [{"category": "Valuation", "net_impact_pct": 3.2}],
        "waterfall_plot_data": [{"label": "Base", "cumulative_pct": 2.1}]
    }):
        res = client.get("/api/ml/explain/OGDC?price=310.0")
        assert res.status_code == 200
        data = res.json()
        assert data["symbol"] == "OGDC"
        assert data["forecast"]["direction"] == "Bullish"
        assert "narrative" in data
        assert "waterfall_plot_data" in data

    with patch("backend.explainability_engine.compute_global_feature_importance", return_value={
        "sample_size": 100,
        "features_analyzed": 65,
        "pillar_balance": {"technical_share_pct": 60.0, "fundamental_share_pct": 40.0},
        "top_features": [{"feature": "fund_pe_ratio", "return_mean_abs_shap": 1.5}]
    }):
        res_glob = client.get("/api/ml/explain-global?sample_size=100")
        assert res_glob.status_code == 200
        glob_data = res_glob.json()
        assert glob_data["features_analyzed"] == 65
        assert "pillar_balance" in glob_data
        assert len(glob_data["top_features"]) == 1



