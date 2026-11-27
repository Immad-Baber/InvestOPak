"""Automated Test: Production FastAPI Decision-Support Endpoints."""
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from InvestOPak_Fusion_v1.production.api import router
from InvestOPak_Fusion_v1.production.config import FEATURE_NAMES, MODEL_VERSION


@pytest.fixture(scope="module")
def client():
    app = FastAPI(title="Test App")
    app.include_router(router)
    return TestClient(app)


def test_production_status_endpoint(client):
    """Verify /api/production/status returns valid operational metadata."""
    res = client.get("/api/production/status")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "OPERATIONAL"
    assert data["version"] == MODEL_VERSION
    assert data["feature_count"] == len(FEATURE_NAMES)
    assert "model_sha256" in data


def test_production_metadata_endpoint(client):
    """Verify /api/production/metadata returns complete training metrics and schema."""
    res = client.get("/api/production/metadata")
    assert res.status_code == 200
    data = res.json()
    assert "metrics" in data
    assert "feature_importances" in data
    assert "hyperparameters" in data
    assert data["target_definition"]["horizon_sessions"] == 20


def test_get_rankings_all(client):
    """Verify GET /api/rankings returns full universe ranking."""
    res = client.get("/api/rankings")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "SUCCESS"
    assert data["model_version"] == MODEL_VERSION
    assert len(data["rankings"]) > 0

    first = data["rankings"][0]
    assert "ticker" in first
    assert "ranking_score" in first
    assert "probability_distribution" in first
    assert "missing_data_status" in first
    assert first["rank"] == 1


def test_get_rankings_top_and_bottom_views(client):
    """Verify GET /api/rankings with top and bottom quintile views."""
    res_top = client.get("/api/rankings?view=top&limit=5")
    assert res_top.status_code == 200
    data_top = res_top.json()
    assert data_top["view"] == "top"
    assert len(data_top["rankings"]) <= 5
    for r in data_top["rankings"]:
        assert r["quintile"] == 5

    res_bot = client.get("/api/rankings?view=bottom&limit=5")
    assert res_bot.status_code == 200
    data_bot = res_bot.json()
    assert data_bot["view"] == "bottom"
    assert len(data_bot["rankings"]) <= 5
    for r in data_bot["rankings"]:
        assert r["quintile"] == 1


def test_post_predict_with_features(client):
    """Verify POST /api/predict with direct feature dictionary."""
    dummy_features = {f: 0.5 for f in FEATURE_NAMES}
    payload = {"features": dummy_features}
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "SUCCESS"
    assert "probabilities" in data
    assert "predicted_class_label" in data
    assert "maximum_class_confidence" in data
    assert "meets_confidence_threshold" in data
    assert "abstention_recommended" in data
    assert "decision_support_message" in data


def test_post_predict_with_ticker(client):
    """Verify POST /api/predict with stock ticker lookup."""
    payload = {"ticker": "OGDC"}
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "SUCCESS"
    assert data["ticker"] == "OGDC"
    assert "ranking_score" in data
