"""Unit tests for INVESTOPAK Explainability Engine (Layer 4).

Validates SHAP value calculations, mathematical additivity (f(x) = E[f(x)] + sum(phi)),
factor category aggregations, plain-language narrative generation, and global feature importance.
"""
import numpy as np
import pytest

shap = pytest.importorskip("shap")

from backend.explainability_engine import (
    compute_global_feature_importance,
    explain_stock_prediction,
    FEATURE_CATEGORY_MAP
)


def test_explain_stock_prediction_structure_and_additivity():
    """Verify local SHAP explanation payload and mathematical additivity."""
    res = explain_stock_prediction("OGDC", current_price=310.0)

    assert res["symbol"] == "OGDC"
    assert res["current_price"] == 310.0
    assert res["prediction_horizon_days"] == 20

    # 1. Forecast validation
    fc = res["forecast"]
    assert fc["direction"] in ["Bullish", "Sideways", "Bearish"]
    assert fc["direction_code"] in [0, 1, 2]
    assert 0.0 <= fc["confidence_pct"] <= 100.0
    assert isinstance(fc["expected_return_pct"], float)
    assert isinstance(fc["baseline_return_pct"], float)

    # 2. Additivity Verification: E[y] + sum(phi) == predicted_return
    base_ret = fc["baseline_return_pct"]
    pred_ret = fc["expected_return_pct"]
    total_shap_return = sum(f["return_impact_pct"] for f in res["all_feature_attributions"])
    reconstructed_return = round(base_ret + total_shap_return, 2)
    assert np.isclose(reconstructed_return, pred_ret, atol=0.25)

    # 3. Top drivers validation
    assert len(res["top_positive_drivers"]) > 0
    assert len(res["top_negative_drivers"]) > 0
    for pos in res["top_positive_drivers"]:
        assert pos["return_impact_pct"] > 0
    for neg in res["top_negative_drivers"]:
        assert neg["return_impact_pct"] < 0

    # 4. Factor Category Breakdown
    cats = res["factor_category_breakdown"]
    cat_names = {c["category"] for c in cats}
    expected_cats = {"Valuation", "Profitability", "Solvency", "Trend", "Momentum", "Volatility & Volume"}
    assert expected_cats.issubset(cat_names)

    total_weight = sum(c["weight_pct"] for c in cats)
    assert np.isclose(total_weight, 100.0, atol=1.5)

    # 5. Waterfall plot validation
    wf = res["waterfall_plot_data"]
    assert len(wf) >= 5
    assert wf[0]["label"] == "Base Baseline Return"
    assert np.isclose(wf[-1]["cumulative_pct"], pred_ret, atol=0.25)

    # 6. Plain-language narrative
    nar = res["narrative"]
    assert "OGDC" in nar["headline"]
    assert fc["direction"].upper() in nar["headline"]
    assert len(nar["executive_summary"]) > 20
    assert nar["primary_pillar"] in expected_cats


def test_feature_category_mapping_completeness():
    """Verify that all major technical and fundamental features are categorized."""
    from backend.ml_engine import get_production_bundle
    bundle = get_production_bundle()
    feature_cols = bundle["feature_cols"]

    assert len(feature_cols) == 65
    for col in feature_cols:
        cat = FEATURE_CATEGORY_MAP.get(col)
        assert cat in [
            "Valuation",
            "Profitability",
            "Solvency",
            "Trend",
            "Momentum",
            "Volatility & Volume"
        ], f"Feature {col} is not properly categorized in FEATURE_CATEGORY_MAP!"


def test_global_feature_importance():
    """Verify global feature importance rankings and macro pillar balance."""
    glob = compute_global_feature_importance(symbols=["OGDC", "SYS"], sample_size=40)

    assert glob["sample_size"] == 40
    assert glob["features_analyzed"] == 65

    # Pillar balance sums to 100%
    pillar = glob["pillar_balance"]
    assert np.isclose(pillar["technical_share_pct"] + pillar["fundamental_share_pct"], 100.0, atol=0.5)

    # Top features ranking check
    top_feats = glob["top_features"]
    assert len(top_feats) == 15
    for i in range(len(top_feats) - 1):
        assert top_feats[i]["return_mean_abs_shap"] >= top_feats[i + 1]["return_mean_abs_shap"]

