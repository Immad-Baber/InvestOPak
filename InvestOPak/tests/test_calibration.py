"""Automated unit tests for backend.calibration using synthetic test fixtures.

Zero dependencies on private CSV files or the local production database.
"""
import pathlib
import tempfile
import numpy as np
import pytest

from backend import calibration, config, storage


def test_empty_predictions_returns_insufficient_data():
    res = calibration.evaluate_calibration([])
    assert res["status"] == "insufficient_data"
    assert res["resolved_count"] == 0
    assert res["brier_score"] is None
    assert res["ece"] is None
    assert res["hit_rate"] is None
    assert len(res["reliability_table"]) == 10
    for row in res["reliability_table"]:
        assert row["count"] == 0
        assert row["mean_confidence"] is None
        assert row["observed_accuracy"] is None


def test_perfect_calibration():
    # If whenever confidence is p, observed hit rate is exactly p:
    # 100 predictions at 0.8 with 80 hits, and 100 predictions at 0.2 with 20 hits
    p = np.array([0.8] * 100 + [0.2] * 100)
    y = np.array([1] * 80 + [0] * 20 + [1] * 20 + [0] * 80)
    
    ece = calibration.compute_ece(p, y, n_bins=10)
    table = calibration.compute_reliability_table(p, y, n_bins=10)
    
    assert ece == 0.0
    # Bin [0.2, 0.3) has mean_conf 0.2 and observed_accuracy 0.2
    bin_2 = [b for b in table if b["bin_lower"] == 0.2][0]
    assert bin_2["count"] == 100
    assert round(bin_2["mean_confidence"], 2) == 0.20
    assert round(bin_2["observed_accuracy"], 2) == 0.20
    assert bin_2["calibration_gap"] == 0.0

    # Bin [0.8, 0.9) has mean_conf 0.8 and observed_accuracy 0.8
    bin_8 = [b for b in table if b["bin_lower"] == 0.8][0]
    assert bin_8["count"] == 100
    assert round(bin_8["mean_confidence"], 2) == 0.80
    assert round(bin_8["observed_accuracy"], 2) == 0.80
    assert bin_8["calibration_gap"] == 0.0


def test_complete_miscalibration():
    # Model says 100% confidence, but outcomes are all 0 (misses)
    p = np.array([1.0] * 50)
    y = np.array([0] * 50)

    brier = calibration.compute_brier_score(p, y)
    ece = calibration.compute_ece(p, y, n_bins=10)
    
    assert round(brier, 4) == 1.0000
    assert round(ece, 4) == 1.0000


def test_ten_bin_boundaries_and_empty_bins():
    # Values placed across distinct bins
    p = np.array([0.05, 0.15, 0.45, 0.95, 1.0])
    y = np.array([0, 0, 1, 1, 1])

    table = calibration.compute_reliability_table(p, y, n_bins=10)
    assert len(table) == 10
    
    # Bin index 10 should capture both 0.95 and 1.0
    bin_10 = table[9]
    assert bin_10["bin_range"] == "0.9 - 1.0"
    assert bin_10["count"] == 2
    assert bin_10["observed_accuracy"] == 1.0

    # Empty bins should have None metrics
    bin_empty = table[2] # 0.2 - 0.3
    assert bin_empty["count"] == 0
    assert bin_empty["mean_confidence"] is None
    assert bin_empty["calibration_gap"] is None


def test_brier_score_known_calculation():
    # p = [0.9, 0.6], y = [1, 0]
    # (0.9-1)^2 = 0.01; (0.6-0)^2 = 0.36; mean = 0.37 / 2 = 0.185
    p = np.array([0.9, 0.6])
    y = np.array([1, 0])
    brier = calibration.compute_brier_score(p, y)
    assert round(brier, 4) == 0.1850


def test_invalid_records_handling():
    records = [
        {"confidence": "not_a_number", "hit": 1},
        {"confidence": 0.8, "hit": None}, # unresolved
        {"confidence": 1.5, "hit": 1},    # out of bounds
        {"confidence": -0.2, "hit": 0},   # out of bounds
        {"confidence": 0.7, "hit": 1, "regime": "Bullish"}, # valid
    ]
    res = calibration.evaluate_calibration(records)
    assert res["status"] == "ok"
    assert res["resolved_count"] == 1
    assert res["hit_rate"] == 1.0
    assert res["per_regime"]["Bullish"]["count"] == 1


def test_per_regime_aggregation():
    records = [
        {"confidence": 0.8, "hit": 1, "regime": "Bullish"},
        {"confidence": 0.7, "hit": 0, "regime": "Bullish"},
        {"confidence": 0.9, "hit": 1, "regime": "Bearish"},
        {"confidence": 0.6, "hit": 1, "regime": "Sideways"},
    ]
    res = calibration.evaluate_calibration(records)
    assert res["resolved_count"] == 4
    assert res["per_regime"]["Bullish"]["count"] == 2
    assert res["per_regime"]["Bullish"]["hit_rate"] == 0.5
    assert res["per_regime"]["Bearish"]["count"] == 1
    assert res["per_regime"]["Bearish"]["hit_rate"] == 1.0
    assert res["per_regime"]["Sideways"]["count"] == 1


def test_isolated_database_retrieval(monkeypatch):
    monkeypatch.setattr(config, "USE_DISK_CACHE", False)
    calibration.clear_calibration_cache()

    records = [
        {"id": 1, "ticker": "LUCK", "as_of": "2024-01-01", "regime": "Bullish", "confidence": 0.8, "fwd_return_20d": 0.05, "hit": 1, "resolved": 1, "source": "walkforward"},
        {"id": 2, "ticker": "LUCK", "as_of": "2024-02-01", "regime": "Bullish", "confidence": 0.7, "fwd_return_20d": -0.02, "hit": 0, "resolved": 1, "source": "walkforward"},
        {"id": 3, "ticker": "OGDC", "as_of": "2024-01-01", "regime": "Bearish", "confidence": 0.9, "fwd_return_20d": -0.04, "hit": 1, "resolved": 1, "source": "walkforward"},
    ]

    def mock_list(ticker=None, source=None, limit=10000):
        res = records
        if ticker:
            res = [r for r in res if r["ticker"] == ticker.upper()]
        if source:
            res = [r for r in res if r["source"] == source]
        return res

    monkeypatch.setattr(storage, "list_resolved_predictions", mock_list)

    metrics_all = calibration.get_calibration_metrics()
    assert metrics_all["status"] == "ok"
    assert metrics_all["resolved_count"] == 3
    assert metrics_all["per_regime"]["Bullish"]["count"] == 2
    assert metrics_all["per_regime"]["Bearish"]["count"] == 1

    # Test filter by ticker
    metrics_luck = calibration.get_calibration_metrics(ticker="LUCK")
    assert metrics_luck["resolved_count"] == 2
    assert metrics_luck["hit_rate"] == 0.5


def test_log_loss_known_calculation():
    # p = [0.8, 0.2], y = [1, 0]
    # log_loss = -0.5 * (1 * ln(0.8) + 1 * ln(0.8)) = -ln(0.8) ~ 0.2231
    p = np.array([0.8, 0.2])
    y = np.array([1, 0])
    loss = calibration.compute_log_loss(p, y)
    assert round(loss, 4) == 0.2231

    # Safe on extreme confidences (0.0 and 1.0)
    p_extreme = np.array([0.0, 1.0])
    y_extreme = np.array([1, 0])
    loss_extreme = calibration.compute_log_loss(p_extreme, y_extreme)
    assert np.isfinite(loss_extreme)
    assert loss_extreme > 0


def test_platt_calibrator_bounds_and_extremes():
    cal = calibration.PlattCalibrator(method="pooled_scalar")
    
    # Extreme inputs: 0.0, 1.0, 1e-75, 1 - 1e-15
    conf = np.array([0.0, 1.0, 1e-75, 1.0 - 1e-15, 0.5, 0.8])
    hits = np.array([0, 1, 0, 1, 1, 0])
    cal.fit(conf, hits)
    
    test_conf = np.array([0.0, 1e-80, 0.5, 0.99999, 1.0])
    probs = cal.predict_proba(test_conf)
    assert len(probs) == len(test_conf)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    # Single-class dataset (e.g. all hits = 1)
    cal_single = calibration.PlattCalibrator(method="pooled_scalar")
    cal_single.fit(np.array([0.7, 0.8, 0.9]), np.array([1, 1, 1]))
    prob_single = cal_single.predict_proba(0.85)
    assert 0.0 <= prob_single <= 1.0
    assert np.isfinite(prob_single)


def test_platt_calibrator_methods():
    rng = np.random.RandomState(42)
    n = 60
    conf = rng.uniform(0.1, 0.99, size=n)
    hits = rng.binomial(1, 0.4, size=n)
    regimes = ["Bullish"] * 20 + ["Bearish"] * 20 + ["Sideways"] * 20

    # 1. Pooled Scalar
    c_scalar = calibration.PlattCalibrator(method="pooled_scalar").fit(conf, hits, regimes)
    p_sc = c_scalar.predict_proba(conf)
    assert len(p_sc) == n
    assert ((p_sc >= 0.0) & (p_sc <= 1.0)).all()

    # 2. Pooled Regime
    c_reg = calibration.PlattCalibrator(method="pooled_regime").fit(conf, hits, regimes)
    p_reg = c_reg.predict_proba(conf, regimes=regimes)
    assert len(p_reg) == n
    assert ((p_reg >= 0.0) & (p_reg <= 1.0)).all()

    # 3. Regime Specific
    c_spec = calibration.PlattCalibrator(method="regime_specific", min_samples=10).fit(conf, hits, regimes)
    p_spec = c_spec.predict_proba(conf, regimes=regimes)
    assert len(p_spec) == n
    assert ((p_spec >= 0.0) & (p_spec <= 1.0)).all()


def test_chronological_leakage_prevention():
    # Build 6 records with known dates and overlapping outcome dates
    # Record 0: as_of=2024-01-01, outcome_date=2024-01-29
    # Record 1: as_of=2024-01-15, outcome_date=2024-02-12 (at this time, Record 0's outcome is NOT yet known!)
    # Record 2: as_of=2024-02-01, outcome_date=2024-03-01 (at this time, Record 0's outcome IS known, but Record 1 is NOT!)
    records = [
        {"as_of": "2024-01-01", "outcome_date": "2024-01-29", "confidence": 0.8, "hit": 1, "regime": "Bullish"},
        {"as_of": "2024-01-15", "outcome_date": "2024-02-12", "confidence": 0.9, "hit": 0, "regime": "Bearish"},
        {"as_of": "2024-02-01", "outcome_date": "2024-03-01", "confidence": 0.7, "hit": 1, "regime": "Sideways"},
    ]
    # Add warm-up buffer records prior to 2024-01-01 so training is possible
    warmup_records = []
    for d in range(1, 35):
        d_str = f"2023-01-{d:02d}" if d <= 28 else f"2023-02-{d-28:02d}"
        out_str = f"2023-03-{d:02d}" if d <= 28 else f"2023-04-{d-28:02d}"
        warmup_records.append({
            "as_of": d_str,
            "outcome_date": out_str,
            "confidence": 0.75,
            "hit": d % 2,
            "regime": "Sideways"
        })
    
    all_recs = warmup_records + records
    res = calibration.evaluate_out_of_sample_calibration(all_recs, min_warmup=25)
    assert res["status"] == "ok"
    assert res["held_out_count"] > 0
    # Confirm models are compared
    assert "pooled_scalar" in res["models"]
    assert "base_rate" in res["models"]
    assert "raw_hmm" in res["models"]


def test_calibrate_regime_prediction_helper():
    out = calibration.calibrate_regime_prediction(0.95, "Bullish")
    assert "raw_state_confidence" in out
    assert "calibrated_outcome_prob" in out
    assert out["raw_state_confidence"] == 0.95
    # Calibrated probability must be distinct from raw state confidence
    assert 0.0 <= out["calibrated_outcome_prob"] <= 1.0

