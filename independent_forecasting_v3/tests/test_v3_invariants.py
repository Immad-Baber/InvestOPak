"""Automated Invariant Verification Tests for Independent Forecasting V3."""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path
import sys

V3_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V3_DIR))

from v3_src.hmm_engine import PureGaussianHMM3
from v3_src.backtest_engine import run_long_short_backtest
from v3_src.evaluator import (
    compute_expected_calibration_error,
    compute_full_eval_metrics,
    compute_multiclass_brier_score,
)


def test_hmm_simplex_and_monotonicity():
    """Verify that pure-Python Gaussian HMM outputs valid probabilities and sorted states."""
    rng = np.random.default_rng(42)
    # Generate 3 regime-separated synthetic features
    X = np.concatenate([
        rng.normal(-0.05, 0.02, size=(100, 2)),
        rng.normal(0.00, 0.01, size=(100, 2)),
        rng.normal(0.05, 0.02, size=(100, 2)),
    ])
    hmm = PureGaussianHMM3(n_components=3, n_iter=30, seed=42).fit(X)
    probs = hmm.predict_proba(X)

    # 1. Simplex check: row sums equal 1.0 within numerical precision
    row_sums = probs.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

    # 2. State monotonicity: mean return of state 0 < state 1 < state 2
    assert hmm.means[0, 0] < hmm.means[1, 0] < hmm.means[2, 0]


def test_evaluator_metrics_bounds():
    """Verify that ECE, Brier, and Log Loss conform to mathematical bounds."""
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    p_pred = np.array([
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
        [0.7, 0.2, 0.1],
        [0.2, 0.6, 0.2],
        [0.1, 0.2, 0.7],
        [0.9, 0.05, 0.05],
        [0.05, 0.9, 0.05],
        [0.05, 0.05, 0.9],
    ])
    metrics = compute_full_eval_metrics(y_true, p_pred)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["brier_score"] <= 2.0
    assert 0.0 <= metrics["ece"] <= 1.0
    assert metrics["accuracy"] == 1.0  # Perfect predictions


def test_backtest_transaction_cost_deduction():
    """Verify that net returns strictly subtract transaction costs from gross returns."""
    dates = [f"2024-01-{i:02d}" for i in range(1, 41)]
    tickers = [f"T{i}" for i in range(20)]
    records = []
    rng = np.random.default_rng(42)
    for dt in dates:
        for tk in tickers:
            records.append({
                "trading_date": dt,
                "effective_ticker": tk,
                "pred_score": rng.normal(0, 1),
                "fwd_ret_20d": rng.normal(2, 5),
            })
    df = pd.DataFrame(records)
    res = run_long_short_backtest(df, score_col="pred_score", ret_col="fwd_ret_20d", rebalance_step=20, cost_per_leg_round_trip=0.005)

    assert "cumulative_return_gross_pct" in res
    assert "cumulative_return_net_pct" in res
    # Net return must be strictly less than gross return due to transaction costs
    assert res["cumulative_return_net_pct"] < res["cumulative_return_gross_pct"]
    assert res["transaction_cost_pct_per_rebalance"] == 1.0  # 2 * 0.5% = 1.0%
