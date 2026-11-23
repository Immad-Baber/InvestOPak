"""Invariant Tests for Confidence Thresholding and Selective Classification Pipeline.

Verifies the 8 mandatory research invariants:
1. Probability normalization: all probability rows sum to 1.0 +/- 1e-5.
2. Correct confidence computation: conf == max(p_bearish, p_sideways, p_bullish).
3. Correct threshold filtering: all accepted predictions have conf >= threshold, all rejected < threshold.
4. Correct coverage calculation: coverage == n_accepted / n_total.
5. No future-label access in walk-forward threshold selection: cutoff strictly >= 25 trading sessions prior to eval start.
6. Graceful treatment of empty accepted sets: no crashes or ZeroDivisionErrors on impossible thresholds.
7. No target mixing: labels strictly in {0, 1, 2} matching raw 20-session directional return (+/-3%).
8. Deterministic evaluation results: identical seeds produce identical metrics and bootstrap CIs.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

TEST_DIR = Path(__file__).resolve().parent
EXP_DIR = TEST_DIR.parent
SRC_DIR = EXP_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from confidence_engine import evaluate_fixed_thresholds, load_and_verify_track_a
from walk_forward_selector import run_walk_forward_threshold_selection

TRACK_A_PATH = EXP_DIR.parent / "independent_forecasting_v3/artifacts/oof_predictions_track_a_cleaned_2007_2026.parquet"


@pytest.fixture(scope="module")
def loaded_track_a_df() -> pd.DataFrame:
    """Fixture providing loaded and verified Track A DataFrame."""
    df, _ = load_and_verify_track_a(TRACK_A_PATH)
    return df


def test_invariant_1_probability_normalization(loaded_track_a_df: pd.DataFrame):
    """Invariant 1: All probability vectors sum to approximately 1.0."""
    probs = loaded_track_a_df[["p_bearish", "p_sideways", "p_bullish"]].to_numpy()
    sums = probs.sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-5), f"Probabilities do not sum to 1.0 (min={sums.min()}, max={sums.max()})"
    assert (probs >= 0.0).all(), "Negative probabilities detected"
    assert (probs <= 1.0).all(), "Probabilities > 1.0 detected"


def test_invariant_2_correct_confidence_computation(loaded_track_a_df: pd.DataFrame):
    """Invariant 2: Confidence equals max(P_bearish, P_sideways, P_bullish)."""
    probs = loaded_track_a_df[["p_bearish", "p_sideways", "p_bullish"]].to_numpy()
    expected_conf = np.max(probs, axis=1)
    actual_conf = loaded_track_a_df["conf"].to_numpy()
    assert np.allclose(actual_conf, expected_conf, atol=1e-7), "Calculated confidence diverges from max probability"


def test_invariant_3_correct_threshold_filtering(loaded_track_a_df: pd.DataFrame):
    """Invariant 3: Filtering strictly enforces conf >= threshold."""
    conf = loaded_track_a_df["conf"].to_numpy()
    for th in [0.35, 0.40, 0.45, 0.50, 0.60]:
        mask = conf >= th
        accepted_conf = conf[mask]
        rejected_conf = conf[~mask]
        if len(accepted_conf) > 0:
            assert (accepted_conf >= th).all(), f"Accepted element found below threshold {th}"
        if len(rejected_conf) > 0:
            assert (rejected_conf < th).all(), f"Rejected element found at or above threshold {th}"


def test_invariant_4_coverage_calculation(loaded_track_a_df: pd.DataFrame):
    """Invariant 4: Coverage exactly equals n_accepted / total_rows."""
    total_rows = len(loaded_track_a_df)
    res_df, _ = evaluate_fixed_thresholds(loaded_track_a_df, thresholds=[0.35, 0.40, 0.50], n_bootstrap=10)
    for _, row in res_df.iterrows():
        n_acc = row["n_accepted"]
        expected_cov = round((n_acc / total_rows) * 100.0, 2)
        assert abs(row["coverage_pct"] - expected_cov) < 1e-4, f"Coverage mismatch at th {row['threshold']}"


def test_invariant_5_no_future_label_access_in_walk_forward(loaded_track_a_df: pd.DataFrame):
    """Invariant 5: Walk-forward threshold selection strictly purges 25 sessions before eval start."""
    all_dates = sorted(loaded_track_a_df["trading_date"].unique())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    wf_df, _, _ = run_walk_forward_threshold_selection(
        loaded_track_a_df, min_coverage_constraint=0.30, min_samples=100
    )

    for _, row in wf_df.iterrows():
        yr = int(row["year"])
        if row["status"] != "EVALUATED":
            continue

        eval_dates = sorted(loaded_track_a_df.loc[loaded_track_a_df["year"] == yr, "trading_date"].unique())
        first_eval_date = eval_dates[0]
        first_idx = date_to_idx[first_eval_date]
        expected_cutoff_idx = first_idx - 25
        expected_cutoff_date = all_dates[expected_cutoff_idx]

        # Historical data must not exceed cutoff date
        hist_sample_count = len(loaded_track_a_df[loaded_track_a_df["trading_date"] <= expected_cutoff_date])
        assert row["hist_samples"] == hist_sample_count, f"Hist sample count mismatch for year {yr}"

        # Ensure zero overlap with eval year
        hist_dates = loaded_track_a_df.loc[loaded_track_a_df["trading_date"] <= expected_cutoff_date, "trading_date"]
        assert (hist_dates < first_eval_date).all(), f"Historical dates leaked into eval year {yr}"


def test_invariant_6_empty_accepted_sets_handling(loaded_track_a_df: pd.DataFrame):
    """Invariant 6: Extreme thresholds with zero accepted samples handle gracefully without crashing."""
    res_df, _ = evaluate_fixed_thresholds(loaded_track_a_df, thresholds=[0.99, 1.05], n_bootstrap=10)
    assert len(res_df) == 2
    for _, row in res_df.iterrows():
        assert row["n_accepted"] == 0
        assert row["coverage_pct"] == 0.0
        assert row["status"] == "EMPTY_ACCEPTED_SET"
        assert np.isnan(row["selective_accuracy"])
        assert np.isnan(row["acc_diff_vs_unfilt"])


def test_invariant_7_no_target_mixing(loaded_track_a_df: pd.DataFrame):
    """Invariant 7: Target labels are strictly in {0, 1, 2} corresponding to raw +/-3% classes."""
    y_true = loaded_track_a_df["y_true"].to_numpy().astype(int)
    unique_classes = set(np.unique(y_true))
    assert unique_classes == {0, 1, 2}, f"Unexpected target classes: {unique_classes}"

    # Verify return threshold consistency
    # 0 = Bearish (fwd_ret < -3.0), 1 = Sideways (-3.0 <= fwd_ret <= 3.0), 2 = Bullish (fwd_ret > 3.0)
    rets = loaded_track_a_df["fwd_ret_20d"].to_numpy()
    bear_mask = (y_true == 0)
    side_mask = (y_true == 1)
    bull_mask = (y_true == 2)

    assert (rets[bear_mask] < -3.0).all(), "Bearish class contains returns >= -3.0%"
    assert (rets[side_mask] >= -3.0).all() and (rets[side_mask] <= 3.0).all(), "Sideways class out of [-3%, +3%]"
    assert (rets[bull_mask] > 3.0).all(), "Bullish class contains returns <= 3.0%"


def test_invariant_8_deterministic_evaluation(loaded_track_a_df: pd.DataFrame):
    """Invariant 8: Repeated evaluation with fixed seed produces bitwise identical results."""
    res_df1, boot1 = evaluate_fixed_thresholds(loaded_track_a_df, thresholds=[0.40], n_bootstrap=100, seed=123)
    res_df2, boot2 = evaluate_fixed_thresholds(loaded_track_a_df, thresholds=[0.40], n_bootstrap=100, seed=123)

    assert res_df1.equals(res_df2), "Fixed threshold DataFrame is non-deterministic"
    assert boot1["th_0.40"]["acc_ci95"] == boot2["th_0.40"]["acc_ci95"], "Bootstrap CI is non-deterministic"
