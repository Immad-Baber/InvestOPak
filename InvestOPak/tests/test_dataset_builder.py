"""Unit tests for Unified Feature Dataset Builder (Step 3).

Validates zero lookahead bias in point-in-time forward-filling, target generation,
feature taxonomy for Experiments A, B, and C, and the Purged Walk-Forward Splitter.
"""
import numpy as np
import pandas as pd
import pytest

from backend.dataset_builder import (
    TECHNICAL_FEATURE_COLS,
    FUNDAMENTAL_FEATURE_COLS,
    COMBINED_FEATURE_COLS,
    PurgedWalkForwardSplitter,
    build_stock_dataset,
    build_universe_dataset,
    get_experiment_data,
    get_feature_subsets,
    validate_dataset_integrity,
)


@pytest.fixture(scope="module")
def ogdc_dataset():
    """Load OGDC unified dataset once for module tests."""
    return build_stock_dataset("OGDC", horizon=20, threshold=3.0)


def test_build_stock_dataset_shapes_and_columns(ogdc_dataset):
    df = ogdc_dataset
    assert not df.empty
    assert len(df) > 500
    assert df.index.name == "date"

    # All defined feature columns must be present
    for col in TECHNICAL_FEATURE_COLS:
        assert col in df.columns, f"Missing technical feature: {col}"

    for col in FUNDAMENTAL_FEATURE_COLS:
        assert col in df.columns, f"Missing fundamental feature: {col}"

    # Targets must be present
    for target in ["target_return", "target_direction", "target_direction_code"]:
        assert target in df.columns, f"Missing target column: {target}"

    assert "symbol" in df.columns and (df["symbol"] == "OGDC").all()
    assert "sector" in df.columns


def test_zero_lookahead_audit(ogdc_dataset):
    """Verify that every matched financial report has published_at <= trading bar date."""
    df = ogdc_dataset
    matched = df["fund_pub_date"].notna()
    bar_dates = pd.to_datetime(df.index[matched])
    pub_dates = pd.to_datetime(df["fund_pub_date"][matched])

    # No publication date can be in the future relative to the trading session
    assert (pub_dates <= bar_dates).all(), "CRITICAL: Look-ahead bias detected in fundamental alignment!"


def test_target_generation_logic(ogdc_dataset):
    """Verify mathematical calculation of forward return and 3-class direction."""
    df = ogdc_dataset
    H = 20
    thresh = 3.0

    # Spot check several non-boundary rows
    sample_indices = [10, 50, 100, 200]
    for idx in sample_indices:
        current_close = df["close"].iloc[idx]
        future_close = df["close"].iloc[idx + H]
        expected_ret = ((future_close - current_close) / current_close) * 100.0

        actual_ret = df["target_return"].iloc[idx]
        assert np.isclose(actual_ret, expected_ret, atol=1e-4)

        actual_dir = df["target_direction"].iloc[idx]
        if expected_ret > thresh:
            assert actual_dir == "Bullish"
            assert df["target_direction_code"].iloc[idx] == 2
        elif expected_ret < -thresh:
            assert actual_dir == "Bearish"
            assert df["target_direction_code"].iloc[idx] == 0
        else:
            assert actual_dir == "Sideways"
            assert df["target_direction_code"].iloc[idx] == 1

    # Exactly the final H rows must have target_return as NaN (unlabeled inference rows)
    assert df["target_return"].iloc[-H:].isna().all()
    assert df["target_return"].iloc[:-H].notna().all()


def test_experiment_data_extraction(ogdc_dataset):
    """Verify feature sets for Experiment A, B, and C."""
    # Experiment A: Technical Only
    X_a, y_ret_a, y_dir_a, feats_a = get_experiment_data(ogdc_dataset, experiment="A")
    assert len(feats_a) == len(TECHNICAL_FEATURE_COLS)
    assert X_a.shape[1] == len(feats_a)
    assert len(y_ret_a) == len(X_a)
    assert not y_ret_a.isna().any()

    # Experiment B: Fundamental Only
    X_b, y_ret_b, y_dir_b, feats_b = get_experiment_data(ogdc_dataset, experiment="B")
    assert len(feats_b) == len(FUNDAMENTAL_FEATURE_COLS)
    assert X_b.shape[1] == len(feats_b)
    assert len(y_ret_b) == len(X_b)

    # Experiment C: Combined
    X_c, y_ret_c, y_dir_c, feats_c = get_experiment_data(ogdc_dataset, experiment="C")
    assert len(feats_c) == len(COMBINED_FEATURE_COLS)
    assert X_c.shape[1] == len(feats_c)
    assert len(y_ret_c) == len(X_c)
    assert set(y_dir_c.unique()).issubset({0, 1, 2})


def test_purged_walk_forward_splitter(ogdc_dataset):
    """Verify purging of overlapping forward target windows and embargo enforcement."""
    H = 20
    embargo_pct = 0.01
    splitter = PurgedWalkForwardSplitter(n_splits=3, horizon=H, embargo_pct=embargo_pct)
    splits = list(splitter.split(ogdc_dataset))

    assert len(splits) == 3
    expected_embargo = max(0, int(len(ogdc_dataset) * embargo_pct))

    for fold, (train_idx, test_idx) in enumerate(splits):
        assert len(train_idx) > 0
        assert len(test_idx) > 0

        # Purging check: train_idx[-1] + horizon <= test_idx[0]
        max_train = train_idx[-1]
        min_test = test_idx[0]
        gap = min_test - max_train
        assert gap >= (H + 1), f"Fold {fold}: Gap {gap} < {H+1}; overlapping target leakage!"

        # Boundaries check
        assert 0 <= train_idx[0] and max_train < len(ogdc_dataset)
        assert 0 <= min_test and test_idx[-1] < len(ogdc_dataset)

        # Embargo enforcement between consecutive test folds
        if fold > 0:
            prev_test_end = splits[fold - 1][1][-1]
            embargo_gap = min_test - (prev_test_end + 1)
            assert embargo_gap == expected_embargo, (
                f"Fold {fold}: Embargo gap {embargo_gap} != expected {expected_embargo}"
            )


def test_build_universe_dataset():
    """Verify multi-stock universe panel construction."""
    symbols = ["OGDC", "SYS"]
    df_uni = build_universe_dataset(symbols, horizon=20)

    assert not df_uni.empty
    assert set(df_uni["symbol"].unique()) == set(symbols)

    report = validate_dataset_integrity(df_uni)
    assert not report["lookahead_leakage_detected"]
    assert report["leakage_row_count"] == 0
    assert report["unlabeled_inference_rows"] == 40  # 20 per stock
    assert len(report["class_distribution_counts"]) == 3

