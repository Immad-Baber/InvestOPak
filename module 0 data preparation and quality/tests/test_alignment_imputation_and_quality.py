"""Tests for strict point-in-time alignment, training-only imputation, and quality gates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alignment.point_in_time import TrainingOnlyImputer, assert_zero_pit_leakage, point_in_time_asof_join
from quality.quality_metrics import evaluate_dataset_quality


def test_point_in_time_asof_join_strictly_blocks_future_fundamentals():
    # Base trading days for OGDC
    base = pd.DataFrame([
        {"canonical_ticker": "OGDC", "trading_date": "2025-07-01", "prediction_timestamp": "2025-07-01T15:30:00+05:00"},
        {"canonical_ticker": "OGDC", "trading_date": "2025-09-24", "prediction_timestamp": "2025-09-24T15:30:00+05:00"},
        {"canonical_ticker": "OGDC", "trading_date": "2025-09-25", "prediction_timestamp": "2025-09-25T15:30:00+05:00"},
        {"canonical_ticker": "OGDC", "trading_date": "2025-10-01", "prediction_timestamp": "2025-10-01T15:30:00+05:00"},
    ])
    # FY25 statement ended 2025-06-30, but was PUBLISHED on 2025-09-25!
    fund = pd.DataFrame([
        {"canonical_ticker": "OGDC", "available_from_timestamp": "2025-09-25T15:30:00+05:00", "eps": 46.5},
        # Unverified statement with missing timestamp MUST be excluded!
        {"canonical_ticker": "OGDC", "available_from_timestamp": None, "eps": 999.0},
    ])

    aligned = point_in_time_asof_join(
        base_df=base,
        feature_df=fund,
        entity_col="canonical_ticker",
        prediction_ts_col="prediction_timestamp",
        feature_avail_ts_col="available_from_timestamp",
        feature_value_cols=["eps"],
        prefix="fund_",
    )

    # On 2025-07-01 (day after period_end) and 2025-09-24 (day before publication): EPS MUST be NaN!
    assert pd.isna(aligned.loc[0, "fund_eps"])
    assert pd.isna(aligned.loc[1, "fund_eps"])
    # On 2025-09-25 (publication day) and 2025-10-01: EPS becomes available!
    assert aligned.loc[2, "fund_eps"] == 46.5
    assert aligned.loc[3, "fund_eps"] == 46.5

    audit = assert_zero_pit_leakage(aligned, "prediction_timestamp", ["fund_available_from_timestamp"])
    assert audit["passed"] is True


def test_training_only_imputer_never_leaks_test_statistics():
    train = pd.DataFrame({"eps": [10.0, 20.0, 30.0, np.nan]})   # train median = 20.0
    test = pd.DataFrame({"eps": [1000.0, 2000.0, np.nan]})      # test median would be 1500.0!

    imp = TrainingOnlyImputer(strategy="median", add_missing_indicators=True).fit(train, ["eps"])
    test_t = imp.transform(test)
    # Missing value in test MUST receive train median (20.0), NOT test statistics!
    assert test_t.loc[2, "eps"] == 20.0
    assert test_t.loc[2, "eps_was_missing"] == 1
    assert test_t.loc[0, "eps_was_missing"] == 0


def test_quality_gate_forces_fail_on_critical_failure_despite_high_score():
    sc = evaluate_dataset_quality(
        dataset_name="synthetic_leaked",
        completeness=0.99, validity=0.99, uniqueness=0.99,
        consistency=0.99, timeliness=0.99, referential_integrity=0.99, pit_eligibility=0.99,
        critical_failures=["Future-data leakage detected on 1 row"],
    )
    assert sc.composite_score_0_100 == 99.0
    assert sc.gate_status == "FAIL"
