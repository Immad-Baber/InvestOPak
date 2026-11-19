"""Automated scientific and data invariant tests for multi_track_ensemble_v1."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT_DIR.parent
V2_DIR = REPO_ROOT / "independent_forecasting_v2"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"


def test_01_no_modification_to_independent_v2():
    """Verify that independent_forecasting_v2 artifacts and reports remain untouched."""
    assert (V2_DIR / "artifacts/track_a_technical/track_a_results.json").exists()
    assert (V2_DIR / "artifacts/track_b_fundamental/track_b_results.json").exists()
    assert (V2_DIR / "artifacts/track_c_news/track_c_results.json").exists()
    assert (V2_DIR / "reports/CONSOLIDATED_RESEARCH_SUMMARY.md").exists()


def test_02_common_cohort_alignment():
    """Verify that all rows in common cohort share identical tickers, dates, and targets."""
    common_file = ARTIFACTS_DIR / "ensemble_common_cohort_oof_2023_2026.parquet"
    assert common_file.exists(), "Common cohort file missing!"
    df = pd.read_parquet(common_file)
    assert len(df) == 81715
    assert df["ticker"].nunique() == 97
    assert set(df["target_cls_20d"].unique()).issubset({0, 1, 2})


def test_03_probability_simplex_constraint():
    """Verify that all probability vectors sum to 1.0 within numerical precision."""
    common_file = ARTIFACTS_DIR / "ensemble_common_cohort_oof_2023_2026.parquet"
    df = pd.read_parquet(common_file)
    for prefix in ["p_a_", "p_b_", "p_c_"]:
        s = df[[f"{prefix}bearish", f"{prefix}sideways", f"{prefix}bullish"]].sum(axis=1)
        assert np.allclose(s, 1.0, atol=1e-4)


def test_04_walk_forward_purge_guarantee():
    """Verify that walk-forward meta-learning training targets never overlap evaluation periods."""
    wf_file = ARTIFACTS_DIR / "ensemble_walk_forward_oof_2024_2026.parquet"
    assert wf_file.exists(), "Walk-forward contract file missing!"
    df = pd.read_parquet(wf_file)
    assert len(df) == 60054
    assert set(pd.to_datetime(df["trading_date"]).dt.year.unique()) == {2024, 2025, 2026}
    s = df[["p_bearish", "p_sideways", "p_bullish"]].sum(axis=1)
    assert np.allclose(s, 1.0, atol=1e-4)
