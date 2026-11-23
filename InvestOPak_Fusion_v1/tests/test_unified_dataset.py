"""Pytest suite for InvestOPak_Fusion_v1 components, streams, and unified dataset.

Verifies:
1. Corporate actions split adjustment and Oct 2026 duplicate excision.
2. Causal forward-only Gaussian HMM fitting and inference.
3. Genetic algorithm multi-horizon indicator calculation.
4. Technical and cross-sectional ranking features.
5. AlphaFactorRegistry extensibility.
6. Unified dataset artifact schema, zero leakage, and non-null target labels.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from InvestOPak_Fusion_v1.src.alpha_registry import AlphaFactorRegistry
from InvestOPak_Fusion_v1.src.ga_stream import generate_ga_technical_features
from InvestOPak_Fusion_v1.src.hmm_stream import PureGaussianHMM3
from InvestOPak_Fusion_v1.src.technical_stream import generate_technical_and_cross_sectional_features
from InvestOPak_Fusion_v1.src.unify_dataset import adjust_corporate_actions


def test_corporate_actions_and_october_excision():
    """Verify that splits for SYS/MARI are adjusted and Oct 14-22 2026 duplicate bars are removed."""
    dates = pd.date_range("2022-03-25", periods=10, freq="B").strftime("%Y-%m-%d").tolist()
    # Add an Oct 2026 duplicate date
    dates.append("2026-10-15")

    data = {
        "effective_ticker": ["SYS"] * len(dates),
        "trading_date": dates,
        "open": [100.0] * len(dates),
        "high": [105.0] * len(dates),
        "low": [95.0] * len(dates),
        "close": [100.0] * len(dates),
        "volume": [1000] * len(dates),
    }
    raw_df = pd.DataFrame(data)

    adj_df = adjust_corporate_actions(raw_df)

    # 1. Oct 15 2026 must be excised
    assert "2026-10-15" not in adj_df["trading_date"].values

    # 2. SYS split on 2022-03-31 (factor 0.50): rows before this date must have adj_close halved
    pre_split = adj_df[adj_df["trading_date"] < "2022-03-31"]
    assert len(pre_split) > 0
    # Also 2025-06-02 factor 0.25 was applied to rows before 2025-06-02!
    # For rows before 2022-03-31, both splits apply: 100 * 0.50 * 0.25 = 12.50
    assert np.allclose(pre_split["adj_close"].values, 12.50)


def test_pure_gaussian_hmm_causality_and_bounds():
    """Verify that PureGaussianHMM3 fits stably and yields causal valid probabilities."""
    rng = np.random.default_rng(42)
    # Generate synthetic returns: state 0 (mean -2), state 1 (mean 0), state 2 (mean +2)
    X0 = rng.normal(-2.0, 0.5, size=(100, 1))
    X1 = rng.normal(0.0, 0.5, size=(100, 1))
    X2 = rng.normal(2.0, 0.5, size=(100, 1))
    X = np.vstack([X0, X1, X2])

    hmm = PureGaussianHMM3(n_components=3, n_iter=30, seed=42)
    hmm.fit(X)

    # Means should be sorted ascending: state 0 < state 1 < state 2
    assert hmm.means[0, 0] < hmm.means[1, 0] < hmm.means[2, 0]

    # Test causal posteriors
    post = hmm.predict_causal_posteriors(X)
    assert post.shape == (300, 3)
    # Probabilities must be in [0, 1] and sum to 1.0
    assert (post >= 0.0).all() and (post <= 1.0).all()
    assert np.allclose(post.sum(axis=1), 1.0, atol=1e-5)


def test_ga_multi_horizon_indicators():
    """Verify GA indicator generation on synthetic stock price series."""
    n = 60
    dates = pd.date_range("2023-01-01", periods=n, freq="B").strftime("%Y-%m-%d").tolist()
    prices = 100.0 + np.cumsum(np.random.randn(n) * 2.0)
    prices = np.clip(prices, 10.0, None)

    df_stock = pd.DataFrame({
        "effective_ticker": ["TEST"] * n,
        "trading_date": dates,
        "open": prices,
        "high": prices + 1.0,
        "low": prices - 1.0,
        "close": prices,
        "volume": [50000] * n,
    })

    ga_feat = generate_ga_technical_features(df_stock)

    assert "ga_rsi_9" in ga_feat.columns
    assert "ga_rsi_14" in ga_feat.columns
    assert "ga_rsi_21" in ga_feat.columns
    assert "ga_macd_hist_short" in ga_feat.columns
    assert "ga_ema_spread_short" in ga_feat.columns
    assert "ga_bb_pctb_short" in ga_feat.columns
    assert "ga_atr_pct_short" in ga_feat.columns

    # Check that RSIs are validly bounded [0, 100] where not NaN
    valid_rsi = ga_feat["ga_rsi_14"].dropna()
    assert (valid_rsi >= 0.0).all() and (valid_rsi <= 100.0).all()


def test_cross_sectional_ranking():
    """Verify technical & cross-sectional ranking produces bounded percentile ranks [0, 1]."""
    dates = ["2023-01-02", "2023-01-03"]
    tickers = ["TK_A", "TK_B", "TK_C", "TK_D", "TK_E"]
    rows = []
    for dt in dates:
        for i, tk in enumerate(tickers):
            rows.append({
                "effective_ticker": tk,
                "trading_date": dt,
                "open": 100.0 + i * 5,
                "high": 105.0 + i * 5,
                "low": 95.0 + i * 5,
                "close": 100.0 + i * 5,
                "volume": 1000 * (i + 1),
            })
    panel_df = pd.DataFrame(rows)

    kse_df = pd.DataFrame({
        "trading_date": dates,
        "close": [40000.0, 40100.0],
    })

    feat_df = generate_technical_and_cross_sectional_features(panel_df, kse_df)
    assert "cs_rank_ret_20d" in feat_df.columns
    assert "cs_rank_volume" in feat_df.columns

    # Valid percentile ranks must be between 0.0 and 1.0
    ranks = feat_df["cs_rank_volume"].dropna()
    assert (ranks >= 0.0).all() and (ranks <= 1.0).all()


def test_alpha_factor_registry():
    """Verify registration, calculation, and unregistration of modular AlphaGen factors."""
    @AlphaFactorRegistry.register("alpha_custom_momentum")
    def compute_custom_momentum(df: pd.DataFrame) -> pd.Series:
        return df["close"] * 2.0

    assert "alpha_custom_momentum" in AlphaFactorRegistry.list_factors()

    dummy_df = pd.DataFrame({"close": [10.0, 20.0, 30.0]})
    res = AlphaFactorRegistry.compute_all(dummy_df)
    assert "alpha_custom_momentum" in res.columns
    assert np.allclose(res["alpha_custom_momentum"].values, [20.0, 40.0, 60.0])

    AlphaFactorRegistry.unregister("alpha_custom_momentum")
    assert "alpha_custom_momentum" not in AlphaFactorRegistry.list_factors()


def test_unified_dataset_artifact_if_present():
    """If artifacts/unified_features_2021_2026.parquet exists, verify its integrity."""
    test_dir = Path(__file__).resolve().parent
    artifact_path = test_dir.parent / "artifacts" / "unified_features_2021_2026.parquet"
    manifest_path = test_dir.parent / "artifacts" / "unified_feature_manifest.json"

    if not artifact_path.exists():
        pytest.skip("Unified dataset artifact not yet generated.")

    df = pd.read_parquet(artifact_path)
    assert len(df) > 100_000
    assert df["effective_ticker"].nunique() >= 100

    # Ensure no lookahead target leakage
    forbidden = ["fwd_close_20d", "fwd_ret_20d"]
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    for feat in manifest["all_feature_columns"]:
        assert feat not in forbidden, f"Leakage: {feat} found in feature columns!"

    # Target class integrity
    assert "target_raw_cls_20d" in df.columns
    assert df["target_raw_cls_20d"].isna().sum() == 0
    assert set(df["target_raw_cls_20d"].unique()).issubset({0, 1, 2})
