"""Unit tests for Technical Indicator Feature Extractor (Module 1)."""
from __future__ import annotations

import unittest
import numpy as np
import pandas as pd
try:
    from ..features.technical_features import TechnicalFeatureExtractor
except (ImportError, ValueError):
    from features.technical_features import TechnicalFeatureExtractor


class TestTechnicalFeatures(unittest.TestCase):
    def setUp(self):
        self.extractor = TechnicalFeatureExtractor()
        # Generate synthetic trending price series (100 days)
        dates = pd.date_range("2026-01-01", periods=100, freq="B")
        base_price = 100.0 + np.cumsum(np.random.normal(0.5, 1.0, 100))
        self.df_ohlcv = pd.DataFrame({
            "open": base_price - 0.2,
            "high": base_price + 1.0,
            "low": base_price - 1.0,
            "close": base_price,
            "volume": np.random.randint(100000, 500000, 100)
        }, index=dates)

    def test_indicator_computation(self):
        """Verify all technical indicators are computed and non-null on clean series."""
        df_feats = self.extractor.compute_features(self.df_ohlcv)
        for col in self.extractor.feature_columns:
            self.assertIn(col, df_feats.columns)
            self.assertFalse(df_feats[col].isna().all(), f"Feature {col} is all NaN")

    def test_independent_technical_score(self):
        """Verify technical score is bounded [0, 100]."""
        score_data = self.extractor.compute_independent_score(self.df_ohlcv)
        self.assertIn("technical_score", score_data)
        self.assertTrue(0.0 <= score_data["technical_score"] <= 100.0)
        self.assertIn(score_data["stance"], ["STRONG BUY", "BUY", "NEUTRAL", "SELL", "STRONG SELL", "BULLISH", "BEARISH"])


if __name__ == "__main__":
    unittest.main()
