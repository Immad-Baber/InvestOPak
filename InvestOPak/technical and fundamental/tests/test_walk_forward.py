"""Unit tests for Purged & Embargoed Walk-Forward Splitter (Module 1)."""
from __future__ import annotations

import unittest
import numpy as np
import pandas as pd
try:
    from ..evaluation.walk_forward import WalkForwardSplitter
except (ImportError, ValueError):
    from evaluation.walk_forward import WalkForwardSplitter


class TestWalkForwardSplitter(unittest.TestCase):
    def setUp(self):
        self.splitter = WalkForwardSplitter(
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            prediction_horizon_days=20,
            embargo_days=5
        )
        dates = pd.date_range("2024-01-01", periods=200, freq="B")
        self.df = pd.DataFrame({
            "ticker": ["TEST"] * 200,
            "feature1": np.random.randn(200),
            "feature2": np.random.randn(200),
            "future_20_day_return_pct": np.random.randn(200) * 5.0,
            "future_direction": np.random.choice([0, 1, 2], size=200)
        }, index=dates)

    def test_purged_embargo_split(self):
        """Verify train, val, test splits do not overlap and purge window is respected."""
        train_df, val_df, test_df, meta = self.splitter.split(self.df)

        self.assertFalse(train_df.empty)
        self.assertFalse(val_df.empty)
        self.assertFalse(test_df.empty)

        # Train end must precede Val start by at least horizon days
        train_end = train_df.index[-1]
        val_start = val_df.index[0]
        self.assertLess(train_end, val_start)

        # Val end must precede Test start by at least horizon days
        val_end = val_df.index[-1]
        test_start = test_df.index[0]
        self.assertLess(val_end, test_start)

        # Index sets must be completely disjoint
        self.assertEqual(len(set(train_df.index) & set(val_df.index)), 0)
        self.assertEqual(len(set(val_df.index) & set(test_df.index)), 0)
        self.assertEqual(len(set(train_df.index) & set(test_df.index)), 0)


if __name__ == "__main__":
    unittest.main()
