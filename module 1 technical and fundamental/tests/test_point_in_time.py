"""Unit tests for Point-in-Time Financial Alignment (Module 1)."""
from __future__ import annotations

import unittest
import pandas as pd
try:
    from ..features.point_in_time_alignment import PointInTimeAligner
except (ImportError, ValueError):
    from features.point_in_time_alignment import PointInTimeAligner


class TestPointInTimeAlignment(unittest.TestCase):
    def setUp(self):
        self.aligner = PointInTimeAligner()
        # Mock financial statements
        self.mock_statements = pd.DataFrame([
            {
                "symbol": "TEST",
                "period_end": "2025-12-31",
                "published_at": "2026-02-15 14:00:00+05:00",
                "revenue": 100000000.0,
                "net_profit": 20000000.0,
                "operating_profit": 25000000.0,
                "total_assets": 500000000.0,
                "total_equity": 300000000.0,
                "total_debt": 100000000.0,
                "shares_outstanding": 10000000.0,
                "eps": 2.0,
                "period_type": "quarterly"
            },
            {
                "symbol": "TEST",
                "period_end": "2026-03-31",
                "published_at": "2026-05-10 13:30:00+05:00",
                "revenue": 120000000.0,
                "net_profit": 25000000.0,
                "operating_profit": 30000000.0,
                "total_assets": 550000000.0,
                "total_equity": 325000000.0,
                "total_debt": 90000000.0,
                "shares_outstanding": 10000000.0,
                "eps": 2.5,
                "period_type": "quarterly"
            }
        ])

    def test_strict_publication_timestamp_gating(self):
        """Verify that a statement published at 13:30 is not visible at 11:00 AM on the same day."""
        # 1. Prediction at 11:00 AM on May 10, 2026
        pred_time_before = pd.to_datetime("2026-05-10 11:00:00+05:00")
        feats_before, _ = self.aligner.align_fundamentals_to_timestamp(
            "TEST", pred_time_before, current_price=50.0, df_statements=self.mock_statements
        )
        # Should only have seen the 2025-12-31 statement (eps=2.0 -> P/E = 50 / (2.0*4) = 6.25)
        # Notice P/E is based on TTM or annualized.
        expected_days = (pred_time_before.date() - pd.to_datetime("2026-02-15").date()).days
        self.assertEqual(feats_before["days_since_statement_filing"], expected_days)

        # 2. Prediction at 16:00 PM on May 10, 2026
        pred_time_after = pd.to_datetime("2026-05-10 16:00:00+05:00")
        feats_after, _ = self.aligner.align_fundamentals_to_timestamp(
            "TEST", pred_time_after, current_price=50.0, df_statements=self.mock_statements
        )
        # Should now see the May 10 13:30 statement!
        self.assertEqual(feats_after["days_since_statement_filing"], 0)


if __name__ == "__main__":
    unittest.main()
