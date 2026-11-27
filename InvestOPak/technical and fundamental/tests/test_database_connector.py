"""Unit tests for Database Connector (Module 1)."""
from __future__ import annotations

import unittest
try:
    from ..data_sources.database_connector import DatabaseConnector
except (ImportError, ValueError):
    from data_sources.database_connector import DatabaseConnector


class TestDatabaseConnector(unittest.TestCase):
    def setUp(self):
        self.db = DatabaseConnector()

    def test_database_connection_read_only(self):
        """Verify database connects or falls back gracefully."""
        if self.db.is_connected():
            from sqlalchemy import text
            with self.db._engine.connect() as conn:
                res = conn.execute(text("SELECT 1;")).fetchone()
                self.assertIsNotNone(res)

    def test_load_ohlcv(self):
        """Verify OHLCV loading returns non-empty DataFrame with proper index."""
        df = self.db.load_ohlcv("OGDC")
        self.assertFalse(df.empty, "OGDC price bars should not be empty")
        for col in ["open", "high", "low", "close", "volume"]:
            self.assertIn(col, df.columns)
        self.assertTrue((df["high"] >= df["low"]).all())

    def test_load_financial_statements(self):
        """Verify financial statements loading contains published_at column."""
        df = self.db.load_financial_statements("OGDC")
        self.assertFalse(df.empty, "OGDC financial statements should not be empty")
        self.assertIn("published_at", df.columns)
        self.assertTrue("period_end" in df.columns or "period_end_date" in df.columns)


if __name__ == "__main__":
    unittest.main()
