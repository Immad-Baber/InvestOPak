"""Unit tests for py-psx Connector (Module 1)."""
from __future__ import annotations

import unittest
try:
    from ..data_sources.pypsx_connector import PyPSXConnector
except (ImportError, ValueError):
    from data_sources.pypsx_connector import PyPSXConnector


class TestPyPSXConnector(unittest.TestCase):
    def setUp(self):
        self.connector = PyPSXConnector()

    def test_capabilities_reported(self):
        """Verify connector documents exact API capabilities."""
        caps = self.connector.get_capabilities()
        self.assertIn("has_financial_statements", caps)
        self.assertFalse(caps["has_financial_statements"])  # py-psx does not provide quarterly statements

    def test_quote_fallback(self):
        """Verify connector returns dict or None without crashing on any ticker."""
        res = self.connector.get_latest_quote("OGDC")
        self.assertTrue(res is None or isinstance(res, dict))


if __name__ == "__main__":
    unittest.main()
