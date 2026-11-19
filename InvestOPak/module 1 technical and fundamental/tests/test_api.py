"""Integration tests for FastAPI Router (Module 1)."""
from __future__ import annotations

import unittest
from fastapi import FastAPI
from fastapi.testclient import TestClient

try:
    from ..api.router import router
except (ImportError, ValueError):
    from api.router import router


class TestModule1API(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(router)
        self.client = TestClient(self.app)

    def test_health_endpoint(self):
        """Verify health check endpoint returns 200."""
        response = self.client.get("/api/module1/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertIn("timezone", data)

    def test_predict_inactive_ticker(self):
        """Verify handling of nonexistent ticker."""
        response = self.client.get("/api/module1/predict/NONEXISTENT_STOCK")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "inactive")


if __name__ == "__main__":
    unittest.main()
