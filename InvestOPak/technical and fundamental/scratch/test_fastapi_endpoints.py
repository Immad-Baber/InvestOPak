"""Test FastAPI endpoints for both legacy engine and Module 1 engine."""
import sys
from pathlib import Path
from fastapi.testclient import TestClient

backend_dir = Path(__file__).resolve().parent.parent.parent / "backend"
sys.path.insert(0, str(backend_dir.parent))

from backend.main import app
from backend import config

def test_endpoints():
    client = TestClient(app)
    tickers = ["OGDC", "DOL", "SYS", "UCAPM"]

    print("=" * 70)
    print("TEST 1: DEFAULT CONFIGURATION (USE_MODULE1_PREDICTIONS = False -> Legacy Engine)")
    print("=" * 70)
    config.USE_MODULE1_PREDICTIONS = False

    for sym in tickers:
        resp = client.get(f"/api/ml/explain/{sym}")
        if resp.status_code == 200:
            d = resp.json()
            fc = d.get("forecast", {})
            print(f"[{sym}] HTTP 200 | Direction: {fc.get('direction')} | Conf: {fc.get('confidence_pct')}% | ExpRet: {fc.get('expected_return_pct')}% | Pillar: {d.get('narrative', {}).get('primary_pillar')}")
        else:
            print(f"[{sym}] HTTP {resp.status_code} | Error: {resp.text}")

    print("\n" + "=" * 70)
    print("TEST 2: MODULE 1 ACTIVATED (USE_MODULE1_PREDICTIONS = True -> Module 1 Engine)")
    print("=" * 70)
    config.USE_MODULE1_PREDICTIONS = True

    for sym in tickers:
        resp = client.get(f"/api/ml/explain/{sym}")
        if resp.status_code == 200:
            d = resp.json()
            fc = d.get("forecast", {})
            mode = d.get("model_mode")
            badge = d.get("mode_badge")
            has_fund = d.get("has_authentic_fundamentals")
            stmts = d.get("statements_on_file")
            print(f"[{sym}] HTTP 200 | Mode: {mode} ({badge}) | Fund Active: {has_fund} (Stmts: {stmts}) | Dir: {fc.get('direction')} ({fc.get('confidence_pct')}%) | ExpRet: {fc.get('expected_return_pct'):+.2f}%")
        else:
            print(f"[{sym}] HTTP {resp.status_code} | Error: {resp.text}")

    # Revert to False
    config.USE_MODULE1_PREDICTIONS = False
    print("\n[VERIFICATION] Successfully reverted config.USE_MODULE1_PREDICTIONS to False.")

if __name__ == "__main__":
    test_endpoints()
