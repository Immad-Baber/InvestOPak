"""Test staging configuration and website compatibility for OGDC, DOL, SYS, and UCAPM."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))
backend_root = module_root.parent / "backend"
sys.path.insert(0, str(backend_root))

from api.integration_adapter import Module1IntegrationService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def test_staging():
    print("Initializing staging service with V3 Technical-Only model (staging_v3_technical_only=True)...")
    service = Module1IntegrationService(staging_v3_technical_only=True)

    test_tickers = ["OGDC", "DOL", "SYS", "UCAPM"]
    results = {}

    for sym in test_tickers:
        print(f"\n--- Testing Endpoint for {sym} ---")
        try:
            res = service.explain_stock(sym)
            results[sym] = {
                "status": "SUCCESS",
                "model_mode": res["model_mode"],
                "mode_badge": res["mode_badge"],
                "predicted_direction": res["forecast"]["direction"],
                "expected_return_pct": res["forecast"]["expected_return_pct"],
                "confidence_pct": res["forecast"]["confidence_pct"],
                "leading_driver": res["narrative"]["primary_pillar"],
                "catalysts_count": len(res["top_positive_drivers"]),
                "headwinds_count": len(res["top_negative_drivers"]),
                "waterfall_steps_count": len(res["waterfall_plot_data"]),
                "has_fundamental_impact": any(
                    c["category"] in ["Valuation", "Solvency", "Profitability"]
                    for c in res["top_positive_drivers"] + res["top_negative_drivers"]
                ),
                "fundamental_categories_zeroed": all(
                    c["net_impact_pct"] == 0.0 and c["weight_pct"] == 0.0
                    for c in res["factor_category_breakdown"]
                    if c["category"] in ["Valuation", "Profitability", "Solvency"]
                )
            }
            print(f"[{sym}] SUCCESS: Mode='{res['model_mode']}' | Direction={res['forecast']['direction']} | Return={res['forecast']['expected_return_pct']:.2f}% | Conf={res['forecast']['confidence_pct']:.1f}%")
            print(f"Leading Driver: {res['narrative']['primary_pillar']} | Summary: {res['narrative']['executive_summary'][:80]}...")
            print(f"Fundamental Categories Zeroed: {results[sym]['fundamental_categories_zeroed']}")
        except Exception as e:
            results[sym] = {"status": "ERROR", "error": str(e)}
            print(f"[{sym}] ERROR: {e}")

    out_json = module_root / "reports" / "staging_compatibility_test.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved staging compatibility test results to {out_json}")

if __name__ == "__main__":
    test_staging()
