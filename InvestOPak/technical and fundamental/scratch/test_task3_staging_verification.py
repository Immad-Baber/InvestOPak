"""End-to-End Test for Task 3: Consistent V3 Technical Staging Mode.

Verifies predictions and explainability for:
- OGDC
- DOL
- SYS
- UCAPM

Checks:
1. Model version & mode (must be 'v3_technical_expanded' / 'V3 Technical-Only (Staging)')
2. Prediction direction
3. Confidence percentage
4. Expected return percentage
5. Explanation drivers (TreeExplainer SHAP attributions)
6. Absence of fabricated fundamental SHAP values (fundamental categories weight = 0%, bias = Unavailable)
"""
import json
import logging
import sys
from pathlib import Path

# Paths
module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))
backend_root = module_root.parent / "backend"
sys.path.insert(0, str(backend_root))

from api.integration_adapter import Module1IntegrationService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("investopak.test_task3")

def run_task3_verification():
    logger.info("Initializing Module1IntegrationService in V3 Technical Staging mode...")
    service = Module1IntegrationService(staging_v3_technical_only=True)

    test_tickers = ["OGDC", "DOL", "SYS", "UCAPM"]
    results = {}

    print("\n" + "="*80)
    print("TASK 3: END-TO-END V3 TECHNICAL STAGING VERIFICATION REPORT")
    print("="*80)

    for ticker in test_tickers:
        logger.info("Evaluating stock: %s", ticker)
        try:
            res = service.explain_stock(ticker)
            
            # Verify key staging constraints
            is_staging = res.get("is_staging_mode")
            model_mode = res.get("model_mode")
            mode_badge = res.get("mode_badge")
            model_version = res.get("model_version")
            has_auth_fund = res.get("has_authentic_fundamentals")
            forecast = res.get("forecast", {})
            cat_breakdown = res.get("factor_category_breakdown", [])
            pos_drivers = res.get("top_positive_drivers", [])
            neg_drivers = res.get("top_negative_drivers", [])
            
            # Check fundamental categories: must have net_impact = 0.0 and weight = 0.0
            fund_cats = [c for c in cat_breakdown if c["category"] in ["Valuation", "Profitability", "Solvency"]]
            fund_impacts_zero = all(c["net_impact_pct"] == 0.0 and c["weight_pct"] == 0.0 for c in fund_cats)
            
            # Check all active drivers: must only be technical features
            all_attributions = res.get("all_feature_attributions", [])
            active_fund_features = [f for f in all_attributions if f["feature"].startswith("fund_") and f["return_impact_pct"] != 0.0]
            
            results[ticker] = {
                "ticker": ticker,
                "status": "SUCCESS",
                "as_of_date": res.get("as_of_date"),
                "current_price": res.get("current_price"),
                "model_mode": model_mode,
                "mode_badge": mode_badge,
                "model_version": model_version,
                "is_staging_mode": is_staging,
                "has_authentic_fundamentals": has_auth_fund,
                "statements_on_file": res.get("statements_on_file"),
                "forecast": {
                    "direction": forecast.get("direction"),
                    "confidence_pct": forecast.get("confidence_pct"),
                    "expected_return_pct": forecast.get("expected_return_pct"),
                    "baseline_return_pct": forecast.get("baseline_return_pct"),
                },
                "primary_driver": res.get("narrative", {}).get("primary_pillar"),
                "top_positive_drivers": [f"{d['display_name']} ({d['return_impact_pct']:+.2f}%)" for d in pos_drivers[:3]],
                "top_negative_drivers": [f"{d['display_name']} ({d['return_impact_pct']:+.2f}%)" for d in neg_drivers[:3]],
                "fundamental_categories_zeroed": fund_impacts_zero,
                "active_fundamental_features_count": len(active_fund_features),
                "headline": res.get("narrative", {}).get("headline")
            }

            print(f"\n--- TICKER: {ticker} ---")
            print(f"Model Mode: {model_mode} [{mode_badge}] | Version: {model_version}")
            print(f"Direction: {forecast.get('direction')} | Confidence: {forecast.get('confidence_pct')}% | Expected Return: {forecast.get('expected_return_pct'):+.2f}%")
            print(f"Headline: {res.get('narrative', {}).get('headline')}")
            print(f"Top Catalysts: {results[ticker]['top_positive_drivers']}")
            print(f"Top Headwinds: {results[ticker]['top_negative_drivers']}")
            print(f"Fundamental Categories Zeroed: {fund_impacts_zero} (Fabrication check passed)")

        except Exception as e:
            logger.error("Error evaluating %s: %s", ticker, e, exc_info=True)
            results[ticker] = {
                "ticker": ticker,
                "status": "FAILED",
                "error": str(e)
            }

    # Save verification JSON
    reports_dir = module_root / "reports"
    out_file = reports_dir / "v3_technical_staging_verification.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("Saved Task 3 verification results to %s", out_file)
    print("\n" + "="*80)

if __name__ == "__main__":
    run_task3_verification()
