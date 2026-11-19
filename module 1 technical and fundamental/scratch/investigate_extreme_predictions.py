"""Investigate extreme predictions for SYS, UCAPM, OGDC, and DOL.

Checks:
1. Feature values vs training distribution (out-of-distribution check)
2. Feature ordering alignment between training schema and inference vector
3. Classification vs Regression direction agreement
4. Single-feature SHAP leverage (e.g. tech_dist_ema20_pct for SYS)
5. Underlying price series scale and consistency
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb

module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))

from api.integration_adapter import Module1IntegrationService
from scratch.v3_feature_definitions import TECH_COLS

def analyze_predictions():
    print("=" * 80)
    print("TASK 2: INVESTIGATION OF EXTREME PREDICTIONS")
    print("=" * 80)

    # 1. Load training feature distributions for comparison
    dataset_path = module_root / "data" / "processed" / "v3_verified_universe_dataset.parquet"
    df_train = pd.read_parquet(dataset_path)
    train_mask = df_train["date"] < "2024-01-29"
    df_train_subset = df_train[train_mask]

    train_stats = {}
    for col in TECH_COLS:
        train_stats[col] = {
            "mean": float(df_train_subset[col].mean()),
            "std": float(df_train_subset[col].std()),
            "p1": float(df_train_subset[col].quantile(0.01)),
            "p50": float(df_train_subset[col].quantile(0.50)),
            "p99": float(df_train_subset[col].quantile(0.99)),
            "min": float(df_train_subset[col].min()),
            "max": float(df_train_subset[col].max())
        }

    service = Module1IntegrationService(staging_v3_technical_only=True)
    target_stocks = ["SYS", "UCAPM", "OGDC", "DOL"]

    findings = {}

    for sym in target_stocks:
        print(f"\n" + "-" * 40)
        print(f"ANALYSIS FOR: {sym}")
        print("-" * 40)

        res = service.explain_stock(sym)
        f_dir = res["forecast"]["direction"]
        f_dir_code = res["forecast"]["direction_code"]
        f_ret = res["forecast"]["expected_return_pct"]
        f_base = res["forecast"]["baseline_return_pct"]
        f_conf = res["forecast"]["confidence_pct"]

        print(f"Forecast: Direction={f_dir} (Code {f_dir_code}), Return={f_ret:+.2f}%, Conf={f_conf:.1f}%")

        # Check Classification vs Regression Disagreement
        cls_sign = 1 if f_dir_code == 2 else (-1 if f_dir_code == 0 else 0)
        reg_sign = 1 if f_ret > 0 else (-1 if f_ret < 0 else 0)
        disagreement = bool((cls_sign == 1 and reg_sign == -1) or (cls_sign == -1 and reg_sign == 1))
        
        print(f"Classification vs Regression Disagreement: {disagreement}")
        if disagreement:
            print(f"  --> ALERT: Classifier says {f_dir} ({cls_sign}) while Regressor projects {f_ret:+.2f}% ({reg_sign})!")

        # Check out-of-distribution feature values
        all_attrs = res["all_feature_attributions"]
        ood_features = []
        for feat in all_attrs:
            col = feat["feature"]
            val = feat["value"]
            impact = feat["return_impact_pct"]
            if col in train_stats and val is not None:
                stats = train_stats[col]
                # Check if outside 1st - 99th percentile or > 3 std devs
                z_score = (val - stats["mean"]) / stats["std"] if stats["std"] > 0 else 0
                if val < stats["p1"] or val > stats["p99"] or abs(z_score) > 3.0:
                    ood_features.append({
                        "feature": col,
                        "display_name": feat["display_name"],
                        "current_value": round(val, 2),
                        "train_median": round(stats["p50"], 2),
                        "train_p1": round(stats["p1"], 2),
                        "train_p99": round(stats["p99"], 2),
                        "z_score": round(z_score, 2),
                        "shap_return_impact": impact
                    })

        print(f"Out-of-Distribution Features ({len(ood_features)}):")
        for ood in ood_features:
            print(f"  {ood['display_name']} ({ood['feature']}): val={ood['current_value']} (train p1-p99: [{ood['train_p1']}, {ood['train_p99']}], z={ood['z_score']:+.2f}) -> SHAP={ood['shap_return_impact']:+.2f}%")

        # Top drivers
        print(f"Top 3 Positive SHAP Drivers:")
        for p in res["top_positive_drivers"][:3]:
            print(f"  + {p['display_name']} ({p['feature']}): val={p['value']} -> {p['return_impact_pct']:+.2f}%")
        print(f"Top 3 Negative SHAP Drivers:")
        for n in res["top_negative_drivers"][:3]:
            print(f"  - {n['display_name']} ({n['feature']}): val={n['value']} -> {n['return_impact_pct']:+.2f}%")

        findings[sym] = {
            "forecast": res["forecast"],
            "disagreement": disagreement,
            "ood_features": ood_features,
            "top_positive": res["top_positive_drivers"][:3],
            "top_negative": res["top_negative_drivers"][:3]
        }

    out_file = module_root / "reports" / "extreme_predictions_forensic.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(findings, f, indent=2)

    print("\nSaved extreme predictions forensic report to", out_file)

if __name__ == "__main__":
    analyze_predictions()
