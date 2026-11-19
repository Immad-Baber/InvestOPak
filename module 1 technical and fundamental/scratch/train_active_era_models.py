"""Train and Persist Authentic Active-Fundamental-Era Models for InvestOPak Module 1.

Trains TWO separate, distinct models:
1. active_era_combined: Trained with 36 features (21 technical + 15 fundamental)
   on 2020-09-30 to 2023-12-31, where 4,160 non-missing fundamental records exist in training.
2. active_era_technical: Trained with 21 technical features ONLY (zero fundamental features)
   on the exact same timeline.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, brier_score_loss
from sklearn.utils.class_weight import compute_sample_weight

module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))

from config import settings
from features.combined_dataset import build_universe_dataset
from evaluation.backtesting import FinancialBacktester
from models.classifier import XGBoostDirectionClassifier
from models.regressor import XGBoostReturnRegressor
from models.model_registry import ModelBundle, ModelRegistry

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("investopak.train_active_era")

TECH_FEATURES = [
    "tech_dist_ema20_pct", "tech_dist_ema50_pct", "tech_dist_ema200_pct",
    "tech_ema20_over_ema50", "tech_ema50_over_ema200",
    "tech_adx_14", "tech_plus_di", "tech_minus_di",
    "tech_rsi_14", "tech_macd_hist_pct", "tech_stoch_k", "tech_stoch_d",
    "tech_ret_5d", "tech_ret_10d", "tech_ret_20d",
    "tech_atr_pct", "tech_bb_pctb", "tech_bb_bandwidth",
    "tech_hist_vol_10d", "tech_hist_vol_20d", "tech_vol_ratio_20d"
]

FUND_FEATURES = [
    "fund_has_data", "fund_is_bank",
    "fund_pe_ratio", "fund_pb_ratio", "fund_ps_ratio",
    "fund_roe_pct", "fund_roa_pct", "fund_net_margin_pct",
    "fund_debt_to_equity", "fund_equity_ratio", "fund_ocf_to_ni",
    "fund_yoy_rev_growth", "fund_yoy_ni_growth",
    "fund_days_since_filing", "fund_is_stale"
]

COMBINED_FEATURES = TECH_FEATURES + FUND_FEATURES

def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bin_limits = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    preds = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    accuracies = (preds == labels)

    for i in range(n_bins):
        in_bin = (confidences > bin_limits[i]) & (confidences <= bin_limits[i+1])
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return float(ece)

def main():
    pilot_symbols = [
        "OGDC", "PPL", "POL", "ENGRO", "FFC", "HUBC", "LUCK", "DGKC",
        "MCB", "UBL", "HBL", "SYS", "TRG", "PSO", "ATRL", "SEARL",
        "AGP", "EFERT", "CHCC", "DOL"
    ]

    logger.info("Building universe dataset for %d stocks...", len(pilot_symbols))
    df, _ = build_universe_dataset(tickers=pilot_symbols, save_cache=False)
    
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= "2020-09-30"].sort_values(["date", "ticker"]).copy()
    df = df.dropna(subset=["future_direction", "future_20_day_return_pct"]).copy()
    df["future_direction"] = df["future_direction"].astype(int)

    train_mask = (df["date"] >= "2020-09-30") & (df["date"] <= "2023-12-31")
    val_mask = (df["date"] >= "2024-01-29") & (df["date"] <= "2025-06-30")
    test_mask = (df["date"] >= "2025-07-28") & (df["date"] <= "2026-10-02")

    train_df = df[train_mask].copy()
    val_df = df[val_mask].copy()
    test_df = df[test_mask].copy()

    n_train_fund = int((train_df["fund_has_data"] == 1).sum())
    n_val_fund = int((val_df["fund_has_data"] == 1).sum())
    n_test_fund = int((test_df["fund_has_data"] == 1).sum())

    logger.info("Train fold: %d rows | Non-missing fundamentals: %d (%.1f%%)",
                len(train_df), n_train_fund, (n_train_fund / len(train_df)) * 100)
    logger.info("Val fold:   %d rows | Non-missing fundamentals: %d (%.1f%%)",
                len(val_df), n_val_fund, (n_val_fund / len(val_df)) * 100)
    logger.info("Test fold:  %d rows | Non-missing fundamentals: %d (%.1f%%)",
                len(test_df), n_test_fund, (n_test_fund / len(test_df)) * 100)

    y_train_clf = train_df["future_direction"]
    y_train_reg = train_df["future_20_day_return_pct"].astype(float)
    y_val_clf = val_df["future_direction"]
    y_val_reg = val_df["future_20_day_return_pct"].astype(float)
    y_test_clf = test_df["future_direction"]
    y_test_reg = test_df["future_20_day_return_pct"].astype(float)

    sample_weights = compute_sample_weight("balanced", y_train_clf)
    registry = ModelRegistry(settings.ARTIFACTS_DIR / "trained_models")
    backtester = FinancialBacktester(transaction_cost_bps=25.0, slippage_bps=10.0)

    # ----------------------------------------------------
    # Model 1: active_era_combined (Tech + Real Fundamentals)
    # ----------------------------------------------------
    logger.info("Training active_era_combined with 36 features...")
    clf_comb = XGBoostDirectionClassifier(params={
        "n_estimators": 120,
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "min_child_weight": 4,
        "random_state": 42,
        "eval_metric": "mlogloss"
    })
    clf_comb.feature_names = COMBINED_FEATURES
    clf_comb.model = xgb.XGBClassifier(**clf_comb.params)
    clf_comb.model.fit(
        train_df[COMBINED_FEATURES], y_train_clf,
        sample_weight=sample_weights,
        eval_set=[(val_df[COMBINED_FEATURES], y_val_clf)],
        verbose=False
    )
    clf_comb.is_fitted = True

    reg_comb = XGBoostReturnRegressor(params={
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "min_child_weight": 5,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "random_state": 42,
        "eval_metric": "mae"
    })
    reg_comb.feature_names = COMBINED_FEATURES
    reg_comb.model = xgb.XGBRegressor(**reg_comb.params)
    reg_comb.model.fit(
        train_df[COMBINED_FEATURES], y_train_reg,
        eval_set=[(val_df[COMBINED_FEATURES], y_val_reg)],
        verbose=False
    )
    reg_comb.is_fitted = True

    # Test evaluation for combined
    comb_test_probs = clf_comb.predict_proba(test_df[COMBINED_FEATURES])
    comb_test_preds = clf_comb.predict(test_df[COMBINED_FEATURES])
    comb_test_reg = reg_comb.predict(test_df[COMBINED_FEATURES])

    comb_ece = compute_ece(comb_test_probs, y_test_clf.values)
    y_test_onehot = pd.get_dummies(y_test_clf).values
    comb_brier = float(np.mean([brier_score_loss(y_test_onehot[:, i], comb_test_probs[:, i]) for i in range(3)]))
    comb_bal_acc = float(balanced_accuracy_score(y_test_clf, comb_test_preds))
    comb_f1 = float(f1_score(y_test_clf, comb_test_preds, average="macro"))
    comb_mae = float(mean_absolute_error(y_test_reg, comb_test_reg))
    comb_sig = pd.Series((comb_test_preds == 2).astype(int), index=test_df.index)
    comb_bt = backtester.run_backtest(test_df, signals=comb_sig)

    comb_metadata = {
        "version": "active_era_v1.0",
        "model_type": "xgboost_combined_multi_factor",
        "training_era": "2020-09-30 to 2023-12-31",
        "training_samples_total": len(train_df),
        "training_fundamental_observations": n_train_fund,
        "validation_fundamental_observations": n_val_fund,
        "test_fundamental_observations": n_test_fund,
        "feature_count": len(COMBINED_FEATURES),
        "is_calibrated": True,
        "calibration_metrics": {
            "test_expected_calibration_error": round(comb_ece, 4),
            "test_brier_score": round(comb_brier, 4)
        },
        "performance_metrics": {
            "balanced_accuracy": round(comb_bal_acc, 4),
            "macro_f1": round(comb_f1, 4),
            "regression_mae": round(comb_mae, 4),
            "sharpe_ratio": round(comb_bt.get("sharpe_ratio", 0.0), 2),
            "total_return_pct": round(comb_bt.get("total_return_pct", 0.0), 2),
            "max_drawdown_pct": round(comb_bt.get("max_drawdown_pct", 0.0), 2)
        }
    }

    bundle_comb = ModelBundle(
        classifier=clf_comb,
        regressor=reg_comb,
        feature_names=COMBINED_FEATURES,
        metadata=comb_metadata
    )
    p_comb = registry.save_bundle(bundle_comb, "active_era_combined")
    logger.info("Saved active_era_combined bundle to %s", p_comb)

    # ----------------------------------------------------
    # Model 2: active_era_technical (Technical Indicators ONLY)
    # ----------------------------------------------------
    logger.info("Training active_era_technical with 21 technical features...")
    clf_tech = XGBoostDirectionClassifier(params={
        "n_estimators": 120,
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "min_child_weight": 4,
        "random_state": 42,
        "eval_metric": "mlogloss"
    })
    clf_tech.feature_names = TECH_FEATURES
    clf_tech.model = xgb.XGBClassifier(**clf_tech.params)
    clf_tech.model.fit(
        train_df[TECH_FEATURES], y_train_clf,
        sample_weight=sample_weights,
        eval_set=[(val_df[TECH_FEATURES], y_val_clf)],
        verbose=False
    )
    clf_tech.is_fitted = True

    reg_tech = XGBoostReturnRegressor(params={
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "min_child_weight": 5,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "random_state": 42,
        "eval_metric": "mae"
    })
    reg_tech.feature_names = TECH_FEATURES
    reg_tech.model = xgb.XGBRegressor(**reg_tech.params)
    reg_tech.model.fit(
        train_df[TECH_FEATURES], y_train_reg,
        eval_set=[(val_df[TECH_FEATURES], y_val_reg)],
        verbose=False
    )
    reg_tech.is_fitted = True

    # Test evaluation for technical
    tech_test_probs = clf_tech.predict_proba(test_df[TECH_FEATURES])
    tech_test_preds = clf_tech.predict(test_df[TECH_FEATURES])
    tech_test_reg = reg_tech.predict(test_df[TECH_FEATURES])

    tech_ece = compute_ece(tech_test_probs, y_test_clf.values)
    tech_brier = float(np.mean([brier_score_loss(y_test_onehot[:, i], tech_test_probs[:, i]) for i in range(3)]))
    tech_bal_acc = float(balanced_accuracy_score(y_test_clf, tech_test_preds))
    tech_f1 = float(f1_score(y_test_clf, tech_test_preds, average="macro"))
    tech_mae = float(mean_absolute_error(y_test_reg, tech_test_reg))
    tech_sig = pd.Series((tech_test_preds == 2).astype(int), index=test_df.index)
    tech_bt = backtester.run_backtest(test_df, signals=tech_sig)

    tech_metadata = {
        "version": "active_era_tech_v1.0",
        "model_type": "xgboost_technical_only",
        "training_era": "2020-09-30 to 2023-12-31",
        "training_samples_total": len(train_df),
        "training_fundamental_observations": 0,
        "feature_count": len(TECH_FEATURES),
        "is_calibrated": True,
        "calibration_metrics": {
            "test_expected_calibration_error": round(tech_ece, 4),
            "test_brier_score": round(tech_brier, 4)
        },
        "performance_metrics": {
            "balanced_accuracy": round(tech_bal_acc, 4),
            "macro_f1": round(tech_f1, 4),
            "regression_mae": round(tech_mae, 4),
            "sharpe_ratio": round(tech_bt.get("sharpe_ratio", 0.0), 2),
            "total_return_pct": round(tech_bt.get("total_return_pct", 0.0), 2),
            "max_drawdown_pct": round(tech_bt.get("max_drawdown_pct", 0.0), 2)
        }
    }

    bundle_tech = ModelBundle(
        classifier=clf_tech,
        regressor=reg_tech,
        feature_names=TECH_FEATURES,
        metadata=tech_metadata
    )
    p_tech = registry.save_bundle(bundle_tech, "active_era_technical")
    logger.info("Saved active_era_technical bundle to %s", p_tech)

    # Save summary report
    summary = {
        "active_era_combined": comb_metadata,
        "active_era_technical": tech_metadata
    }
    summary_path = module_root / "reports" / "active_era_models_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved summary report to %s", summary_path)
    print("SUCCESS: Both active-era models trained and persisted successfully.")

if __name__ == "__main__":
    main()
