"""Active Fundamental Era Study (2020–2026) for InvestOPak Module 1.

Solves the core issue of the 2000–2018 training set having zero fundamental statements.
Trains and evaluates strictly within the era where authentic PSX financial statements exist:
- Period: 2020-09-30 to 2026-10-02
- Train Fold: 2020-09-30 to 2023-12-31 (Active statements in training!)
- Embargo: 20 trading days (2024-01-01 to 2024-01-26)
- Validation Fold: 2024-01-29 to 2025-06-30 (Calibration & tuning)
- Untouched Test Fold: 2025-07-28 to 2026-10-02 (Out-of-sample forward evaluation)

Compares:
1. Model A: Technical-Only (21 stationary technical indicators)
2. Model B: Fundamental-Only (15 point-in-time fundamental indicators)
3. Model C: Combined Model (36 technical + fundamental features)

Evaluates:
- Balanced Accuracy, Macro F1, Directional Hit Rate, MAE
- Expected Calibration Error (ECE) & Brier Score
- Financial Backtest: Total Return, Sharpe Ratio, Maximum Drawdown (with 25 bps fee + 10 bps slippage)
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("investopak.active_fundamental_study")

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

def run_experiment():
    # 20 diverse pilot stocks with active statements
    pilot_symbols = [
        "OGDC", "PPL", "POL", "ENGRO", "FFC", "HUBC", "LUCK", "DGKC",
        "MCB", "UBL", "HBL", "SYS", "TRG", "PSO", "ATRL", "SEARL",
        "AGP", "EFERT", "CHCC", "DOL"
    ]

    logger.info("Building dataset for %d stocks...", len(pilot_symbols))
    df, _ = build_universe_dataset(tickers=pilot_symbols, save_cache=False)
    logger.info("Total dataset rows: %d", len(df))

    # Restrict to active fundamental era (2020-09-30 onwards)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= "2020-09-30"].sort_values(["date", "ticker"]).copy()
    logger.info("Active fundamental era rows (2020-2026): %d", len(df))

    # Drop target nulls
    df = df.dropna(subset=["future_direction", "future_20_day_return_pct"]).copy()
    df["future_direction"] = df["future_direction"].astype(int)

    # Chronological non-leaking splits
    train_mask = (df["date"] >= "2020-09-30") & (df["date"] <= "2023-12-31")
    val_mask = (df["date"] >= "2024-01-29") & (df["date"] <= "2025-06-30")
    test_mask = (df["date"] >= "2025-07-28") & (df["date"] <= "2026-10-02")

    train_df = df[train_mask].copy()
    val_df = df[val_mask].copy()
    test_df = df[test_mask].copy()

    logger.info("Train fold: %d rows (%s to %s) | Non-missing fundamentals: %d (%.1f%%)",
                len(train_df), train_df["date"].min().date(), train_df["date"].max().date(),
                (train_df["fund_has_data"] == 1).sum(),
                (train_df["fund_has_data"] == 1).mean() * 100)
    logger.info("Val fold:   %d rows (%s to %s) | Non-missing fundamentals: %d (%.1f%%)",
                len(val_df), val_df["date"].min().date(), val_df["date"].max().date(),
                (val_df["fund_has_data"] == 1).sum(),
                (val_df["fund_has_data"] == 1).mean() * 100)
    logger.info("Test fold:  %d rows (%s to %s) | Non-missing fundamentals: %d (%.1f%%)",
                len(test_df), test_df["date"].min().date(), test_df["date"].max().date(),
                (test_df["fund_has_data"] == 1).sum(),
                (test_df["fund_has_data"] == 1).mean() * 100)

    y_train_clf = train_df["future_direction"]
    y_train_reg = train_df["future_20_day_return_pct"]
    y_val_clf = val_df["future_direction"]
    y_val_reg = val_df["future_20_day_return_pct"]
    y_test_clf = test_df["future_direction"]
    y_test_reg = test_df["future_20_day_return_pct"]

    sample_weights = compute_sample_weight("balanced", y_train_clf)
    backtester = FinancialBacktester(transaction_cost_bps=25.0, slippage_bps=10.0)

    models_config = {
        "Technical-Only": TECH_FEATURES,
        "Fundamental-Only": FUND_FEATURES,
        "Combined": COMBINED_FEATURES
    }

    results = {}

    for name, f_cols in models_config.items():
        logger.info("--- Training Model: %s (%d features) ---", name, len(f_cols))
        
        X_train = train_df[f_cols]
        X_val = val_df[f_cols]
        X_test = test_df[f_cols]

        # Classifier
        clf = xgb.XGBClassifier(
            n_estimators=120,
            max_depth=4 if name != "Fundamental-Only" else 3,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.80,
            min_child_weight=4,
            random_state=42,
            eval_metric="mlogloss"
        )
        clf.fit(X_train, y_train_clf, sample_weight=sample_weights, eval_set=[(X_val, y_val_clf)], verbose=False)

        # Regressor
        reg = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.80,
            min_child_weight=5,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42,
            eval_metric="mae"
        )
        reg.fit(X_train, y_train_reg, eval_set=[(X_val, y_val_reg)], verbose=False)

        # Predictions on Test
        test_preds = clf.predict(X_test)
        test_probs = clf.predict_proba(X_test)
        test_reg_preds = reg.predict(X_test)

        acc = float(accuracy_score(y_test_clf, test_preds))
        bal_acc = float(balanced_accuracy_score(y_test_clf, test_preds))
        f1 = float(f1_score(y_test_clf, test_preds, average="macro"))
        mae = float(mean_absolute_error(y_test_reg, test_reg_preds))
        hit_rate = float(np.mean((test_reg_preds > 0) == (y_test_reg.values > 0)))
        ece = compute_ece(test_probs, y_test_clf.values)

        y_test_onehot = pd.get_dummies(y_test_clf).values
        brier = float(np.mean([brier_score_loss(y_test_onehot[:, i], test_probs[:, i]) for i in range(3)]))

        # Financial Backtest
        sig = pd.Series((test_preds == 2).astype(int), index=test_df.index)
        bt_res = backtester.run_backtest(test_df, signals=sig)

        results[name] = {
            "features_count": len(f_cols),
            "classification_accuracy_pct": round(acc * 100, 2),
            "balanced_accuracy_pct": round(bal_acc * 100, 2),
            "macro_f1": round(f1, 4),
            "regression_mae_pct": round(mae, 2),
            "directional_hit_rate_pct": round(hit_rate * 100, 2),
            "expected_calibration_error": round(ece, 4),
            "brier_score": round(brier, 4),
            "backtest_total_return_pct": round(bt_res.get("total_return_pct", 0.0), 2),
            "backtest_sharpe": round(bt_res.get("sharpe_ratio", 0.0), 2),
            "backtest_max_drawdown_pct": round(bt_res.get("max_drawdown_pct", 0.0), 2)
        }

        logger.info("[%s] BalAcc: %.2f%% | F1: %.4f | HitRate: %.2f%% | MAE: %.2f%% | Sharpe: %.2f | MDD: %.2f%%",
                    name, bal_acc*100, f1, hit_rate*100, mae, bt_res.get("sharpe_ratio", 0.0), bt_res.get("max_drawdown_pct", 0.0))

    # Save comparison study report
    report_path = module_root / "reports" / "active_fundamental_study_results.json"
    study_output = {
        "study_name": "Active Fundamental Era Study (2020–2026)",
        "sample_sizes": {
            "train": len(train_df),
            "train_fundamental_bars": int((train_df["fund_has_data"] == 1).sum()),
            "val": len(val_df),
            "val_fundamental_bars": int((val_df["fund_has_data"] == 1).sum()),
            "test": len(test_df),
            "test_fundamental_bars": int((test_df["fund_has_data"] == 1).sum())
        },
        "results": results
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(study_output, f, indent=2)
    logger.info("Saved study results to %s", report_path)
    return study_output

if __name__ == "__main__":
    run_experiment()
