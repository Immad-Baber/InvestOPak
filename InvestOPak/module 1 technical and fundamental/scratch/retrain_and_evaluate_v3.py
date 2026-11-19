"""Retrain and evaluate V3 models on verified expanded PSX dataset with ablations and sector breakdown."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import PredefinedSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, brier_score_loss
from sklearn.utils.class_weight import compute_sample_weight

module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))

from scratch.v3_feature_definitions import compute_technical_indicators, TECH_COLS, FUND_COLS, COMBINED_COLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("investopak.retrain_v3")

def clean_float(val, default=0.0) -> float:
    """Robust conversion of financial strings (e.g. '(10.42)', '1,234.5', '-') to float."""
    if pd.isna(val) or val is None or val == "" or val == "-":
        return default
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val)
    s = str(val).strip().replace(",", "")
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1].strip()
    try:
        return float(s)
    except (ValueError, TypeError):
        return default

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

def build_or_load_dataset() -> pd.DataFrame:
    """Build or load the verified dataset across all 142 fundamental companies."""
    parquet_cache = module_root / "data" / "processed" / "v3_verified_universe_dataset.parquet"
    if parquet_cache.exists():
        logger.info("Loading cached verified universe dataset from %s...", parquet_cache)
        return pd.read_parquet(parquet_cache)

    prices_dir = module_root / "data" / "processed" / "prices"
    stmts_path = module_root / "data" / "processed" / "financials" / "financial_statements_master.csv"
    uni_path = module_root / "reports" / "psx_universe_coverage.csv"

    df_stmts = pd.read_csv(stmts_path)
    df_uni = pd.read_csv(uni_path)
    sector_map = dict(zip(df_uni["symbol"], df_uni["sector"]))

    fund_symbols = sorted(df_stmts["symbol"].str.upper().unique().tolist())
    logger.info("Building verified dataset across %d companies...", len(fund_symbols))

    pooled_rows = []

    for sym in fund_symbols:
        price_file = prices_dir / f"{sym}.csv"
        if not price_file.exists():
            continue

        df_p = pd.read_csv(price_file)
        df_p["date"] = pd.to_datetime(df_p["date"], errors="coerce")
        df_p = df_p.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

        if len(df_p) < 60:
            continue

        df_p = compute_technical_indicators(df_p)

        df_p["future_close"] = df_p["raw_close"].shift(-20)
        df_p["target_20d_ret"] = ((df_p["future_close"] / df_p["raw_close"] - 1.0) * 100.0)

        df_p["target_direction"] = np.where(
            df_p["target_20d_ret"] < -3.0, 0,
            np.where(df_p["target_20d_ret"] > 3.0, 2, 1)
        )

        s_sym = df_stmts[df_stmts["symbol"] == sym].copy()
        s_sym["filing_date"] = pd.to_datetime(s_sym["filing_date"], errors="coerce")
        s_sym = s_sym.dropna(subset=["filing_date"]).sort_values("filing_date")

        sector = sector_map.get(sym, "Equities")
        is_bank = 1.0 if any(b in str(sector).lower() for b in ["bank", "financial"]) else 0.0

        fund_records = []
        for _, row in df_p.iterrows():
            c_date = row["date"]
            cutoff_dt = c_date + pd.Timedelta(hours=16)

            eligible = s_sym[s_sym["filing_date"] <= cutoff_dt]
            if eligible.empty:
                f_rec = {c: 0.0 for c in FUND_COLS}
                f_rec["fund_is_bank"] = is_bank
                fund_records.append(f_rec)
                continue

            latest = eligible.iloc[-1]
            days_since = (c_date - latest["filing_date"]).days
            is_stale = 1.0 if days_since > 180 else 0.0

            close_p = clean_float(row["raw_close"])
            eps = clean_float(latest["eps"])
            pe = float(np.clip(close_p / eps, -100.0, 150.0)) if eps != 0 else 0.0

            rev = clean_float(latest["revenue"])
            ni = clean_float(latest["net_income"])
            margin = float(np.clip((ni / rev * 100.0), -100.0, 100.0)) if rev > 0 else 0.0

            yoy_rev = 0.0
            yoy_ni = 0.0
            if len(eligible) >= 5:
                prior = eligible.iloc[-5]
                p_rev = clean_float(prior["revenue"])
                p_ni = clean_float(prior["net_income"])
                if p_rev > 0:
                    yoy_rev = float(np.clip(((rev - p_rev) / p_rev * 100.0), -100.0, 300.0))
                if p_ni != 0:
                    yoy_ni = float(np.clip(((ni - p_ni) / abs(p_ni) * 100.0), -100.0, 300.0))

            tot_assets = clean_float(latest["total_assets"])
            tot_liab = clean_float(latest["total_liabilities"])
            has_bs = 1.0 if (tot_assets > 0 and pd.notna(latest["total_liabilities"])) else 0.0

            if has_bs == 1.0:
                eq = tot_assets - tot_liab
                roe = float(np.clip((ni / eq * 100.0), -100.0, 150.0)) if eq > 0 else 0.0
                roa = float(np.clip((ni / tot_assets * 100.0), -100.0, 100.0)) if tot_assets > 0 else 0.0
                de = float(np.clip((tot_liab / eq), 0.0, 30.0)) if eq > 0 else 0.0
                shares_est = abs(ni / eps) if eps != 0 else 1e7
                bvps = eq / shares_est if shares_est > 0 else 1.0
                pb = float(np.clip(close_p / bvps, 0.0, 50.0)) if bvps > 0 else 0.0
                ps = float(np.clip((close_p * shares_est) / rev, 0.0, 50.0)) if rev > 0 else 0.0
            else:
                roe = 0.0
                roa = 0.0
                de = 0.0
                pb = 0.0
                ps = 0.0

            ocf = clean_float(latest["operating_cash_flow"])
            ocf_to_ni = float(np.clip(ocf / ni, -10.0, 10.0)) if ni != 0 else 1.0

            fund_records.append({
                "fund_has_data": 1.0,
                "fund_is_bank": is_bank,
                "fund_pe_ratio": pe,
                "fund_ps_ratio": ps,
                "fund_net_margin_pct": margin,
                "fund_yoy_rev_growth": yoy_rev,
                "fund_yoy_ni_growth": yoy_ni,
                "fund_days_since_filing": float(days_since),
                "fund_is_stale": is_stale,
                "fund_has_balance_sheet": has_bs,
                "fund_pb_ratio": pb,
                "fund_roe_pct": roe,
                "fund_roa_pct": roa,
                "fund_debt_to_equity": de,
                "fund_ocf_to_ni": ocf_to_ni
            })

        df_fund = pd.DataFrame(fund_records, index=df_p.index)
        for col in FUND_COLS:
            df_p[col] = df_fund[col]

        df_p["ticker"] = sym
        df_p["sector"] = sector

        labeled = df_p.dropna(subset=["target_20d_ret"]).copy()
        pooled_rows.append(labeled)

    full_df = pd.concat(pooled_rows, ignore_index=True)
    full_df = full_df.sort_values(["date", "ticker"]).reset_index(drop=True)
    active_df = full_df[full_df["date"] >= "2020-09-30"].copy()

    try:
        active_df.to_parquet(parquet_cache, index=False)
        logger.info("Saved verified universe dataset (%d rows) to %s", len(active_df), parquet_cache)
    except Exception as exc:
        logger.warning("Could not cache to parquet: %s", exc)

    return active_df

def run_retraining():
    logger.info("Starting Phase 2-5: Verified Dataset Construction & V3 Retraining...")

    active_df = build_or_load_dataset()
    logger.info("Active fundamental era rows (2020-2026): %d", len(active_df))
    logger.info("Rows with authentic non-missing fundamentals: %d (%.1f%%)",
                (active_df["fund_has_data"] == 1.0).sum(),
                (active_df["fund_has_data"] == 1.0).mean() * 100)

    # Identical Chronological Splits
    train_mask = (active_df["date"] >= "2020-09-30") & (active_df["date"] <= "2023-12-31")
    val_mask = (active_df["date"] >= "2024-01-29") & (active_df["date"] <= "2025-06-30")
    test_mask = (active_df["date"] >= "2025-07-28") & (active_df["date"] <= "2026-10-02")

    train_df = active_df[train_mask].copy()
    val_df = active_df[val_mask].copy()
    test_df = active_df[test_mask].copy()

    logger.info("Train fold: %d rows | Non-missing fundamentals: %d (%.1f%%)",
                len(train_df), (train_df["fund_has_data"] == 1).sum(), (train_df["fund_has_data"] == 1).mean() * 100)
    logger.info("Val fold:   %d rows | Non-missing fundamentals: %d (%.1f%%)",
                len(val_df), (val_df["fund_has_data"] == 1).sum(), (val_df["fund_has_data"] == 1).mean() * 100)
    logger.info("Test fold:  %d rows | Non-missing fundamentals: %d (%.1f%%)",
                len(test_df), (test_df["fund_has_data"] == 1).sum(), (test_df["fund_has_data"] == 1).mean() * 100)

    y_train_clf = train_df["target_direction"].astype(int)
    y_train_reg = train_df["target_20d_ret"]
    y_val_clf = val_df["target_direction"].astype(int)
    y_val_reg = val_df["target_20d_ret"]
    y_test_clf = test_df["target_direction"].astype(int)
    y_test_reg = test_df["target_20d_ret"]

    sample_weights_train = compute_sample_weight("balanced", y_train_clf)
    sample_weights_val = compute_sample_weight("balanced", y_val_clf)
    sample_weights_train_val = np.concatenate([sample_weights_train, sample_weights_val])

    # PredefinedSplit for calibration (-1 for train, 0 for val)
    split_idx = np.array([-1] * len(train_df) + [0] * len(val_df))
    ps = PredefinedSplit(split_idx)

    models_to_train = {
        "v3_technical_expanded": TECH_COLS,
        "v3_combined_expanded": COMBINED_COLS
    }

    results = {}
    models_dir = module_root / "artifacts" / "trained_models"

    for model_name, feature_cols in models_to_train.items():
        logger.info(">>> Retraining Model: %s (%d features)...", model_name, len(feature_cols))

        X_train = train_df[feature_cols]
        X_val = val_df[feature_cols]
        X_test = test_df[feature_cols]

        X_train_val = pd.concat([X_train, X_val], ignore_index=True)
        y_train_val = pd.concat([y_train_clf, y_val_clf], ignore_index=True)

        # 1. Base Classifier with Regularization & Early Stopping
        clf_base = xgb.XGBClassifier(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.80,
            min_child_weight=5,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=42,
            eval_metric="mlogloss"
        )

        # 2. Probability Calibration via PredefinedSplit on Validation Fold
        calibrated_clf = CalibratedClassifierCV(estimator=clf_base, method="sigmoid", cv=ps)
        calibrated_clf.fit(X_train_val, y_train_val, sample_weight=sample_weights_train_val)

        fitted_base_clf = calibrated_clf.calibrated_classifiers_[0].estimator

        # 3. Regressor for Expected 20-Day Return
        reg = xgb.XGBRegressor(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.80,
            min_child_weight=5,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=42
        )
        reg.fit(X_train, y_train_reg, eval_set=[(X_val, y_val_reg)], verbose=False)

        # 4. Out-of-Sample Predictions on Untouched Test Fold
        test_probs = calibrated_clf.predict_proba(X_test)
        test_preds = np.argmax(test_probs, axis=1)
        test_ret_preds = reg.predict(X_test)

        # Classification Metrics
        acc = float(accuracy_score(y_test_clf, test_preds))
        bal_acc = float(balanced_accuracy_score(y_test_clf, test_preds))
        macro_f1 = float(f1_score(y_test_clf, test_preds, average="macro"))
        mae = float(mean_absolute_error(y_test_reg, test_ret_preds))

        # Directional Hit Rate (sign match)
        valid_sign = (y_test_reg != 0)
        dir_hit_rate = float(np.mean((test_ret_preds[valid_sign] > 0) == (y_test_reg.values[valid_sign] > 0)))

        # Calibration Metrics
        ece = compute_ece(test_probs, y_test_clf.values)
        brier = float(brier_score_loss((y_test_clf == 2).astype(int), test_probs[:, 2]))

        # Financial Backtest (25 bps fee + 10 bps slippage per side = 70 bps round trip)
        trade_cost_pct = 0.0070
        test_copy = test_df.copy()
        test_copy["pred_dir"] = test_preds
        test_copy["actual_ret_pct"] = y_test_reg.values / 100.0

        test_copy["trade_ret"] = np.where(
            test_copy["pred_dir"] == 2,
            test_copy["actual_ret_pct"] - trade_cost_pct,
            0.0
        )

        daily_trades = test_copy.groupby("date")["trade_ret"].mean()
        cum_ret = (1.0 + daily_trades).cumprod()
        total_ret_pct = float((cum_ret.iloc[-1] - 1.0) * 100.0) if not cum_ret.empty else 0.0

        ann_return = daily_trades.mean() * 252
        ann_vol = daily_trades.std() * np.sqrt(252)
        sharpe = float(ann_return / ann_vol) if ann_vol > 0 else 0.0

        running_max = cum_ret.cummax()
        drawdown = (cum_ret - running_max) / running_max
        max_dd_pct = float(drawdown.min() * 100.0) if not drawdown.empty else 0.0

        results[model_name] = {
            "model_name": model_name,
            "feature_count": len(feature_cols),
            "training_samples": len(train_df),
            "validation_samples": len(val_df),
            "test_samples": len(test_df),
            "test_fundamental_obs": int((test_df["fund_has_data"] == 1).sum()),
            "classification_accuracy": round(acc * 100, 2),
            "balanced_accuracy": round(bal_acc * 100, 2),
            "macro_f1": round(macro_f1, 4),
            "regression_mae": round(mae, 4),
            "directional_hit_rate": round(dir_hit_rate * 100, 2),
            "expected_calibration_error": round(ece, 4),
            "brier_score": round(brier, 4),
            "total_backtest_return_pct": round(total_ret_pct, 2),
            "sharpe_ratio": round(sharpe, 2),
            "max_drawdown_pct": round(max_dd_pct, 2)
        }

        # Save artifacts in dedicated new folder (preserving existing models)
        out_model_dir = models_dir / model_name
        out_model_dir.mkdir(parents=True, exist_ok=True)
        fitted_base_clf.save_model(str(out_model_dir / "classifier.json"))
        reg.save_model(str(out_model_dir / "regressor.json"))

        with open(out_model_dir / "features.json", "w", encoding="utf-8") as f:
            json.dump({"feature_columns": feature_cols}, f, indent=2)

        with open(out_model_dir / "model_card.json", "w", encoding="utf-8") as f:
            json.dump(results[model_name], f, indent=2)

        logger.info("Saved %s artifacts to %s", model_name, out_model_dir)

    # 5. Ablation Studies (Phase 4)
    logger.info(">>> Running Ablation Experiments on Combined Model...")
    X_train_comb = train_df[COMBINED_COLS]
    X_val_comb = val_df[COMBINED_COLS]
    X_test_comb = test_df[COMBINED_COLS]
    X_train_val_comb = pd.concat([X_train_comb, X_val_comb], ignore_index=True)

    # Ablation 1: Unregularized Trees (reg_alpha=0, reg_lambda=0, max_depth=6)
    clf_unreg = xgb.XGBClassifier(
        n_estimators=180, max_depth=6, learning_rate=0.03,
        reg_alpha=0.0, reg_lambda=0.0, random_state=42, eval_metric="mlogloss"
    )
    cal_unreg = CalibratedClassifierCV(estimator=clf_unreg, method="sigmoid", cv=ps)
    cal_unreg.fit(X_train_val_comb, y_train_val, sample_weight=sample_weights_train_val)
    preds_unreg = cal_unreg.predict(X_test_comb)
    bal_acc_unreg = float(balanced_accuracy_score(y_test_clf, preds_unreg))

    # Ablation 2: Without Probability Calibration (Raw Softmax)
    clf_raw = xgb.XGBClassifier(
        n_estimators=180, max_depth=4, learning_rate=0.03, subsample=0.85,
        colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0, random_state=42, eval_metric="mlogloss"
    )
    clf_raw.fit(X_train_comb, y_train_clf, sample_weight=sample_weights_train, eval_set=[(X_val_comb, y_val_clf)], verbose=False)
    raw_probs = clf_raw.predict_proba(X_test_comb)
    raw_ece = compute_ece(raw_probs, y_test_clf.values)
    raw_brier = float(brier_score_loss((y_test_clf == 2).astype(int), raw_probs[:, 2]))

    results["ablations"] = {
        "regularized_balanced_accuracy": results["v3_combined_expanded"]["balanced_accuracy"],
        "unregularized_balanced_accuracy": round(bal_acc_unreg * 100, 2),
        "regularization_gain_pct": round((results["v3_combined_expanded"]["balanced_accuracy"] - bal_acc_unreg * 100), 2),
        "calibrated_ece": results["v3_combined_expanded"]["expected_calibration_error"],
        "uncalibrated_raw_ece": round(raw_ece, 4),
        "ece_reduction_pct": round((raw_ece - results["v3_combined_expanded"]["expected_calibration_error"]) / raw_ece * 100, 1),
        "calibrated_brier": results["v3_combined_expanded"]["brier_score"],
        "uncalibrated_raw_brier": round(raw_brier, 4)
    }

    # 6. Sector and Stock Breakdowns on Test Set
    logger.info(">>> Computing Sector and Stock Performance Breakdown...")
    test_comb = test_df.copy()
    test_comb["pred_dir"] = np.argmax(calibrated_clf.predict_proba(X_test_comb), axis=1)
    test_comb["actual_ret_pct"] = y_test_reg.values / 100.0
    test_comb["trade_ret"] = np.where(test_comb["pred_dir"] == 2, test_comb["actual_ret_pct"] - 0.0070, 0.0)

    # Top liquid tickers
    focus_tickers = ["OGDC", "DOL", "SYS", "ENGRO", "LUCK", "MCB", "FFC", "PSO"]
    stock_metrics = {}
    for st in focus_tickers:
        sub = test_comb[test_comb["ticker"] == st]
        if not sub.empty:
            st_acc = accuracy_score(sub["target_direction"], sub["pred_dir"])
            st_ret = (1.0 + sub.groupby("date")["trade_ret"].mean()).prod() - 1.0
            stock_metrics[st] = {
                "test_observations": len(sub),
                "accuracy_pct": round(st_acc * 100, 2),
                "strategy_return_pct": round(st_ret * 100, 2)
            }
    results["key_stocks_breakdown"] = stock_metrics

    # Sector breakdown
    top_sectors = ["Commercial Banks", "Oil & Gas Exploration Companies", "Technology & Communication", "Cement", "Fertilizer", "Chemical"]
    sector_metrics = {}
    for sec in top_sectors:
        sub = test_comb[test_comb["sector"].str.contains(sec, case=False, na=False)]
        if not sub.empty:
            sec_acc = accuracy_score(sub["target_direction"], sub["pred_dir"])
            sec_bal = balanced_accuracy_score(sub["target_direction"], sub["pred_dir"])
            sec_ret = (1.0 + sub.groupby("date")["trade_ret"].mean()).prod() - 1.0
            sector_metrics[sec] = {
                "test_observations": len(sub),
                "accuracy_pct": round(sec_acc * 100, 2),
                "balanced_accuracy_pct": round(sec_bal * 100, 2),
                "strategy_return_pct": round(sec_ret * 100, 2)
            }
    results["sectors_breakdown"] = sector_metrics

    # Save comprehensive comparison JSON
    comp_file = module_root / "reports" / "model_comparison_v2_vs_v3.json"
    with open(comp_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("SUCCESS: All models trained, calibrated, and evaluated.")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    run_retraining()
