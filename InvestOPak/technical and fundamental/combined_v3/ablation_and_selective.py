"""Steps 6 & 7: Feature-Group Ablations, Exploratory Target Diagnostics & Selective Prediction Evaluation.

Implements:
- 8 controlled feature-group ablations on identical eligible rows and identical nested temporal folds:
  1. stock_technical_only (pure stock-level technical indicators; NO KSE-100 index)
  2. market_context_only (KSE-100 index context only)
  3. technical_plus_market (stock technical + KSE-100)
  4. financial_only (PIT financial statement ratios/values; NO filing age or missingness flags)
  5. financial_plus_age (PIT financials + statement age + missingness + sector)
  6. document_events_only (official PSX DPS corporate announcements; strictly posting_date < trading_date)
  7. combined_tech_fin_age (technical + market + financials + filing age)
  8. combined_all_with_doc_events (technical + market + financials + filing age + document events)
- Period, sector, and class breakdowns.
- Two clearly separated EXPLORATORY alternative target tasks (NEVER used to claim improvement on the primary 20d +/-3% target):
  - Exploratory E1: 20-session Market-Relative Excess Return (`stock_ret_20d - kse100_ret_20d`, +/-3% 3-class).
  - Exploratory E2: 60-session Raw Return (+/-5% 3-class).
- Selective Prediction Evaluation (Step 7):
  - Confidence thresholds chosen strictly on inner validation data.
  - Assessed on outer folds with precision, recall, coverage, signal count, and 20-session date-block bootstrap 95% CIs.
  - Executable next-session (`open[t+1]`) selective trading strategy with 70 bps round-trip friction, turnover, drawdown, and KSE-100 comparison.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, precision_score, recall_score

try:
    from ..evaluation.metrics import TemperatureScalingCalibrator, evaluate_classification
    from ..evaluation.provisional_backtest import ProvisionalSignalBacktester
    from ..features.dataset_builder_v101 import (
        FUNDAMENTAL_FEATURES_V101,
        TECHNICAL_FEATURES_V101,
        TrainOnlyPreprocessor,
        assert_no_target_leakage,
        assign_direction_labels,
    )
    from .document_events import DOCUMENT_EVENT_FEATURES_V3
    from .models_and_tuning import fit_best_model_and_predict
    from .temporal_validation import NestedTemporalFold, build_nested_expanding_folds, date_block_bootstrap_ci
except (ImportError, ValueError):
    from evaluation.metrics import TemperatureScalingCalibrator, evaluate_classification
    from evaluation.provisional_backtest import ProvisionalSignalBacktester
    from features.dataset_builder_v101 import (
        FUNDAMENTAL_FEATURES_V101,
        TECHNICAL_FEATURES_V101,
        TrainOnlyPreprocessor,
        assert_no_target_leakage,
        assign_direction_labels,
    )
    from combined_v3.document_events import DOCUMENT_EVENT_FEATURES_V3
    from combined_v3.models_and_tuning import fit_best_model_and_predict
    from combined_v3.temporal_validation import NestedTemporalFold, build_nested_expanding_folds, date_block_bootstrap_ci


# Decomposed clean feature groups (all verified non-leaking)
MARKET_CONTEXT_FEATURES: List[str] = [
    "mkt_kse100_ret_5d",
    "mkt_kse100_ret_20d",
    "mkt_kse100_vol_20d",
    "mkt_kse100_dist_sma50_pct",
    "mkt_kse100_dist_sma200_pct",
]

STOCK_TECHNICAL_ONLY_FEATURES: List[str] = [
    c for c in TECHNICAL_FEATURES_V101 if c not in MARKET_CONTEXT_FEATURES and c != "rel_ret_20d_vs_kse100"
]

FINANCIAL_CORE_ONLY_FEATURES: List[str] = [
    "fund_eps",
    "fund_revenue_pkr_millions",
    "fund_net_income_pkr_millions",
    "fund_total_assets_pkr_millions",
    "fund_total_liabilities_pkr_millions",
    "fund_shareholders_equity_pkr_millions",
    "fund_operating_cash_flow_pkr_millions",
    "fund_net_profit_margin_calc",
    "fund_roa_calc",
    "fund_roe_calc",
    "fund_debt_to_assets_calc",
    "fund_ocf_to_net_income_calc",
    "fund_revenue_growth_yoy",
    "fund_earnings_growth_yoy",
    "fund_earnings_yield_pct",
    "fund_pe_ratio",
    "fund_is_loss_making",
]

FILING_AGE_AND_META_FEATURES: List[str] = [
    c for c in FUNDAMENTAL_FEATURES_V101 if c not in FINANCIAL_CORE_ONLY_FEATURES
]

FEATURE_GROUPS_V3: Dict[str, List[str]] = {
    "1_stock_technical_only": STOCK_TECHNICAL_ONLY_FEATURES,
    "2_market_context_only": MARKET_CONTEXT_FEATURES,
    "3_technical_plus_market": TECHNICAL_FEATURES_V101,
    "4_financial_core_only": FINANCIAL_CORE_ONLY_FEATURES,
    "5_financial_plus_age_meta": FUNDAMENTAL_FEATURES_V101,
    "6_document_events_only": DOCUMENT_EVENT_FEATURES_V3,
    "7_combined_tech_fin_age": TECHNICAL_FEATURES_V101 + FUNDAMENTAL_FEATURES_V101,
    "8_combined_all_with_doc_events": TECHNICAL_FEATURES_V101 + FUNDAMENTAL_FEATURES_V101 + DOCUMENT_EVENT_FEATURES_V3,
}


def run_feature_group_ablations(
    folds: List[NestedTemporalFold],
    xgb_cfg: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all 8 feature-group ablations across identical nested outer folds."""
    results: Dict[str, Any] = {}

    for grp_name, feat_cols in FEATURE_GROUPS_V3.items():
        assert_no_target_leakage(feat_cols)
        fold_metrics = []
        all_y = []
        all_p = []

        for fold in folds:
            prep_in = TrainOnlyPreprocessor(feature_names=feat_cols, impute_missing=False, clip_quantiles=(0.005, 0.995))
            X_in_tr = prep_in.fit_transform(fold.inner_train_df)
            X_in_va = prep_in.transform(fold.inner_val_df)

            prep_out = TrainOnlyPreprocessor(feature_names=feat_cols, impute_missing=False, clip_quantiles=(0.005, 0.995))
            X_out_tr = prep_out.fit_transform(fold.outer_train_df)
            X_out_ev = prep_out.transform(fold.outer_eval_df)

            y_in_tr = fold.inner_train_df["target_direction_code"].astype(int).to_numpy()
            y_in_va = fold.inner_val_df["target_direction_code"].astype(int).to_numpy()
            y_out_tr = fold.outer_train_df["target_direction_code"].astype(int).to_numpy()
            y_out_ev = fold.outer_eval_df["target_direction_code"].astype(int).to_numpy()

            p_in_va, p_out_ev, _ = fit_best_model_and_predict(
                family="xgboost",
                cfg=xgb_cfg,
                X_inner_tr=X_in_tr,
                y_inner_tr=y_in_tr,
                X_inner_va=X_in_va,
                y_inner_va=y_in_va,
                X_outer_tr=X_out_tr,
                y_outer_tr=y_out_tr,
                X_outer_ev=X_out_ev,
                seed=seed + fold.fold_id,
            )

            cal = TemperatureScalingCalibrator().fit(p_in_va, y_in_va)
            p_out_cal = cal.transform(p_out_ev)
            preds = np.argmax(p_out_cal, axis=1)
            m = evaluate_classification(y_out_ev, preds, p_out_cal)
            fold_metrics.append(
                {
                    "fold": fold.fold_id,
                    "eval_dates": fold.metadata["outer_eval_dates"],
                    "samples": m["sample_count"],
                    "accuracy": m["accuracy"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "macro_f1": m["macro_f1"],
                    "log_loss": m["log_loss"],
                }
            )
            all_y.append(y_out_ev)
            all_p.append(p_out_cal)

        y_pool = np.concatenate(all_y)
        p_pool = np.vstack(all_p)
        pred_pool = np.argmax(p_pool, axis=1)
        pooled = evaluate_classification(y_pool, pred_pool, p_pool)

        results[grp_name] = {
            "feature_count": len(feat_cols),
            "pooled_outer_samples": int(len(y_pool)),
            "pooled_accuracy": pooled["accuracy"],
            "pooled_balanced_accuracy": pooled["balanced_accuracy"],
            "pooled_macro_f1": pooled["macro_f1"],
            "pooled_log_loss": pooled["log_loss"],
            "pooled_per_class": pooled["per_class"],
            "mean_fold_macro_f1": round(float(np.mean([f["macro_f1"] for f in fold_metrics])), 4),
            "std_fold_macro_f1": round(float(np.std([f["macro_f1"] for f in fold_metrics])), 4),
            "mean_fold_log_loss": round(float(np.mean([f["log_loss"] for f in fold_metrics])), 4),
            "folds": fold_metrics,
        }

    return results


def evaluate_period_sector_class_breakdown(
    eval_df: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    fold_ids: np.ndarray,
) -> Dict[str, Any]:
    """Compute granular breakdown by outer fold/period, sector, and class."""
    preds = np.argmax(probs, axis=1)
    work = eval_df.reset_index(drop=True).copy()
    work["_y"] = y_true
    work["_p"] = preds
    work["_fold"] = fold_ids
    work["_year"] = pd.to_datetime(work["trading_date"]).dt.year.astype(str)

    overall = evaluate_classification(y_true, preds, probs)

    by_period = {}
    for yr, g in work.groupby("_year"):
        if len(g) < 50:
            continue
        idx = g.index.to_numpy()
        m = evaluate_classification(y_true[idx], preds[idx], probs[idx])
        by_period[str(yr)] = {
            "samples": m["sample_count"],
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
            "macro_f1": m["macro_f1"],
            "log_loss": m["log_loss"],
        }

    by_sector = {}
    if "sector_canonical" in work.columns:
        for sec, g in work.groupby("sector_canonical"):
            if len(g) < 200:
                continue
            idx = g.index.to_numpy()
            m = evaluate_classification(y_true[idx], preds[idx], probs[idx])
            by_sector[str(sec)] = {
                "samples": m["sample_count"],
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "macro_f1": m["macro_f1"],
                "log_loss": m["log_loss"],
            }

    return {
        "overall": {
            "samples": overall["sample_count"],
            "accuracy": overall["accuracy"],
            "balanced_accuracy": overall["balanced_accuracy"],
            "macro_f1": overall["macro_f1"],
            "log_loss": overall["log_loss"],
            "per_class": overall["per_class"],
            "confusion_matrix": overall["confusion_matrix"],
        },
        "by_year": by_period,
        "by_sector": dict(sorted(by_sector.items(), key=lambda kv: kv[1]["samples"], reverse=True)),
    }


def evaluate_selective_predictions_and_trading(
    inner_val_probs_all: np.ndarray,
    y_inner_val_all: np.ndarray,
    outer_eval_df: pd.DataFrame,
    outer_eval_probs: np.ndarray,
    y_outer_eval: np.ndarray,
    indices_df: pd.DataFrame,
    model_name: str,
) -> Dict[str, Any]:
    """Step 7: Select confidence thresholds strictly on inner validation; assess on outer folds with date-block CIs."""
    max_p_val = np.max(inner_val_probs_all, axis=1)
    pred_val = np.argmax(inner_val_probs_all, axis=1)
    bull_p_val = inner_val_probs_all[:, 2]

    max_p_out = np.max(outer_eval_probs, axis=1)
    pred_out = np.argmax(outer_eval_probs, axis=1)
    bull_p_out = outer_eval_probs[:, 2]

    # Candidate confidence thresholds evaluated strictly on inner validation
    candidate_thresholds = [0.36, 0.40, 0.44, 0.48, 0.52, 0.56, 0.60]
    val_grid = []
    chosen_any_tau = 0.44
    best_val_any_score = -1.0

    for tau in candidate_thresholds:
        mask = max_p_val >= tau
        cov = float(mask.mean())
        cnt = int(mask.sum())
        if cnt < 50:
            val_grid.append({"threshold": tau, "val_signals": cnt, "val_coverage_pct": round(cov * 100.0, 2), "val_precision_acc": None, "val_macro_f1": None})
            continue
        acc = float(accuracy_score(y_inner_val_all[mask], pred_val[mask]))
        mf1 = float(f1_score(y_inner_val_all[mask], pred_val[mask], average="macro", zero_division=0))
        val_grid.append(
            {
                "threshold": tau,
                "val_signals": cnt,
                "val_coverage_pct": round(cov * 100.0, 2),
                "val_precision_acc": round(acc, 4),
                "val_macro_f1": round(mf1, 4),
            }
        )
        # Select highest-precision threshold with at least 10% validation coverage
        if cov >= 0.10 and acc > best_val_any_score:
            best_val_any_score = acc
            chosen_any_tau = tau

    # Evaluate every threshold on outer assessment data with 20-session date-block bootstrap 95% CIs
    outer_selective_rows = []
    dates_series = outer_eval_df["trading_date"].reset_index(drop=True)
    for tau in candidate_thresholds:
        mask = max_p_out >= tau
        cnt = int(mask.sum())
        cov = float(mask.mean())
        if cnt < 20:
            outer_selective_rows.append(
                {
                    "threshold": tau,
                    "selected_by_inner_val": bool(tau == chosen_any_tau),
                    "signals": cnt,
                    "coverage_pct": round(cov * 100.0, 2),
                    "overall_precision_acc": None,
                    "ci95_precision_acc": None,
                    "bullish_precision": None,
                    "bullish_recall": None,
                    "bearish_precision": None,
                    "bearish_recall": None,
                }
            )
            continue

        def _sel_acc(idx: np.ndarray, _tau: float = tau) -> float:
            m_b = max_p_out[idx] >= _tau
            if m_b.sum() == 0:
                return float("nan")
            return float(np.mean(pred_out[idx][m_b] == y_outer_eval[idx][m_b]))

        ci = date_block_bootstrap_ci(dates_series, _sel_acc, block_trading_days=20, n_bootstrap=400, random_state=42)

        # Bullish & Bearish selective precision and recall (relative to all true Bullish / Bearish in outer eval)
        bull_sel = mask & (pred_out == 2)
        bear_sel = mask & (pred_out == 0)
        n_true_bull = max(int((y_outer_eval == 2).sum()), 1)
        n_true_bear = max(int((y_outer_eval == 0).sum()), 1)

        bull_prec = round(float(np.mean(y_outer_eval[bull_sel] == 2)), 4) if bull_sel.sum() > 0 else None
        bull_rec = round(float((y_outer_eval[bull_sel] == 2).sum() / n_true_bull), 4)
        bear_prec = round(float(np.mean(y_outer_eval[bear_sel] == 0)), 4) if bear_sel.sum() > 0 else None
        bear_rec = round(float((y_outer_eval[bear_sel] == 0).sum() / n_true_bear), 4)

        outer_selective_rows.append(
            {
                "threshold": tau,
                "selected_by_inner_val": bool(tau == chosen_any_tau),
                "signals": cnt,
                "coverage_pct": round(cov * 100.0, 2),
                "overall_precision_acc": ci["point"],
                "ci95_precision_acc": [ci["ci_low"], ci["ci_high"]],
                "date_blocks_20d": ci["n_blocks"],
                "bullish_signals": int(bull_sel.sum()),
                "bullish_precision": bull_prec,
                "bullish_recall": bull_rec,
                "bearish_signals": int(bear_sel.sum()),
                "bearish_precision": bear_prec,
                "bearish_recall": bear_rec,
            }
        )

    # Select bullish trading probability threshold strictly on inner validation (min 5% bullish coverage)
    best_bull_tau = 0.44
    best_bull_val_prec = -1.0
    for tau in [0.38, 0.42, 0.46, 0.50, 0.55]:
        bm = (pred_val == 2) & (bull_p_val >= tau)
        if bm.mean() >= 0.05 and bm.sum() >= 50:
            prec = float(np.mean(y_inner_val_all[bm] == 2))
            if prec > best_bull_val_prec:
                best_bull_val_prec = prec
                best_bull_tau = tau

    # Run executable next-session (open[t+1]) selective trading evaluation on outer assessment folds
    bt_open = ProvisionalSignalBacktester(
        execution_price_col="next_session_open",
        brokerage_bps_per_side=25.0,
        slippage_bps_per_side=10.0,
        holding_sessions=20,
        max_positions=10,
        min_bullish_prob=best_bull_tau,
        min_expected_return_pct=-999.0,  # Pure classification probability gating (no separate regressor)
    )
    _, _, bt_metrics = bt_open.run(
        eval_df=outer_eval_df,
        pred_direction_code=pred_out,
        pred_bullish_prob=bull_p_out,
        pred_expected_return_pct=np.ones(len(outer_eval_df)),
        indices_df=indices_df,
        strategy_name=f"{model_name}_selective_tau_{best_bull_tau:.2f}",
    )

    return {
        "model_name": model_name,
        "validation_selected_overall_threshold": chosen_any_tau,
        "validation_selected_bullish_trading_threshold": best_bull_tau,
        "validation_threshold_grid": val_grid,
        "outer_assessment_selective_table": outer_selective_rows,
        "selective_executable_trading_backtest": bt_metrics,
        "calibration_caveat": (
            "A predicted probability of p (e.g. 0.55 or 0.80) is NOT proof of p*100% empirical correctness. "
            "All outer precision values are reported with 20-trading-session date-block bootstrap 95% confidence intervals."
        ),
    }


def run_exploratory_alternative_targets(
    full_panel: pd.DataFrame,
    indices_df: pd.DataFrame,
    xgb_cfg: Dict[str, Any],
    feature_cols: List[str],
    seed: int = 42,
) -> Dict[str, Any]:
    """Step 6 (Separate Exploratory Tasks): Test alternative targets WITHOUT claiming primary improvement.

    Exploratory E1: 20-session Market-Relative Excess Return (`stock_ret_20d - kse100_ret_20d`, +/-3%).
    Exploratory E2: 60-session Raw Return (`(close[t+60]/close[t]-1)*100`, +/-5%).
    """
    out: Dict[str, Any] = {
        "disclaimer": (
            "EXPLORATORY DIAGNOSTICS ONLY: These alternative labels are NOT comparable to the primary "
            "20-session +/-3% raw-return target and are NOT used to claim improvement on the primary task."
        )
    }

    # --- Exploratory E1: 20-session Market-Relative Excess Return ---
    idx = indices_df.copy()
    idx["trading_date"] = pd.to_datetime(idx["trading_date"]).dt.strftime("%Y-%m-%d")
    idx = idx.sort_values("trading_date").drop_duplicates("trading_date", keep="last").reset_index(drop=True)
    idx_close_map = dict(zip(idx["trading_date"], pd.to_numeric(idx["close"], errors="coerce")))

    e1_df = full_panel[full_panel["is_eligible_common_clean"]].copy().reset_index(drop=True)
    idx_t = e1_df["trading_date"].map(idx_close_map)
    idx_t20 = e1_df["target_end_date"].map(idx_close_map)
    kse_fwd_20d = ((idx_t20 / idx_t) - 1.0) * 100.0
    e1_df["excess_ret_20d_pct"] = e1_df["target_return_20d_pct"] - kse_fwd_20d
    e1_df = e1_df.dropna(subset=["excess_ret_20d_pct"]).copy().reset_index(drop=True)
    codes_e1, _ = assign_direction_labels(e1_df["excess_ret_20d_pct"], bearish_threshold=-3.0, bullish_threshold=3.0)
    e1_df["target_direction_code"] = codes_e1.astype(int)

    folds_e1 = build_nested_expanding_folds(e1_df, n_outer_folds=4)
    y_all_e1, p_all_e1, p_freq_e1 = [], [], []
    for fold in folds_e1:
        prep_in = TrainOnlyPreprocessor(feature_names=feature_cols, impute_missing=False, clip_quantiles=(0.005, 0.995))
        X_in_tr = prep_in.fit_transform(fold.inner_train_df)
        X_in_va = prep_in.transform(fold.inner_val_df)
        prep_out = TrainOnlyPreprocessor(feature_names=feature_cols, impute_missing=False, clip_quantiles=(0.005, 0.995))
        X_out_tr = prep_out.fit_transform(fold.outer_train_df)
        X_out_ev = prep_out.transform(fold.outer_eval_df)

        y_in_tr = fold.inner_train_df["target_direction_code"].to_numpy()
        y_in_va = fold.inner_val_df["target_direction_code"].to_numpy()
        y_out_tr = fold.outer_train_df["target_direction_code"].to_numpy()
        y_out_ev = fold.outer_eval_df["target_direction_code"].to_numpy()

        p_va, p_ev, _ = fit_best_model_and_predict(
            "xgboost", xgb_cfg, X_in_tr, y_in_tr, X_in_va, y_in_va, X_out_tr, y_out_tr, X_out_ev, seed=seed + fold.fold_id
        )
        cal = TemperatureScalingCalibrator().fit(p_va, y_in_va)
        p_ev_cal = cal.transform(p_ev)
        priors = np.bincount(y_out_tr, minlength=3).astype(float)
        priors /= priors.sum()

        y_all_e1.append(y_out_ev)
        p_all_e1.append(p_ev_cal)
        p_freq_e1.append(np.tile(priors, (len(y_out_ev), 1)))

    y_e1 = np.concatenate(y_all_e1)
    p_e1 = np.vstack(p_all_e1)
    pf_e1 = np.vstack(p_freq_e1)
    m_e1 = evaluate_classification(y_e1, np.argmax(p_e1, axis=1), p_e1)
    mf_e1 = evaluate_classification(y_e1, np.argmax(pf_e1, axis=1), pf_e1)
    out["exploratory_e1_market_relative_excess_20d_3pct"] = {
        "target_definition": "stock_ret_20d - kse100_ret_20d, +/-3% 3-class",
        "outer_samples": int(len(y_e1)),
        "xgb_combined": {
            "accuracy": m_e1["accuracy"],
            "balanced_accuracy": m_e1["balanced_accuracy"],
            "macro_f1": m_e1["macro_f1"],
            "log_loss": m_e1["log_loss"],
        },
        "historical_frequency_baseline": {
            "accuracy": mf_e1["accuracy"],
            "macro_f1": mf_e1["macro_f1"],
            "log_loss": mf_e1["log_loss"],
        },
    }

    # --- Exploratory E2: 60-session Raw Return (+/-5% 3-class) ---
    e2_work = full_panel.sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)
    grp = e2_work.groupby("effective_ticker", sort=False)
    e2_work["fwd_close_60d"] = grp["close"].shift(-60)
    e2_work["target_end_date"] = grp["trading_date"].shift(-60)
    e2_work["ret_60d_pct"] = ((e2_work["fwd_close_60d"] / e2_work["close"].replace(0, np.nan)) - 1.0) * 100.0
    e2_df = e2_work[
        (e2_work["is_eligible_common_clean"]) & e2_work["ret_60d_pct"].notna() & (e2_work["ret_60d_pct"].abs() < 150.0)
    ].copy()
    e2_df = e2_df.sort_values(["trading_date", "effective_ticker"]).reset_index(drop=True)
    codes_e2, _ = assign_direction_labels(e2_df["ret_60d_pct"], bearish_threshold=-5.0, bullish_threshold=5.0)
    e2_df["target_direction_code"] = codes_e2.astype(int)

    folds_e2 = build_nested_expanding_folds(e2_df, n_outer_folds=4, purge_sessions=60, embargo_sessions=5)
    y_all_e2, p_all_e2, p_freq_e2 = [], [], []
    for fold in folds_e2:
        prep_in = TrainOnlyPreprocessor(feature_names=feature_cols, impute_missing=False, clip_quantiles=(0.005, 0.995))
        X_in_tr = prep_in.fit_transform(fold.inner_train_df)
        X_in_va = prep_in.transform(fold.inner_val_df)
        prep_out = TrainOnlyPreprocessor(feature_names=feature_cols, impute_missing=False, clip_quantiles=(0.005, 0.995))
        X_out_tr = prep_out.fit_transform(fold.outer_train_df)
        X_out_ev = prep_out.transform(fold.outer_eval_df)

        y_in_tr = fold.inner_train_df["target_direction_code"].to_numpy()
        y_in_va = fold.inner_val_df["target_direction_code"].to_numpy()
        y_out_tr = fold.outer_train_df["target_direction_code"].to_numpy()
        y_out_ev = fold.outer_eval_df["target_direction_code"].to_numpy()

        p_va, p_ev, _ = fit_best_model_and_predict(
            "xgboost", xgb_cfg, X_in_tr, y_in_tr, X_in_va, y_in_va, X_out_tr, y_out_tr, X_out_ev, seed=seed + fold.fold_id
        )
        cal = TemperatureScalingCalibrator().fit(p_va, y_in_va)
        p_ev_cal = cal.transform(p_ev)
        priors = np.bincount(y_out_tr, minlength=3).astype(float)
        priors /= priors.sum()

        y_all_e2.append(y_out_ev)
        p_all_e2.append(p_ev_cal)
        p_freq_e2.append(np.tile(priors, (len(y_out_ev), 1)))

    if y_all_e2:
        y_e2 = np.concatenate(y_all_e2)
        p_e2 = np.vstack(p_all_e2)
        pf_e2 = np.vstack(p_freq_e2)
        m_e2 = evaluate_classification(y_e2, np.argmax(p_e2, axis=1), p_e2)
        mf_e2 = evaluate_classification(y_e2, np.argmax(pf_e2, axis=1), pf_e2)
        out["exploratory_e2_horizon_60d_raw_5pct"] = {
            "target_definition": "60-session raw return, +/-5% 3-class (60+5 session purged)",
            "outer_samples": int(len(y_e2)),
            "xgb_combined": {
                "accuracy": m_e2["accuracy"],
                "balanced_accuracy": m_e2["balanced_accuracy"],
                "macro_f1": m_e2["macro_f1"],
                "log_loss": m_e2["log_loss"],
            },
            "historical_frequency_baseline": {
                "accuracy": mf_e2["accuracy"],
                "macro_f1": mf_e2["macro_f1"],
                "log_loss": mf_e2["log_loss"],
            },
        }

    return out
