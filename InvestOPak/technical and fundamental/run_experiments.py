"""Master Reproducible Experiment Runner for InvestOPak Module 1 (Module 0 v1.0.1).

Executes Phases 2 through 10 end-to-end with strict scientific integrity:
- Read-only Module 0 v1.0.1 ingestion & PIT verification.
- 20-trading-session RAW-PRICE RETURN targets with discontinuity/suspension audit.
- Identical Common Eligible Clean Cohort for Experiments A (Technical), B (Fundamental),
  and C (Combined), plus optional separate Full-Sample Technical-Only cohort.
- Synchronized chronological purged Train / Val / Test split + 4-Fold Expanding Walk-Forward CV.
- Strictly train-only preprocessing and validation-only hyperparameter selection & calibration.
- Untouched final chronological test evaluation vs 6 simple baselines.
- Exact TreeSHAP explainability (global + local + Technical vs Fundamental attribution).
- Provisional next-session financial signal backtest vs KSE-100 benchmark.

Usage:
    python "module 1 technical and fundamental/run_experiments.py"
"""
from __future__ import annotations

import datetime
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import settings
from data_sources.module0_loader import Module0ReadOnlyLoader
from evaluation.metrics import (
    TemperatureScalingCalibrator,
    build_validation_confidence_table,
    evaluate_classification,
    evaluate_regression,
    evaluate_subgroups,
)
from evaluation.provisional_backtest import ProvisionalSignalBacktester
from evaluation.walk_forward import WalkForwardSplitter
from explainability.shap_explainer import ShapExplainerEngine
from features.dataset_builder_v101 import (
    COMBINED_FEATURES_V101,
    FUNDAMENTAL_FEATURES_V101,
    TECHNICAL_FEATURES_V101,
    TrainOnlyPreprocessor,
    assert_no_target_leakage,
    assign_direction_labels,
    build_supervised_dataset_v101,
)
from models.baselines import (
    HistoricalFrequencyBaseline,
    HistoricalMeanBaseline,
    MajorityClassBaseline,
    MomentumDirectionBaseline,
    MomentumPersistenceBaseline,
    ZeroReturnBaseline,
)
from models.classifier import XGBoostDirectionClassifier
from models.model_registry import ModelBundle, ModelRegistry
from models.regressor import XGBoostReturnRegressor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("investopak.module1.run_experiments")


# Principled, regularized hyperparameter candidates evaluated ONLY on chronological validation
CLF_CANDIDATE_GRID: List[Dict[str, Any]] = [
    {
        "name": "reg_shallow_d3",
        "max_depth": 3,
        "learning_rate": 0.03,
        "min_child_weight": 30,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "n_estimators": 400,
        "early_stopping_rounds": 25,
    },
    {
        "name": "balanced_d4",
        "max_depth": 4,
        "learning_rate": 0.03,
        "min_child_weight": 20,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.5,
        "reg_lambda": 5.0,
        "n_estimators": 400,
        "early_stopping_rounds": 25,
    },
    {
        "name": "strong_reg_d4",
        "max_depth": 4,
        "learning_rate": 0.05,
        "min_child_weight": 50,
        "subsample": 0.75,
        "colsample_bytree": 0.75,
        "reg_alpha": 2.0,
        "reg_lambda": 15.0,
        "n_estimators": 400,
        "early_stopping_rounds": 25,
    },
    {
        "name": "moderate_d5",
        "max_depth": 5,
        "learning_rate": 0.03,
        "min_child_weight": 35,
        "subsample": 0.80,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 10.0,
        "n_estimators": 400,
        "early_stopping_rounds": 25,
    },
]

REG_CANDIDATE_GRID: List[Dict[str, Any]] = [
    {
        "name": "reg_shallow_d3",
        "max_depth": 3,
        "learning_rate": 0.03,
        "min_child_weight": 30,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 1.0,
        "reg_lambda": 15.0,
        "n_estimators": 400,
        "early_stopping_rounds": 25,
    },
    {
        "name": "balanced_d4",
        "max_depth": 4,
        "learning_rate": 0.03,
        "min_child_weight": 25,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.5,
        "reg_lambda": 10.0,
        "n_estimators": 400,
        "early_stopping_rounds": 25,
    },
    {
        "name": "heavy_shrink_d3",
        "max_depth": 3,
        "learning_rate": 0.02,
        "min_child_weight": 60,
        "subsample": 0.75,
        "colsample_bytree": 0.75,
        "reg_alpha": 3.0,
        "reg_lambda": 25.0,
        "n_estimators": 400,
        "early_stopping_rounds": 25,
    },
    {
        "name": "moderate_d5",
        "max_depth": 5,
        "learning_rate": 0.03,
        "min_child_weight": 40,
        "subsample": 0.80,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 15.0,
        "n_estimators": 400,
        "early_stopping_rounds": 25,
    },
]


def _make_clf_params(cfg: Dict[str, Any]) -> Dict[str, Any]:
    p = {k: v for k, v in cfg.items() if k != "name"}
    p.update(
        {
            "objective": "multi:softprob",
            "num_class": 3,
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "random_state": settings.RANDOM_STATE,
            "n_jobs": -1,
        }
    )
    return p


def _make_reg_params(cfg: Dict[str, Any]) -> Dict[str, Any]:
    p = {k: v for k, v in cfg.items() if k != "name"}
    p.update(
        {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "random_state": settings.RANDOM_STATE,
            "n_jobs": -1,
        }
    )
    return p


def evaluate_all_baselines(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Fit all 6 simple baselines strictly on train_df and evaluate on untouched test_df."""
    y_tr_cls = train_df["target_direction_code"].astype(int).values
    y_te_cls = test_df["target_direction_code"].astype(int).values
    y_tr_reg = train_df["target_return_20d_pct"].astype(float).values
    y_te_reg = test_df["target_return_20d_pct"].astype(float).values

    # Convert Module 0 decimal ret_20d to percentage points for momentum baselines
    ret20_tr_pct = pd.to_numeric(train_df["ret_20d"], errors="coerce").fillna(0.0).values * 100.0
    ret20_te_pct = pd.to_numeric(test_df["ret_20d"], errors="coerce").fillna(0.0).values * 100.0

    maj = MajorityClassBaseline().fit(y_tr_cls)
    freq = HistoricalFrequencyBaseline().fit(y_tr_cls)
    mom_cls = MomentumDirectionBaseline().fit(ret20_tr_pct, y_tr_cls)

    zero_r = ZeroReturnBaseline().fit(y_tr_reg)
    mean_r = HistoricalMeanBaseline().fit(y_tr_reg)
    mom_r = MomentumPersistenceBaseline().fit(ret20_tr_pct, y_tr_reg)

    return {
        "classification": {
            "majority_class": evaluate_classification(
                y_te_cls, maj.predict(len(y_te_cls)), maj.predict_proba(len(y_te_cls))
            ),
            "historical_frequency": evaluate_classification(
                y_te_cls, freq.predict(len(y_te_cls)), freq.predict_proba(len(y_te_cls))
            ),
            "momentum_20d": evaluate_classification(
                y_te_cls, mom_cls.predict(ret20_te_pct), mom_cls.predict_proba(ret20_te_pct)
            ),
        },
        "regression": {
            "zero_return": evaluate_regression(y_te_reg, zero_r.predict(len(y_te_reg))),
            "historical_mean": evaluate_regression(y_te_reg, mean_r.predict(len(y_te_reg))),
            "momentum_persistence": evaluate_regression(y_te_reg, mom_r.predict(ret20_te_pct)),
        },
        "fitted_baseline_params": {
            "majority_class_code": int(maj.majority_class),
            "train_class_priors": [round(float(x), 4) for x in freq.priors],
            "train_mean_return_20d_pct": round(float(mean_r.mean_return), 4),
            "momentum_ols_intercept": round(float(mom_r.intercept), 4),
            "momentum_ols_slope": round(float(mom_r.slope), 4),
        },
    }


def tune_and_train_experiment(
    exp_key: str,
    exp_label: str,
    feature_names: List[str],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    split_meta: Dict[str, Any],
    registry: ModelRegistry,
    indices_df: pd.DataFrame,
    flagged_test_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Train tuned XGBoost Classifier & Regressor with train-only preprocessing & val-only calibration."""
    t0 = time.time()
    assert_no_target_leakage(feature_names)
    logger.info("=== Running %s (%d features) ===", exp_label, len(feature_names))

    # 1. Fit preprocessor strictly on training partition ONLY
    prep = TrainOnlyPreprocessor(feature_names=feature_names, impute_missing=False, clip_quantiles=(0.005, 0.995))
    X_train = prep.fit_transform(train_df)
    X_val = prep.transform(val_df)
    X_test = prep.transform(test_df)

    y_train_cls = train_df["target_direction_code"].astype(int)
    y_val_cls = val_df["target_direction_code"].astype(int)
    y_test_cls = test_df["target_direction_code"].astype(int)

    y_train_reg = train_df["target_return_20d_pct"].astype(float)
    y_val_reg = val_df["target_return_20d_pct"].astype(float)
    y_test_reg = test_df["target_return_20d_pct"].astype(float)

    # 2. Validation-only hyperparameter tuning for Classifier (selection metric: val log_loss)
    clf_search_log: List[Dict[str, Any]] = []
    best_clf: Optional[XGBoostDirectionClassifier] = None
    best_clf_cfg: Dict[str, Any] = {}
    best_clf_val_ll = float("inf")

    for cfg in CLF_CANDIDATE_GRID:
        params = _make_clf_params(cfg)
        cand = XGBoostDirectionClassifier(params=params)
        cand.fit(X_train, y_train_cls, eval_set=[(X_val, y_val_cls)], verbose=False)
        vp = cand.predict_proba(X_val)
        vpred = np.argmax(vp, axis=1)
        vm = evaluate_classification(y_val_cls.values, vpred, vp)
        ll = vm["log_loss"] if vm["log_loss"] is not None else float("inf")
        best_iter = getattr(cand.model, "best_iteration", params["n_estimators"])
        clf_search_log.append(
            {
                "config_name": cfg["name"],
                "params": params,
                "best_iteration": int(best_iter) if best_iter is not None else None,
                "val_log_loss": vm["log_loss"],
                "val_macro_f1": vm["macro_f1"],
                "val_accuracy": vm["accuracy"],
                "val_brier": vm["multiclass_brier_score"],
            }
        )
        if ll < best_clf_val_ll:
            best_clf_val_ll = ll
            best_clf = cand
            best_clf_cfg = {**params, "selected_config": cfg["name"], "best_iteration": int(best_iter) if best_iter is not None else None}

    assert best_clf is not None

    # 3. Validation-only hyperparameter tuning for Regressor (selection metric: val RMSE)
    reg_search_log: List[Dict[str, Any]] = []
    best_reg: Optional[XGBoostReturnRegressor] = None
    best_reg_cfg: Dict[str, Any] = {}
    best_reg_val_rmse = float("inf")

    for cfg in REG_CANDIDATE_GRID:
        params = _make_reg_params(cfg)
        cand = XGBoostReturnRegressor(params=params)
        cand.fit(X_train, y_train_reg, eval_set=[(X_val, y_val_reg)], verbose=False)
        vp = cand.predict(X_val)
        vm = evaluate_regression(y_val_reg.values, vp)
        best_iter = getattr(cand.model, "best_iteration", params["n_estimators"])
        reg_search_log.append(
            {
                "config_name": cfg["name"],
                "params": params,
                "best_iteration": int(best_iter) if best_iter is not None else None,
                "val_rmse": vm["rmse"],
                "val_mae": vm["mae"],
                "val_r2": vm["r2"],
            }
        )
        if vm["rmse"] < best_reg_val_rmse:
            best_reg_val_rmse = vm["rmse"]
            best_reg = cand
            best_reg_cfg = {**params, "selected_config": cfg["name"], "best_iteration": int(best_iter) if best_iter is not None else None}

    assert best_reg is not None

    # 4. Validation-only Probability Calibration & Confidence Reliability Table
    val_probs_raw = best_clf.predict_proba(X_val)
    calibrator = TemperatureScalingCalibrator().fit(val_probs_raw, y_val_cls.values)
    val_probs_cal = calibrator.transform(val_probs_raw)
    val_preds_cal = np.argmax(val_probs_cal, axis=1)
    confidence_table = build_validation_confidence_table(val_probs_cal, y_val_cls.values)

    val_cls_metrics = evaluate_classification(y_val_cls.values, val_preds_cal, val_probs_cal)
    val_reg_preds = best_reg.predict(X_val)
    val_reg_metrics = evaluate_regression(y_val_reg.values, val_reg_preds)

    # 5. Evaluate ONCE on the untouched final chronological Test set
    test_probs_raw = best_clf.predict_proba(X_test)
    test_probs_cal = calibrator.transform(test_probs_raw)
    test_preds_cls = np.argmax(test_probs_cal, axis=1)
    test_preds_reg = best_reg.predict(X_test)

    test_cls_metrics_uncal = evaluate_classification(y_test_cls.values, np.argmax(test_probs_raw, axis=1), test_probs_raw)
    test_cls_metrics = evaluate_classification(y_test_cls.values, test_preds_cls, test_probs_cal)
    test_reg_metrics = evaluate_regression(y_test_reg.values, test_preds_reg)

    subgroups = evaluate_subgroups(
        df_eval=test_df,
        y_true_cls=y_test_cls.values,
        y_pred_cls=test_preds_cls,
        y_proba=test_probs_cal,
        y_true_reg=y_test_reg.values,
        y_pred_reg=test_preds_reg,
    )

    # Optional sensitivity evaluation on test cohort INCLUDING discontinuity windows
    discontinuity_sensitivity = None
    if flagged_test_df is not None and not flagged_test_df.empty:
        X_ft = prep.transform(flagged_test_df)
        ft_p = calibrator.transform(best_clf.predict_proba(X_ft))
        ft_c = np.argmax(ft_p, axis=1)
        ft_r = best_reg.predict(X_ft)
        discontinuity_sensitivity = {
            "samples": int(len(flagged_test_df)),
            "classification": {
                "accuracy": evaluate_classification(flagged_test_df["target_direction_code"].astype(int).values, ft_c, ft_p)["accuracy"],
                "macro_f1": evaluate_classification(flagged_test_df["target_direction_code"].astype(int).values, ft_c, ft_p)["macro_f1"],
                "log_loss": evaluate_classification(flagged_test_df["target_direction_code"].astype(int).values, ft_c, ft_p)["log_loss"],
            },
            "regression": {
                "mae": evaluate_regression(flagged_test_df["target_return_20d_pct"].astype(float).values, ft_r)["mae"],
                "rmse": evaluate_regression(flagged_test_df["target_return_20d_pct"].astype(float).values, ft_r)["rmse"],
                "r2": evaluate_regression(flagged_test_df["target_return_20d_pct"].astype(float).values, ft_r)["r2"],
            },
        }

    # 6. Provisional Next-Session Financial Backtesting (open[t+1] primary + close[t+1] sensitivity)
    bt_open = ProvisionalSignalBacktester(
        execution_price_col="next_session_open",
        min_bullish_prob=0.45,
        min_expected_return_pct=0.0,
    )
    _, _, bt_open_metrics = bt_open.run(
        eval_df=test_df,
        pred_direction_code=test_preds_cls,
        pred_bullish_prob=test_probs_cal[:, 2],
        pred_expected_return_pct=test_preds_reg,
        indices_df=indices_df,
        strategy_name=f"{exp_key}_open_t1",
    )

    bt_close = ProvisionalSignalBacktester(
        execution_price_col="next_session_close",
        min_bullish_prob=0.45,
        min_expected_return_pct=0.0,
    )
    _, _, bt_close_metrics = bt_close.run(
        eval_df=test_df,
        pred_direction_code=test_preds_cls,
        pred_bullish_prob=test_probs_cal[:, 2],
        pred_expected_return_pct=test_preds_reg,
        indices_df=indices_df,
        strategy_name=f"{exp_key}_close_t1",
    )

    duration_sec = round(time.time() - t0, 2)
    universe_tickers = sorted(train_df["effective_ticker"].astype(str).unique().tolist())

    # 7. Save versioned ModelBundle + full Section 14 Manifest
    manifest_meta: Dict[str, Any] = {
        "model_type": "XGBoost Dual-Estimator (XGBClassifier + XGBRegressor)",
        "experiment": exp_label,
        "version": exp_key,
        "training_date": datetime.datetime.now(settings.PSX_TIMEZONE).isoformat(),
        "data_version": settings.MODULE0_DATA_VERSION,
        "feature_list": feature_names,
        "label_definition": {
            "horizon_trading_sessions": settings.PREDICTION_HORIZON_DAYS,
            "price_basis": "RAW_PRICE_RETURN",
            "classification_thresholds_pct": {
                "BEARISH": f"< {settings.BEARISH_THRESHOLD_PCT}%",
                "SIDEWAYS": f"[{settings.BEARISH_THRESHOLD_PCT}%, +{settings.BULLISH_THRESHOLD_PCT}%]",
                "BULLISH": f"> +{settings.BULLISH_THRESHOLD_PCT}%",
            },
            "regression_target": "expected_return_20d_pct = (close[t+20] / close[t] - 1) * 100",
        },
        "split_metadata": split_meta,
        "company_universe_count": len(universe_tickers),
        "company_universe": universe_tickers,
        "observations": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "hyperparameters": {
            "classifier": best_clf_cfg,
            "regressor": best_reg_cfg,
        },
        "calibration": calibrator.to_dict(),
        "confidence_reliability": confidence_table,
        "random_seed": settings.RANDOM_STATE,
        "training_duration_sec": duration_sec,
        "evaluation_metrics": {
            "validation": {"classification": val_cls_metrics, "regression": val_reg_metrics},
            "test": {"classification": test_cls_metrics, "regression": test_reg_metrics},
            "test_uncalibrated_classification": {
                "log_loss": test_cls_metrics_uncal["log_loss"],
                "multiclass_brier_score": test_cls_metrics_uncal["multiclass_brier_score"],
                "expected_calibration_error": test_cls_metrics_uncal["expected_calibration_error"],
            },
        },
        "provisional_backtest_open_t1": bt_open_metrics,
        "known_limitations": [
            "Targets use RAW-PRICE RETURNS because verified corporate-action-adjusted prices are unavailable across full PSX history.",
            "Fundamental coverage is sparse prior to 2021; verified PIT statements concentrate in 2021-2026.",
            "KSE-100 universe introduces survivorship bias relative to point-in-time historical constituents.",
            "Decision-support analytical estimate only; not financial advice or brokerage execution.",
        ],
    }

    bundle = ModelBundle(
        classifier=best_clf,
        regressor=best_reg,
        feature_names=feature_names,
        metadata=manifest_meta,
        preprocessor=prep,
        calibrator=calibrator,
        confidence_table=confidence_table,
    )
    bundle_dir = registry.save_bundle(bundle, exp_key, manifest_dir=settings.MANIFESTS_DIR)

    # 8. Global SHAP Explainability Summary
    explainer = ShapExplainerEngine(bundle)
    shap_global = explainer.compute_global_summary(X_test, max_samples=min(800, len(X_test)))

    plot_paths = {}
    if exp_key == "exp_c_combined_v101":
        plot_paths = explainer.generate_global_importance_plots(
            X_test.sample(n=min(600, len(X_test)), random_state=settings.RANDOM_STATE),
            output_dir=settings.PLOTS_DIR,
            prefix="v101_combined_shap",
        )

    return {
        "exp_key": exp_key,
        "exp_label": exp_label,
        "bundle_dir": str(bundle_dir),
        "feature_count": len(feature_names),
        "training_duration_sec": duration_sec,
        "hyperparameter_search": {
            "classifier_candidates": clf_search_log,
            "regressor_candidates": reg_search_log,
            "selected_classifier": best_clf_cfg,
            "selected_regressor": best_reg_cfg,
        },
        "calibration": calibrator.to_dict(),
        "confidence_reliability": confidence_table,
        "validation_metrics": {
            "classification": val_cls_metrics,
            "regression": val_reg_metrics,
        },
        "test_metrics": {
            "classification": test_cls_metrics,
            "classification_uncalibrated": {
                "log_loss": test_cls_metrics_uncal["log_loss"],
                "multiclass_brier_score": test_cls_metrics_uncal["multiclass_brier_score"],
                "expected_calibration_error": test_cls_metrics_uncal["expected_calibration_error"],
            },
            "regression": test_reg_metrics,
        },
        "subgroups": subgroups,
        "discontinuity_sensitivity": discontinuity_sensitivity,
        "provisional_backtest": {
            "open_t1": bt_open_metrics,
            "close_t1": bt_close_metrics,
        },
        "shap_global": shap_global,
        "plot_paths": plot_paths,
        "test_predictions_arrays": {
            "pred_cls": test_preds_cls,
            "prob_bear": test_probs_cal[:, 0],
            "prob_side": test_probs_cal[:, 1],
            "prob_bull": test_probs_cal[:, 2],
            "pred_reg": test_preds_reg,
        },
        "bundle": bundle,
        "explainer": explainer,
    }


def run_walk_forward_robustness(
    common_df: pd.DataFrame,
    experiment_specs: Dict[str, Tuple[List[str], Dict[str, Any], Dict[str, Any]]],
    n_folds: int = 4,
) -> Dict[str, Any]:
    """Run 4-fold expanding-window purged walk-forward CV across A, B, and C."""
    splitter = WalkForwardSplitter(
        purge_window_days=settings.PURGE_WINDOW_DAYS,
        embargo_days=settings.EMBARGO_DAYS,
    )
    folds = splitter.generate_expanding_folds(common_df, n_folds=n_folds, min_train_fraction=0.40)
    results: Dict[str, Any] = {"n_folds": len(folds), "experiments": {}}

    for exp_key, (feat_names, clf_cfg, reg_cfg) in experiment_specs.items():
        fold_records: List[Dict[str, Any]] = []
        # Strip early stopping for fixed-iteration walk-forward evaluation (use selected best_iteration)
        clf_p = {k: v for k, v in clf_cfg.items() if k not in ("selected_config", "best_iteration", "early_stopping_rounds")}
        clf_p["n_estimators"] = max(30, int(clf_cfg.get("best_iteration") or 120))
        reg_p = {k: v for k, v in reg_cfg.items() if k not in ("selected_config", "best_iteration", "early_stopping_rounds")}
        reg_p["n_estimators"] = max(30, int(reg_cfg.get("best_iteration") or 120))

        for tr_df, ev_df, fmeta in folds:
            prep = TrainOnlyPreprocessor(feature_names=feat_names, impute_missing=False, clip_quantiles=(0.005, 0.995))
            X_tr = prep.fit_transform(tr_df)
            X_ev = prep.transform(ev_df)
            y_tr_c = tr_df["target_direction_code"].astype(int)
            y_ev_c = ev_df["target_direction_code"].astype(int)
            y_tr_r = tr_df["target_return_20d_pct"].astype(float)
            y_ev_r = ev_df["target_return_20d_pct"].astype(float)

            clf = XGBoostDirectionClassifier(params=clf_p).fit(X_tr, y_tr_c, verbose=False)
            reg = XGBoostReturnRegressor(params=reg_p).fit(X_tr, y_tr_r, verbose=False)

            ev_p = clf.predict_proba(X_ev)
            ev_c = np.argmax(ev_p, axis=1)
            ev_r = reg.predict(X_ev)

            cm = evaluate_classification(y_ev_c.values, ev_c, ev_p)
            rm = evaluate_regression(y_ev_r.values, ev_r)
            zero_rm = evaluate_regression(y_ev_r.values, np.zeros(len(y_ev_r)))

            fold_records.append(
                {
                    **fmeta,
                    "accuracy": cm["accuracy"],
                    "macro_f1": cm["macro_f1"],
                    "weighted_f1": cm["weighted_f1"],
                    "log_loss": cm["log_loss"],
                    "brier": cm["multiclass_brier_score"],
                    "mae": rm["mae"],
                    "rmse": rm["rmse"],
                    "r2": rm["r2"],
                    "zero_baseline_rmse": zero_rm["rmse"],
                }
            )

        summary = {
            "mean_accuracy": round(float(np.mean([r["accuracy"] for r in fold_records])), 4),
            "std_accuracy": round(float(np.std([r["accuracy"] for r in fold_records])), 4),
            "mean_macro_f1": round(float(np.mean([r["macro_f1"] for r in fold_records])), 4),
            "std_macro_f1": round(float(np.std([r["macro_f1"] for r in fold_records])), 4),
            "mean_log_loss": round(float(np.mean([r["log_loss"] for r in fold_records if r["log_loss"] is not None])), 4),
            "mean_mae": round(float(np.mean([r["mae"] for r in fold_records])), 4),
            "std_mae": round(float(np.std([r["mae"] for r in fold_records])), 4),
            "mean_rmse": round(float(np.mean([r["rmse"] for r in fold_records])), 4),
            "std_rmse": round(float(np.std([r["rmse"] for r in fold_records])), 4),
            "mean_r2": round(float(np.mean([r["r2"] for r in fold_records])), 4),
            "std_r2": round(float(np.std([r["r2"] for r in fold_records])), 4),
            "folds_beating_zero_rmse": int(sum(r["rmse"] < r["zero_baseline_rmse"] for r in fold_records)),
        }
        results["experiments"][exp_key] = {"summary": summary, "folds": fold_records}

    return results


def run_validation_sensitivity_studies(
    full_panel: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    selected_clf_cfg: Dict[str, Any],
    selected_reg_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Validation-only sensitivity checks (NEVER touches final test set):
    1. Classification threshold sensitivity: +/-2%, +/-3%, +/-5% on Combined model.
    2. Fundamental max-staleness sensitivity: 180d, 270d, 365d, 400d on Combined model.
    """
    clf_p = {k: v for k, v in selected_clf_cfg.items() if k not in ("selected_config", "best_iteration", "early_stopping_rounds")}
    clf_p["n_estimators"] = max(40, int(selected_clf_cfg.get("best_iteration") or 120))
    reg_p = {k: v for k, v in selected_reg_cfg.items() if k not in ("selected_config", "best_iteration", "early_stopping_rounds")}
    reg_p["n_estimators"] = max(40, int(selected_reg_cfg.get("best_iteration") or 120))

    prep = TrainOnlyPreprocessor(feature_names=COMBINED_FEATURES_V101, impute_missing=False, clip_quantiles=(0.005, 0.995))
    X_tr = prep.fit_transform(train_df)
    X_va = prep.transform(val_df)

    # 1. Threshold sensitivity (Validation only)
    threshold_results = []
    for thr in [2.0, 3.0, 5.0]:
        y_tr_t, _ = assign_direction_labels(train_df["target_return_20d_pct"], bearish_threshold=-thr, bullish_threshold=thr)
        y_va_t, _ = assign_direction_labels(val_df["target_return_20d_pct"], bearish_threshold=-thr, bullish_threshold=thr)
        clf_t = XGBoostDirectionClassifier(params=clf_p).fit(X_tr, y_tr_t.astype(int), verbose=False)
        vp = clf_t.predict_proba(X_va)
        vc = np.argmax(vp, axis=1)
        m = evaluate_classification(y_va_t.astype(int).values, vc, vp)
        threshold_results.append(
            {
                "threshold_pct": f"+/-{thr:.0f}%",
                "val_samples": int(len(val_df)),
                "val_class_pct": m["class_distribution"]["actual_pct"],
                "val_accuracy": m["accuracy"],
                "val_macro_f1": m["macro_f1"],
                "val_log_loss": m["log_loss"],
                "val_brier": m["multiclass_brier_score"],
            }
        )

    # 2. Fundamental staleness sensitivity (Validation only)
    val_start = pd.to_datetime(val_df["trading_date"]).min()
    val_end = pd.to_datetime(val_df["trading_date"]).max()
    train_end = pd.to_datetime(train_df["trading_date"]).max()
    base_clean = full_panel[
        (full_panel["tech_cohort_status"] == "ELIGIBLE_PRIMARY")
        & (full_panel["has_verified_pit_fundamental"] == True)
    ].copy()
    base_clean["_td"] = pd.to_datetime(base_clean["trading_date"])
    base_clean["_end"] = pd.to_datetime(base_clean["target_end_date"])

    staleness_results = []
    for max_age in [180, 270, 365, 400]:
        sub = base_clean[base_clean["fund_statement_age_days"] <= float(max_age)]
        tr_s = sub[(sub["_td"] <= train_end) & (sub["_end"] < val_start)]
        va_s = sub[(sub["_td"] >= val_start) & (sub["_td"] <= val_end)]
        if len(tr_s) < 200 or len(va_s) < 50:
            continue
        p_s = TrainOnlyPreprocessor(feature_names=COMBINED_FEATURES_V101, impute_missing=False, clip_quantiles=(0.005, 0.995))
        X_trs = p_s.fit_transform(tr_s)
        X_vas = p_s.transform(va_s)
        clf_s = XGBoostDirectionClassifier(params=clf_p).fit(X_trs, tr_s["target_direction_code"].astype(int), verbose=False)
        reg_s = XGBoostReturnRegressor(params=reg_p).fit(X_trs, tr_s["target_return_20d_pct"].astype(float), verbose=False)
        vp = clf_s.predict_proba(X_vas)
        cm = evaluate_classification(va_s["target_direction_code"].astype(int).values, np.argmax(vp, axis=1), vp)
        rm = evaluate_regression(va_s["target_return_20d_pct"].astype(float).values, reg_s.predict(X_vas))
        staleness_results.append(
            {
                "max_staleness_days": max_age,
                "train_samples": int(len(tr_s)),
                "val_samples": int(len(va_s)),
                "val_accuracy": cm["accuracy"],
                "val_macro_f1": cm["macro_f1"],
                "val_log_loss": cm["log_loss"],
                "val_mae": rm["mae"],
                "val_rmse": rm["rmse"],
                "val_r2": rm["r2"],
            }
        )

    return {
        "note": "All sensitivity analyses evaluated strictly on chronological validation data; final test set untouched.",
        "threshold_sensitivity_validation": threshold_results,
        "staleness_sensitivity_validation": staleness_results,
    }


def save_calibration_plot(
    exp_results: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> str:
    """Save reliability / calibration curve plot for Exp A, B, and C on test set."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    colors = {
        "exp_a_technical_v101": "#2563eb",
        "exp_b_fundamental_v101": "#16a34a",
        "exp_c_combined_v101": "#dc2626",
    }
    for key, label in [
        ("exp_a_technical_v101", "Exp A: Technical-Only"),
        ("exp_b_fundamental_v101", "Exp B: Fundamental-Only"),
        ("exp_c_combined_v101", "Exp C: Combined"),
    ]:
        bins = exp_results[key]["test_metrics"]["classification"]["calibration_summary"]["top_label_bins"]
        xs = [b["mean_predicted_prob"] for b in bins if b["count"] >= 10]
        ys = [b["empirical_accuracy"] for b in bins if b["count"] >= 10]
        ece = exp_results[key]["test_metrics"]["classification"]["expected_calibration_error"]
        plt.plot(xs, ys, marker="o", linewidth=2, color=colors[key], label=f"{label} (ECE={ece:.4f})")

    plt.xlabel("Mean Predicted Confidence (Top-Label Probability)")
    plt.ylabel("Empirical Test Accuracy")
    plt.title("Module 1 (v1.0.1) Top-Label Calibration Curves on Untouched Test Set")
    plt.xlim(0.25, 1.0)
    plt.ylim(0.0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return str(output_path)


def generate_example_real_predictions(
    test_df: pd.DataFrame,
    bundle: ModelBundle,
    explainer: ShapExplainerEngine,
    tickers: List[str] = ["OGDC", "LUCK", "MCB", "SYS", "FFC"],
) -> List[Dict[str, Any]]:
    """Generate real local SHAP explanations on the latest untouched test observation for key PSX stocks."""
    examples = []
    for tkr in tickers:
        sub = test_df[test_df["canonical_ticker"] == tkr]
        if sub.empty:
            continue
        row = sub.iloc[[-1]]
        X_row = bundle.preprocessor.transform(row)
        raw_p = bundle.classifier.predict_proba(X_row)
        cal_p = bundle.calibrator.transform(raw_p)[0]
        exp = explainer.explain_instance(
            X_row,
            ticker=tkr,
            current_price=float(row["close"].iloc[0]),
            calibrated_probs=cal_p,
        )
        examples.append(
            {
                "ticker": tkr,
                "trading_date": str(row["trading_date"].iloc[0]),
                "close_pkr": round(float(row["close"].iloc[0]), 2),
                "actual_20d_return_pct": round(float(row["target_return_20d_pct"].iloc[0]), 2),
                "actual_direction": str(row["target_direction_label"].iloc[0]),
                "predicted_direction": exp["forecast"]["direction"].upper(),
                "probabilities": exp["forecast"]["probabilities_unit"],
                "expected_return_20d_pct": exp["forecast"]["expected_return_pct"],
                "shap_additivity_error": exp["shap_additivity_error"],
                "technical_vs_fundamental": exp["technical_vs_fundamental"],
                "top_positive_drivers": exp["top_positive_drivers"][:3],
                "top_negative_drivers": exp["top_negative_drivers"][:3],
                "narrative": exp["narrative"]["headline"],
            }
        )
    return examples


def write_markdown_report(summary: Dict[str, Any], output_path: Path) -> None:
    """Write reproducible human-readable Markdown summary report to artifacts/reports/."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exps = summary["experiments"]
    base_c = summary["baselines"]["classification"]
    base_r = summary["baselines"]["regression"]
    wf = summary["walk_forward_cv"]["experiments"]

    lines = [
        "# InvestOPak Module 1 — Technical + Fundamental ML Forecasting Report (Module 0 v1.0.1)",
        "",
        f"- **Generated At:** {summary['generated_at']}",
        f"- **Module 0 Data Version:** `{summary['data_version']}` (read-only)",
        f"- **Random Seed:** `{summary['random_seed']}`",
        f"- **Target Definition:** 20-trading-session **RAW-PRICE RETURN** (`BULLISH > +3%`, `SIDEWAYS [-3%, +3%]`, `BEARISH < -3%`)",
        f"- **Common Clean Cohort:** `{summary['dataset_audit']['common_clean_rows']:,}` rows across `{summary['dataset_audit']['common_clean_tickers']}` tickers (`{summary['dataset_audit']['common_clean_date_range'][0]}` to `{summary['dataset_audit']['common_clean_date_range'][1]}`)",
        f"- **Chronological Split (Purged 20+5 sessions):** Train=`{summary['split_metadata']['train_samples']:,}` (`{summary['split_metadata']['train_date_range'][0]}`..`{summary['split_metadata']['train_date_range'][1]}`), Val=`{summary['split_metadata']['val_samples']:,}` (`{summary['split_metadata']['val_date_range'][0]}`..`{summary['split_metadata']['val_date_range'][1]}`), Test=`{summary['split_metadata']['test_samples']:,}` (`{summary['split_metadata']['test_date_range'][0]}`..`{summary['split_metadata']['test_date_range'][1]}`)",
        "",
        "## 1. Final Comparison Table (Untouched Chronological Test Set — Common Eligible Cohort)",
        "",
        "| Experiment | Test Samples | Macro F1 | Accuracy | Log Loss | Brier | ECE | MAE (%) | RMSE (%) | R² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in [
        ("exp_a_technical_v101", "Technical-only"),
        ("exp_b_fundamental_v101", "Fundamental-only"),
        ("exp_c_combined_v101", "Combined"),
    ]:
        cm = exps[key]["test_metrics"]["classification"]
        rm = exps[key]["test_metrics"]["regression"]
        lines.append(
            f"| {label} | {cm['sample_count']:,} | {cm['macro_f1']:.4f} | {cm['accuracy']:.4f} | "
            f"{cm['log_loss']:.4f} | {cm['multiclass_brier_score']:.4f} | {cm['expected_calibration_error']:.4f} | "
            f"{rm['mae']:.4f} | {rm['rmse']:.4f} | {rm['r2']:.4f} |"
        )

    lines += [
        "",
        "## 2. Baseline Comparison (Same Untouched Test Set)",
        "",
        "| Baseline | Macro F1 | Accuracy | Log Loss | Brier | MAE (%) | RMSE (%) | R² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Majority Class | {base_c['majority_class']['macro_f1']:.4f} | {base_c['majority_class']['accuracy']:.4f} | {base_c['majority_class']['log_loss']:.4f} | {base_c['majority_class']['multiclass_brier_score']:.4f} | — | — | — |",
        f"| Historical Frequency | {base_c['historical_frequency']['macro_f1']:.4f} | {base_c['historical_frequency']['accuracy']:.4f} | {base_c['historical_frequency']['log_loss']:.4f} | {base_c['historical_frequency']['multiclass_brier_score']:.4f} | — | — | — |",
        f"| 20D Momentum Classifier | {base_c['momentum_20d']['macro_f1']:.4f} | {base_c['momentum_20d']['accuracy']:.4f} | {base_c['momentum_20d']['log_loss']:.4f} | {base_c['momentum_20d']['multiclass_brier_score']:.4f} | — | — | — |",
        f"| Zero-Return Regressor | — | — | — | — | {base_r['zero_return']['mae']:.4f} | {base_r['zero_return']['rmse']:.4f} | {base_r['zero_return']['r2']:.4f} |",
        f"| Historical Mean Regressor | — | — | — | — | {base_r['historical_mean']['mae']:.4f} | {base_r['historical_mean']['rmse']:.4f} | {base_r['historical_mean']['r2']:.4f} |",
        f"| Momentum Persistence Regressor | — | — | — | — | {base_r['momentum_persistence']['mae']:.4f} | {base_r['momentum_persistence']['rmse']:.4f} | {base_r['momentum_persistence']['r2']:.4f} |",
        "",
        "## 3. Expanding-Window 4-Fold Walk-Forward Robustness",
        "",
        "| Experiment | Mean Macro F1 (±std) | Mean Accuracy (±std) | Mean Log Loss | Mean MAE (%) | Mean RMSE (%) | Mean R² (±std) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in [
        ("exp_a_technical_v101", "Technical-only"),
        ("exp_b_fundamental_v101", "Fundamental-only"),
        ("exp_c_combined_v101", "Combined"),
    ]:
        s = wf[key]["summary"]
        lines.append(
            f"| {label} | {s['mean_macro_f1']:.4f} (±{s['std_macro_f1']:.4f}) | {s['mean_accuracy']:.4f} (±{s['std_accuracy']:.4f}) | "
            f"{s['mean_log_loss']:.4f} | {s['mean_mae']:.4f} | {s['mean_rmse']:.4f} | {s['mean_r2']:.4f} (±{s['std_r2']:.4f}) |"
        )

    lines += [
        "",
        "## 4. Provisional Next-Session Financial Signal Backtest (Raw Prices — Research Only)",
        "",
        "| Experiment | Net Return (%) | KSE-100 Return (%) | Excess vs KSE-100 (%) | Sharpe | Max DD (%) | Trades | Win Rate (%) | Turnover |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in [
        ("exp_a_technical_v101", "Technical-only"),
        ("exp_b_fundamental_v101", "Fundamental-only"),
        ("exp_c_combined_v101", "Combined"),
    ]:
        bt = exps[key]["provisional_backtest"]["open_t1"]
        kse_ret = bt["kse100_benchmark"].get("total_return_pct")
        exc = bt.get("excess_return_vs_kse100_pct")
        lines.append(
            f"| {label} | {bt['total_net_return_pct']:.2f} | {kse_ret if kse_ret is not None else 'N/A'} | "
            f"{exc if exc is not None else 'N/A'} | {bt['annualized_sharpe_ratio']:.3f} | {bt['max_drawdown_pct']:.2f} | "
            f"{bt['total_trades_executed']} | {bt['trade_win_rate_pct']:.2f} | {bt['portfolio_turnover_ratio']:.3f} |"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> Dict[str, Any]:
    t_start = time.time()
    for d in [
        settings.MODELS_V101_DIR,
        settings.MANIFESTS_DIR,
        settings.PREDICTIONS_DIR,
        settings.REPORTS_ARTIFACTS_DIR,
        settings.METRICS_DIR,
        settings.PLOTS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)

    # Phase 2: Load & verify Module 0 v1.0.1 read-only
    logger.info("Phase 2: Loading & verifying Module 0 %s read-only...", settings.MODULE0_DATA_VERSION)
    loader = Module0ReadOnlyLoader(version=settings.MODULE0_DATA_VERSION)
    readiness_audit = loader.generate_data_readiness_audit()
    (settings.METRICS_DIR / "data_readiness_v101.json").write_text(
        json.dumps(readiness_audit, indent=2, default=str), encoding="utf-8"
    )

    aligned_df = loader.load_aligned_feature_view()
    indices_df = loader.load_market_indices()
    registry_df = loader.load_company_registry()
    anomalies_df = loader.load_market_anomalies()

    # Phase 3 & 4: Construct 20-session targets, discontinuity audit, and feature cohorts
    logger.info("Phase 3-4: Building 20-session supervised dataset and cohorts...")
    full_panel, dataset_audit = build_supervised_dataset_v101(
        aligned_df=aligned_df,
        indices_df=indices_df,
        registry_df=registry_df,
        anomalies_df=anomalies_df,
    )

    common_clean = full_panel[full_panel["is_eligible_common_clean"]].copy().reset_index(drop=True)
    common_flagged = full_panel[full_panel["is_eligible_common_with_flagged"]].copy().reset_index(drop=True)
    full_tech_clean = full_panel[full_panel["is_eligible_full_technical_clean"]].copy().reset_index(drop=True)

    # Phase 5: Synchronized chronological purged Train / Val / Test split on Common Clean Cohort
    logger.info("Phase 5: Creating chronological purged Train/Val/Test split...")
    splitter = WalkForwardSplitter(
        train_ratio=settings.TRAIN_RATIO,
        val_ratio=settings.VAL_RATIO,
        test_ratio=settings.TEST_RATIO,
        purge_window_days=settings.PURGE_WINDOW_DAYS,
        embargo_days=settings.EMBARGO_DAYS,
    )
    train_df, val_df, test_df, split_meta = splitter.split_purged_chronological(common_clean)

    # Matching flagged test slice (same test date window, including discontinuity rows for sensitivity check)
    test_start_dt = pd.to_datetime(split_meta["test_date_range"][0])
    flagged_test_df = common_flagged[pd.to_datetime(common_flagged["trading_date"]) >= test_start_dt].copy().reset_index(drop=True)

    # Phase 6: Simple baselines on untouched test set
    logger.info("Phase 6: Evaluating simple classification and regression baselines...")
    baselines = evaluate_all_baselines(train_df, test_df)

    # Phase 7, 8, 9, 10: Train & evaluate Experiments A, B, and C on IDENTICAL Common Eligible Cohort
    registry = ModelRegistry(artifacts_dir=settings.MODELS_V101_DIR)

    exp_results: Dict[str, Any] = {}
    for exp_key, exp_label, feat_cols in [
        ("exp_a_technical_v101", "Experiment A: Technical-Only (Common Cohort)", TECHNICAL_FEATURES_V101),
        ("exp_b_fundamental_v101", "Experiment B: Fundamental-Only (Common Cohort)", FUNDAMENTAL_FEATURES_V101),
        ("exp_c_combined_v101", "Experiment C: Combined Technical + Fundamental (Common Cohort)", COMBINED_FEATURES_V101),
    ]:
        exp_results[exp_key] = tune_and_train_experiment(
            exp_key=exp_key,
            exp_label=exp_label,
            feature_names=feat_cols,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            split_meta=split_meta,
            registry=registry,
            indices_df=indices_df,
            flagged_test_df=flagged_test_df,
        )

    # Optional Separate Full-Sample Technical-Only Experiment (reported strictly separately per Section 6)
    logger.info("Training optional separate Full-Sample Technical-Only model (2001-2026)...")
    tr_ft, va_ft, te_ft, split_meta_ft = splitter.split_purged_chronological(full_tech_clean)
    exp_full_tech = tune_and_train_experiment(
        exp_key="exp_a_technical_full_v101",
        exp_label="Experiment A (Extended Separate Cohort): Technical-Only Full Sample",
        feature_names=TECHNICAL_FEATURES_V101,
        train_df=tr_ft,
        val_df=va_ft,
        test_df=te_ft,
        split_meta=split_meta_ft,
        registry=registry,
        indices_df=indices_df,
        flagged_test_df=None,
    )

    # Multi-fold Expanding-Window Walk-Forward Robustness across A, B, and C
    logger.info("Running 4-fold expanding-window purged walk-forward validation across A, B, C...")
    wf_specs = {
        k: (
            {
                "exp_a_technical_v101": TECHNICAL_FEATURES_V101,
                "exp_b_fundamental_v101": FUNDAMENTAL_FEATURES_V101,
                "exp_c_combined_v101": COMBINED_FEATURES_V101,
            }[k],
            exp_results[k]["hyperparameter_search"]["selected_classifier"],
            exp_results[k]["hyperparameter_search"]["selected_regressor"],
        )
        for k in ("exp_a_technical_v101", "exp_b_fundamental_v101", "exp_c_combined_v101")
    }
    walk_forward_cv = run_walk_forward_robustness(common_clean, wf_specs, n_folds=4)

    # Validation-only sensitivity studies (Thresholds +/-2/3/5% & Staleness 180/270/365/400d)
    logger.info("Running validation-only threshold and staleness sensitivity studies...")
    sensitivity = run_validation_sensitivity_studies(
        full_panel=full_panel,
        train_df=train_df,
        val_df=val_df,
        selected_clf_cfg=exp_results["exp_c_combined_v101"]["hyperparameter_search"]["selected_classifier"],
        selected_reg_cfg=exp_results["exp_c_combined_v101"]["hyperparameter_search"]["selected_regressor"],
    )

    # Calibration curve plot
    cal_plot_path = save_calibration_plot(exp_results, settings.PLOTS_DIR / "v101_calibration_curves.png")

    # Example real predictions from Combined model on untouched test set
    example_predictions = generate_example_real_predictions(
        test_df=test_df,
        bundle=exp_results["exp_c_combined_v101"]["bundle"],
        explainer=exp_results["exp_c_combined_v101"]["explainer"],
    )

    # Persist test predictions parquet for reproducibility
    pred_df = test_df[
        ["effective_ticker", "canonical_ticker", "sector_canonical", "trading_date", "close", "target_end_date", "target_return_20d_pct", "target_direction_code", "target_direction_label"]
    ].copy()
    for prefix, key in [("tech", "exp_a_technical_v101"), ("fund", "exp_b_fundamental_v101"), ("comb", "exp_c_combined_v101")]:
        arr = exp_results[key]["test_predictions_arrays"]
        pred_df[f"{prefix}_pred_dir"] = arr["pred_cls"]
        pred_df[f"{prefix}_prob_bear"] = arr["prob_bear"]
        pred_df[f"{prefix}_prob_side"] = arr["prob_side"]
        pred_df[f"{prefix}_prob_bull"] = arr["prob_bull"]
        pred_df[f"{prefix}_pred_ret_pct"] = arr["pred_reg"]
    pred_path = settings.PREDICTIONS_DIR / "test_predictions_v101.parquet"
    pred_df.to_parquet(pred_path, index=False)

    # Strip non-serializable objects before saving master summary JSON
    def _clean_exp(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("bundle", "explainer", "test_predictions_arrays")}

    # Honest comparison: Did Combined beat Technical-Only on identical test cohort?
    c_cm = exp_results["exp_c_combined_v101"]["test_metrics"]["classification"]
    a_cm = exp_results["exp_a_technical_v101"]["test_metrics"]["classification"]
    c_rm = exp_results["exp_c_combined_v101"]["test_metrics"]["regression"]
    a_rm = exp_results["exp_a_technical_v101"]["test_metrics"]["regression"]

    combined_vs_tech = {
        "macro_f1_delta": round(c_cm["macro_f1"] - a_cm["macro_f1"], 4),
        "accuracy_delta": round(c_cm["accuracy"] - a_cm["accuracy"], 4),
        "log_loss_delta": round(c_cm["log_loss"] - a_cm["log_loss"], 4),
        "mae_delta_pct": round(c_rm["mae"] - a_rm["mae"], 4),
        "rmse_delta_pct": round(c_rm["rmse"] - a_rm["rmse"], 4),
        "r2_delta": round(c_rm["r2"] - a_rm["r2"], 4),
        "combined_beats_technical_macro_f1": bool(c_cm["macro_f1"] > a_cm["macro_f1"]),
        "combined_beats_technical_log_loss": bool(c_cm["log_loss"] < a_cm["log_loss"]),
        "combined_beats_technical_rmse": bool(c_rm["rmse"] < a_rm["rmse"]),
    }

    summary = {
        "generated_at": datetime.datetime.now(settings.PSX_TIMEZONE).isoformat(),
        "total_pipeline_duration_sec": round(time.time() - t_start, 2),
        "data_version": settings.MODULE0_DATA_VERSION,
        "random_seed": settings.RANDOM_STATE,
        "data_readiness": readiness_audit,
        "dataset_audit": dataset_audit,
        "split_metadata": split_meta,
        "baselines": baselines,
        "experiments": {k: _clean_exp(v) for k, v in exp_results.items()},
        "separate_full_technical_experiment": _clean_exp(exp_full_tech),
        "combined_vs_technical_ablation": combined_vs_tech,
        "walk_forward_cv": walk_forward_cv,
        "sensitivity_studies": sensitivity,
        "example_real_predictions": example_predictions,
        "artifacts": {
            "models_dir": str(settings.MODELS_V101_DIR),
            "manifests_dir": str(settings.MANIFESTS_DIR),
            "test_predictions_parquet": str(pred_path),
            "calibration_plot": cal_plot_path,
            "combined_shap_plots": exp_results["exp_c_combined_v101"]["plot_paths"],
        },
    }

    eval_json_path = settings.METRICS_DIR / "module1_v101_evaluation_summary.json"
    eval_json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # Also save dedicated hyperparameter search log
    hp_log = {
        k: exp_results[k]["hyperparameter_search"]
        for k in ("exp_a_technical_v101", "exp_b_fundamental_v101", "exp_c_combined_v101")
    }
    (settings.METRICS_DIR / "hyperparameter_search_v101.json").write_text(
        json.dumps(hp_log, indent=2, default=str), encoding="utf-8"
    )

    report_md_path = settings.REPORTS_ARTIFACTS_DIR / "module1_v101_report.md"
    write_markdown_report(summary, report_md_path)

    logger.info("All Module 1 v1.0.1 experiments completed in %.2fs!", summary["total_pipeline_duration_sec"])
    logger.info("Summary JSON: %s", eval_json_path)
    logger.info("Markdown Report: %s", report_md_path)
    return summary


if __name__ == "__main__":
    main()
