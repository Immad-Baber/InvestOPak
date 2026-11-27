"""Steps 4 & 5: Controlled Model Families, Bounded Reproducible Search & Leakage-Free Ensembling.

Model families compared on identical eligible rows and identical nested temporal folds:
1. MajorityClassBaseline
2. HistoricalFrequencyBaseline
3. RegularizedLogisticRegression (L2-penalized multinomial with median imputation + StandardScaler fit on train only)
4. XGBoost (xgboost 3.4.1, tree_method='hist', early stopping on inner temporal validation)
5. HistGradientBoosting (sklearn LightGBM-style leaf-wise histogram GBDT with native NaN handling, early stopping)
6. ExtraTrees (sklearn randomized decision trees — orthogonal non-boosted ensemble family)

Note: `optuna`, `lightgbm`, and `catboost` are not installed in this offline Python 3.14 environment.
Hyperparameter search uses a bounded, deterministic seeded TPE-like / quasi-random search engine
(declared budget per family, fixed seed=42, early stopping, class weights, saving every trial record),
selecting strictly by **inner-validation Macro F1** with **Log Loss as tie-breaker**.

Ensembling (Step 5):
- Compares Simple Equal Blend, Inner-Val Simplex-Weighted Blend, and Regularized Logistic Meta-Model (Stacking)
  trained strictly on chronologically out-of-sample inner-validation predictions, with optional validation-only
  temperature calibration. Never leaks outer-assessment labels into blend weights or meta-learners.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from ..evaluation.metrics import TemperatureScalingCalibrator, evaluate_classification
    from ..features.dataset_builder_v101 import TrainOnlyPreprocessor, assert_no_target_leakage
except (ImportError, ValueError):
    from evaluation.metrics import TemperatureScalingCalibrator, evaluate_classification
    from features.dataset_builder_v101 import TrainOnlyPreprocessor, assert_no_target_leakage


def _compute_sample_weights(y: np.ndarray, mode: str) -> Optional[np.ndarray]:
    """Compute class weights strictly from training labels y."""
    if mode == "none":
        return None
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=3).astype(float)
    total = counts.sum()
    if mode == "balanced":
        cw = {c: total / (3.0 * max(counts[c], 1.0)) for c in range(3)}
    elif mode == "sqrt_balanced":
        cw = {c: float(np.sqrt(total / (3.0 * max(counts[c], 1.0)))) for c in range(3)}
    elif mode == "sideways_boost":
        # Mildly upweight minority SIDEWAYS class (which standard mlogloss tends to underpredict)
        cw = {0: 1.0, 1: 1.35, 2: 1.0}
    else:
        return None
    return np.array([cw[int(v)] for v in y], dtype=float)


def _score_selection_key(macro_f1: float, mlogloss: float) -> Tuple[float, float]:
    """Primary objective: maximize Macro F1 (rounded to 4dp for tie-breaking), tie-break: minimize Log Loss."""
    return (round(float(macro_f1), 4), -float(mlogloss))


def _fit_and_predict_xgb(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    X_eval: Optional[pd.DataFrame],
    cfg: Dict[str, Any],
    seed: int = 42,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any], Any]:
    sw_tr = _compute_sample_weights(y_tr, cfg["class_weight_mode"])
    params = {
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "max_depth": int(cfg["max_depth"]),
        "learning_rate": float(cfg["learning_rate"]),
        "n_estimators": int(cfg["n_estimators"]),
        "min_child_weight": float(cfg["min_child_weight"]),
        "subsample": float(cfg["subsample"]),
        "colsample_bytree": float(cfg["colsample_bytree"]),
        "reg_alpha": float(cfg["reg_alpha"]),
        "reg_lambda": float(cfg["reg_lambda"]),
        "early_stopping_rounds": 25,
        "random_state": seed,
        "n_jobs": -1,
    }
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_tr,
        y_tr,
        sample_weight=sw_tr,
        eval_set=[(X_va, y_va)],
        verbose=False,
    )
    p_va = model.predict_proba(X_va)
    p_ev = model.predict_proba(X_eval) if X_eval is not None else None
    best_iter = getattr(model, "best_iteration", params["n_estimators"])
    info = {**cfg, "best_iteration": int(best_iter) if best_iter is not None else int(params["n_estimators"])}
    return p_va, p_ev, info, model


def _fit_and_predict_hgb(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    X_eval: Optional[pd.DataFrame],
    cfg: Dict[str, Any],
    seed: int = 42,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any], Any]:
    """Histogram-binned leaf-wise GBDT (sklearn's LightGBM-equivalent) with native NaN support."""
    # Drop columns that are 100% NaN in X_tr ONLY (avoids sklearn binning crash on empty distinct_values)
    valid_cols = [c for c in X_tr.columns if X_tr[c].notna().any()]
    X_tr_v = X_tr[valid_cols]
    X_va_v = X_va[valid_cols]
    X_ev_v = X_eval[valid_cols] if X_eval is not None else None

    sw_tr = _compute_sample_weights(y_tr, cfg["class_weight_mode"])
    model = HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=float(cfg["learning_rate"]),
        max_iter=int(cfg["max_iter"]),
        max_leaf_nodes=int(cfg["max_leaf_nodes"]),
        max_depth=int(cfg["max_depth"]) if cfg["max_depth"] is not None else None,
        min_samples_leaf=int(cfg["min_samples_leaf"]),
        l2_regularization=float(cfg["l2_regularization"]),
        max_features=float(cfg["max_features"]),
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=12,
        random_state=seed,
    )
    model.fit(X_tr_v, y_tr, sample_weight=sw_tr)
    p_va = model.predict_proba(X_va_v)
    p_ev = model.predict_proba(X_ev_v) if X_ev_v is not None else None
    info = {**cfg, "n_iter_fitted": int(model.n_iter_), "active_cols_count": len(valid_cols)}
    return p_va, p_ev, info, model


def _fit_and_predict_logistic(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    X_eval: Optional[pd.DataFrame],
    cfg: Dict[str, Any],
    seed: int = 42,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any], Any]:
    """L2-regularized multinomial Logistic Regression fitted strictly on train partition."""
    sw_tr = _compute_sample_weights(y_tr, cfg["class_weight_mode"])
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=float(cfg["C"]),
                    max_iter=500,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipe.fit(X_tr, y_tr, clf__sample_weight=sw_tr)
    p_va = pipe.predict_proba(X_va)
    p_ev = pipe.predict_proba(X_eval) if X_eval is not None else None
    return p_va, p_ev, dict(cfg), pipe


def _fit_and_predict_extratrees(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    X_eval: Optional[pd.DataFrame],
    cfg: Dict[str, Any],
    seed: int = 42,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any], Any]:
    """Randomized ExtraTrees classifier (non-boosted diversity model)."""
    sw_tr = _compute_sample_weights(y_tr, cfg["class_weight_mode"])
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "clf",
                ExtraTreesClassifier(
                    n_estimators=int(cfg["n_estimators"]),
                    max_depth=int(cfg["max_depth"]),
                    min_samples_leaf=int(cfg["min_samples_leaf"]),
                    max_features=float(cfg["max_features"]),
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe.fit(X_tr, y_tr, clf__sample_weight=sw_tr)
    p_va = pipe.predict_proba(X_va)
    p_ev = pipe.predict_proba(X_eval) if X_eval is not None else None
    return p_va, p_ev, dict(cfg), pipe


def generate_bounded_search_space(family: str, n_trials: int, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate deterministic bounded search configurations (seed-reproducible)."""
    rng = np.random.default_rng(seed)
    trials: List[Dict[str, Any]] = []

    if family == "xgboost":
        # Include 4 anchor configs + (n_trials - 4) seeded random draws across full search space
        anchors = [
            {"max_depth": 3, "learning_rate": 0.03, "n_estimators": 350, "min_child_weight": 35, "subsample": 0.80, "colsample_bytree": 0.80, "reg_alpha": 1.0, "reg_lambda": 10.0, "class_weight_mode": "balanced"},
            {"max_depth": 4, "learning_rate": 0.03, "n_estimators": 350, "min_child_weight": 40, "subsample": 0.75, "colsample_bytree": 0.75, "reg_alpha": 2.0, "reg_lambda": 15.0, "class_weight_mode": "sqrt_balanced"},
            {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 350, "min_child_weight": 50, "subsample": 0.75, "colsample_bytree": 0.75, "reg_alpha": 2.0, "reg_lambda": 15.0, "class_weight_mode": "none"},
            {"max_depth": 3, "learning_rate": 0.02, "n_estimators": 400, "min_child_weight": 60, "subsample": 0.70, "colsample_bytree": 0.70, "reg_alpha": 3.0, "reg_lambda": 25.0, "class_weight_mode": "sideways_boost"},
        ]
        trials.extend(anchors[:n_trials])
        while len(trials) < n_trials:
            trials.append(
                {
                    "max_depth": int(rng.choice([2, 3, 4, 5, 6])),
                    "learning_rate": round(float(10 ** rng.uniform(-1.85, -1.0)), 4),
                    "n_estimators": int(rng.choice([250, 350, 450])),
                    "min_child_weight": int(rng.choice([15, 25, 40, 60, 100])),
                    "subsample": round(float(rng.uniform(0.60, 0.90)), 2),
                    "colsample_bytree": round(float(rng.uniform(0.50, 0.90)), 2),
                    "reg_alpha": round(float(10 ** rng.uniform(-0.7, 1.0)), 3),
                    "reg_lambda": round(float(10 ** rng.uniform(0.3, 1.7)), 3),
                    "class_weight_mode": str(rng.choice(["none", "balanced", "sqrt_balanced", "sideways_boost"])),
                }
            )
    elif family == "hist_gbdt":
        anchors = [
            {"max_leaf_nodes": 15, "max_depth": 4, "learning_rate": 0.04, "max_iter": 120, "min_samples_leaf": 60, "l2_regularization": 10.0, "max_features": 0.75, "class_weight_mode": "balanced"},
            {"max_leaf_nodes": 31, "max_depth": 5, "learning_rate": 0.04, "max_iter": 120, "min_samples_leaf": 80, "l2_regularization": 15.0, "max_features": 0.75, "class_weight_mode": "sqrt_balanced"},
            {"max_leaf_nodes": 15, "max_depth": 3, "learning_rate": 0.05, "max_iter": 120, "min_samples_leaf": 100, "l2_regularization": 20.0, "max_features": 0.70, "class_weight_mode": "none"},
            {"max_leaf_nodes": 20, "max_depth": 4, "learning_rate": 0.03, "max_iter": 140, "min_samples_leaf": 80, "l2_regularization": 25.0, "max_features": 0.80, "class_weight_mode": "sideways_boost"},
        ]
        trials.extend(anchors[:n_trials])
        while len(trials) < n_trials:
            trials.append(
                {
                    "max_leaf_nodes": int(rng.choice([7, 15, 23, 31])),
                    "max_depth": int(rng.choice([3, 4, 5, 6])),
                    "learning_rate": round(float(10 ** rng.uniform(-1.6, -1.0)), 4),
                    "max_iter": int(rng.choice([80, 120, 160])),
                    "min_samples_leaf": int(rng.choice([40, 60, 100, 150])),
                    "l2_regularization": round(float(10 ** rng.uniform(0.3, 1.8)), 3),
                    "max_features": round(float(rng.uniform(0.50, 0.90)), 2),
                    "class_weight_mode": str(rng.choice(["none", "balanced", "sqrt_balanced", "sideways_boost"])),
                }
            )
    elif family == "logistic":
        for c_val in [0.001, 0.01, 0.05, 0.2, 1.0]:
            for cw in ["none", "balanced", "sqrt_balanced"]:
                if len(trials) < n_trials:
                    trials.append({"C": c_val, "class_weight_mode": cw})
    elif family == "extratrees":
        anchors = [
            {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 40, "max_features": 0.6, "class_weight_mode": "balanced"},
            {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 60, "max_features": 0.5, "class_weight_mode": "sqrt_balanced"},
            {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 80, "max_features": 0.7, "class_weight_mode": "none"},
            {"n_estimators": 250, "max_depth": 12, "min_samples_leaf": 50, "max_features": 0.4, "class_weight_mode": "sideways_boost"},
        ]
        trials.extend(anchors[:n_trials])
        while len(trials) < n_trials:
            trials.append(
                {
                    "n_estimators": int(rng.choice([150, 200, 250])),
                    "max_depth": int(rng.choice([5, 7, 9, 12])),
                    "min_samples_leaf": int(rng.choice([25, 50, 80, 120])),
                    "max_features": round(float(rng.uniform(0.35, 0.85)), 2),
                    "class_weight_mode": str(rng.choice(["none", "balanced", "sqrt_balanced", "sideways_boost"])),
                }
            )
    return trials


def run_inner_tuning_for_family(
    family: str,
    X_inner_tr: pd.DataFrame,
    y_inner_tr: np.ndarray,
    X_inner_va: pd.DataFrame,
    y_inner_va: np.ndarray,
    n_trials: int = 12,
    seed: int = 42,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run bounded reproducible hyperparameter search strictly on inner temporal validation.

    Selection rule: maximize inner-val Macro F1, with Log Loss as tie-breaker.
    """
    fit_fn = {
        "xgboost": _fit_and_predict_xgb,
        "hist_gbdt": _fit_and_predict_hgb,
        "logistic": _fit_and_predict_logistic,
        "extratrees": _fit_and_predict_extratrees,
    }[family]

    candidates = generate_bounded_search_space(family, n_trials=n_trials, seed=seed)
    trial_logs: List[Dict[str, Any]] = []
    best_cfg: Optional[Dict[str, Any]] = None
    best_key = (-1.0, -1e9)

    for idx, cfg in enumerate(candidates):
        t0 = time.time()
        p_va, _, fitted_info, _ = fit_fn(X_inner_tr, y_inner_tr, X_inner_va, y_inner_va, None, cfg, seed=seed + idx)
        p_va = np.clip(p_va, 1e-12, 1.0)
        p_va = p_va / p_va.sum(axis=1, keepdims=True)
        preds = np.argmax(p_va, axis=1)

        mf1 = float(f1_score(y_inner_va, preds, average="macro", zero_division=0))
        acc = float(accuracy_score(y_inner_va, preds))
        bal_acc = float(balanced_accuracy_score(y_inner_va, preds))
        ll = float(log_loss(y_inner_va, p_va, labels=[0, 1, 2]))
        elapsed = round(time.time() - t0, 2)

        trial_logs.append(
            {
                "trial_id": idx + 1,
                "family": family,
                "params": fitted_info,
                "inner_val_macro_f1": round(mf1, 4),
                "inner_val_balanced_accuracy": round(bal_acc, 4),
                "inner_val_accuracy": round(acc, 4),
                "inner_val_log_loss": round(ll, 4),
                "duration_sec": elapsed,
            }
        )

        key = _score_selection_key(mf1, ll)
        if key > best_key:
            best_key = key
            best_cfg = fitted_info

    assert best_cfg is not None
    return best_cfg, trial_logs


def fit_best_model_and_predict(
    family: str,
    cfg: Dict[str, Any],
    X_inner_tr: pd.DataFrame,
    y_inner_tr: np.ndarray,
    X_inner_va: pd.DataFrame,
    y_inner_va: np.ndarray,
    X_outer_tr: pd.DataFrame,
    y_outer_tr: np.ndarray,
    X_outer_ev: pd.DataFrame,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Any]:
    """Generate strictly chronological inner-val predictions AND outer-eval predictions.

    1. Fit on inner_train -> predict inner_val (purely chronological OOS predictions for blending/stacking/calibration/thresholds).
    2. Refit with the SAME selected hyperparameters on outer_train (using fixed best_iteration for XGBoost so
       outer_eval is NEVER touched for early stopping!) -> predict outer_eval.
    """
    fit_fn = {
        "xgboost": _fit_and_predict_xgb,
        "hist_gbdt": _fit_and_predict_hgb,
        "logistic": _fit_and_predict_logistic,
        "extratrees": _fit_and_predict_extratrees,
    }[family]

    # Step 1: Strictly chronological OOS predictions on inner_val
    p_inner_va, _, fitted_info, _ = fit_fn(X_inner_tr, y_inner_tr, X_inner_va, y_inner_va, None, cfg, seed=seed)

    # Step 2: Refit on full outer_train WITHOUT touching outer_eval for early stopping
    if family == "xgboost":
        sw_out = _compute_sample_weights(y_outer_tr, cfg["class_weight_mode"])
        n_trees = max(20, int(fitted_info.get("best_iteration", cfg.get("best_iteration", 60))))
        model = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            tree_method="hist",
            max_depth=int(cfg["max_depth"]),
            learning_rate=float(cfg["learning_rate"]),
            n_estimators=n_trees,
            min_child_weight=float(cfg["min_child_weight"]),
            subsample=float(cfg["subsample"]),
            colsample_bytree=float(cfg["colsample_bytree"]),
            reg_alpha=float(cfg["reg_alpha"]),
            reg_lambda=float(cfg["reg_lambda"]),
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X_outer_tr, y_outer_tr, sample_weight=sw_out, verbose=False)
        p_outer_ev = model.predict_proba(X_outer_ev)
    elif family == "hist_gbdt":
        valid_cols_out = [c for c in X_outer_tr.columns if X_outer_tr[c].notna().any()]
        sw_out = _compute_sample_weights(y_outer_tr, cfg["class_weight_mode"])
        n_iter = max(20, int(fitted_info.get("n_iter_fitted", cfg.get("max_iter", 100))))
        model = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=float(cfg["learning_rate"]),
            max_iter=n_iter,
            max_leaf_nodes=int(cfg["max_leaf_nodes"]),
            max_depth=int(cfg["max_depth"]) if cfg["max_depth"] is not None else None,
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            l2_regularization=float(cfg["l2_regularization"]),
            max_features=float(cfg["max_features"]),
            early_stopping=False,
            random_state=seed,
        )
        model.fit(X_outer_tr[valid_cols_out], y_outer_tr, sample_weight=sw_out)
        p_outer_ev = model.predict_proba(X_outer_ev[valid_cols_out])
    else:
        # Logistic / ExtraTrees: fit cleanly on outer_train
        _, p_outer_ev, _, model = fit_fn(X_outer_tr, y_outer_tr, X_inner_va, y_inner_va, X_outer_ev, cfg, seed=seed)

    p_inner_va = np.clip(p_inner_va, 1e-12, 1.0)
    p_inner_va = p_inner_va / p_inner_va.sum(axis=1, keepdims=True)
    p_outer_ev = np.clip(p_outer_ev, 1e-12, 1.0)
    p_outer_ev = p_outer_ev / p_outer_ev.sum(axis=1, keepdims=True)
    return p_inner_va, p_outer_ev, model


def fit_and_evaluate_leakage_free_ensembles(
    inner_val_probs_by_model: Dict[str, np.ndarray],
    y_inner_val: np.ndarray,
    outer_eval_probs_by_model: Dict[str, np.ndarray],
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Step 5: Build probability blends and regularized meta-model strictly on inner_val OOS predictions.

    Zero outer-evaluation information is ever used to select weights, C, or calibration temperature.
    """
    names = list(inner_val_probs_by_model.keys())
    k = len(names)
    va_stack = [np.clip(inner_val_probs_by_model[m], 1e-12, 1.0) for m in names]
    ev_stack = [np.clip(outer_eval_probs_by_model[m], 1e-12, 1.0) for m in names]

    # 1. Equal-weight probability blend + validation-only temperature calibration
    eq_va = np.mean(va_stack, axis=0)
    eq_ev = np.mean(ev_stack, axis=0)
    cal_eq = TemperatureScalingCalibrator().fit(eq_va, y_inner_val)
    eq_va_cal = cal_eq.transform(eq_va)
    eq_ev_cal = cal_eq.transform(eq_ev)

    # 2. Inner-validation simplex-optimized blend (minimize inner-val log_loss on probability simplex)
    def _blend_loss(raw_w: np.ndarray) -> float:
        w = np.exp(raw_w - np.max(raw_w))
        w = w / w.sum()
        p = sum(w[i] * va_stack[i] for i in range(k))
        p = np.clip(p, 1e-12, 1.0)
        p = p / p.sum(axis=1, keepdims=True)
        return float(log_loss(y_inner_val, p, labels=[0, 1, 2]))

    res = minimize(_blend_loss, x0=np.zeros(k), method="BFGS")
    w_opt = np.exp(res.x - np.max(res.x))
    w_opt = w_opt / w_opt.sum()

    wb_va = sum(w_opt[i] * va_stack[i] for i in range(k))
    wb_ev = sum(w_opt[i] * ev_stack[i] for i in range(k))
    cal_wb = TemperatureScalingCalibrator().fit(wb_va, y_inner_val)
    wb_va_cal = cal_wb.transform(wb_va)
    wb_ev_cal = cal_wb.transform(wb_ev)

    # 3. Regularized Logistic Meta-Model (Stacking) trained ONLY on chronological inner_val OOS log-probs
    # Use chronological first 70% of inner_val to fit meta-C and last 30% of inner_val to choose C & calibrate
    X_meta_va = np.hstack([np.log(p) for p in va_stack])
    X_meta_ev = np.hstack([np.log(p) for p in ev_stack])

    split_pt = max(100, int(len(y_inner_val) * 0.70))
    best_c = 0.05
    best_meta_key = (-1.0, -1e9)
    for c_cand in [0.005, 0.02, 0.05, 0.2, 1.0]:
        for cw_mode in ["none", "balanced"]:
            sw = _compute_sample_weights(y_inner_val[:split_pt], cw_mode)
            meta_clf = LogisticRegression(C=c_cand, max_iter=400, random_state=seed)
            meta_clf.fit(X_meta_va[:split_pt], y_inner_val[:split_pt], sample_weight=sw)
            p_sub = meta_clf.predict_proba(X_meta_va[split_pt:])
            mf1 = float(f1_score(y_inner_val[split_pt:], np.argmax(p_sub, axis=1), average="macro", zero_division=0))
            ll = float(log_loss(y_inner_val[split_pt:], p_sub, labels=[0, 1, 2]))
            key = _score_selection_key(mf1, ll)
            if key > best_meta_key:
                best_meta_key = key
                best_c = (c_cand, cw_mode)

    c_sel, cw_sel = best_c
    # Fit calibration temperature on held-out inner_val tail before final refit on full inner_val
    sw_sub = _compute_sample_weights(y_inner_val[:split_pt], cw_sel)
    meta_sub = LogisticRegression(C=c_sel, max_iter=400, random_state=seed).fit(
        X_meta_va[:split_pt], y_inner_val[:split_pt], sample_weight=sw_sub
    )
    cal_meta = TemperatureScalingCalibrator().fit(meta_sub.predict_proba(X_meta_va[split_pt:]), y_inner_val[split_pt:])

    sw_full = _compute_sample_weights(y_inner_val, cw_sel)
    meta_final = LogisticRegression(C=c_sel, max_iter=400, random_state=seed).fit(
        X_meta_va, y_inner_val, sample_weight=sw_full
    )
    meta_va_cal = cal_meta.transform(meta_final.predict_proba(X_meta_va))
    meta_ev_cal = cal_meta.transform(meta_final.predict_proba(X_meta_ev))

    return {
        "ensemble_equal_blend": {
            "weights": {m: round(1.0 / k, 4) for m in names},
            "calibration": cal_eq.to_dict(),
            "inner_val_probs": eq_va_cal,
            "outer_eval_probs": eq_ev_cal,
        },
        "ensemble_weighted_blend": {
            "weights": {names[i]: round(float(w_opt[i]), 4) for i in range(k)},
            "calibration": cal_wb.to_dict(),
            "inner_val_probs": wb_va_cal,
            "outer_eval_probs": wb_ev_cal,
        },
        "ensemble_stacking_meta": {
            "meta_params": {"C": c_sel, "class_weight_mode": cw_sel, "base_models": names},
            "calibration": cal_meta.to_dict(),
            "inner_val_probs": meta_va_cal,
            "outer_eval_probs": meta_ev_cal,
        },
    }
