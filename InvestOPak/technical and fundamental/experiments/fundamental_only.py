"""Experiment B: Fundamental Features Only for InvestOPak Module 1.

Trains and evaluates the standalone Fundamental-Only 3-class Classifier + Regressor
across all PSX stocks using remediated point-in-time (PIT) financial ratios over a
60-trading-day KSE-100 excess-return horizon with exact target_end_date purging.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.utils.class_weight import compute_sample_weight

_MODULE_DIR = Path(__file__).resolve().parent.parent
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))

from config import settings
from evaluation.backtesting import FinancialBacktester
from evaluation.metrics import evaluate_classification, evaluate_regression
from evaluation.walk_forward import WalkForwardSplitter
from models.model_registry import ModelBundle, ModelRegistry
from models.regressor import XGBoostReturnRegressor

logger = logging.getLogger("investopak.module1.experiment_b")

FUNDAMENTAL_HORIZON_DAYS: int = 120

ALL_PSX_FUNDAMENTAL_FEATURES: List[str] = [
    "fund_pe_ratio", "fund_earnings_yield_pct", "fund_roe_v2", "fund_roa_v2",
    "fund_net_profit_margin_v2", "fund_operating_margin_v2", "fund_gross_margin_v2",
    "fund_is_loss_making", "is_financial_sector",
    "fund_debt_to_equity_v2", "fund_debt_to_assets_v2", "fund_equity_ratio_v2",
    "fund_ocf_to_net_income_v2", "fund_ocf_to_liabilities_v2", "fund_fcf_to_revenue_v2",
    "fund_revenue_growth_yoy", "fund_earnings_growth_yoy",
]

FUNDAMENTAL_HGB_BASE_PARAMS: Dict[str, Any] = {
    "max_iter": 200,
    "learning_rate": 0.04,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 200,
    "l2_regularization": 1.0,
    "class_weight": "balanced",
    "random_state": settings.RANDOM_STATE,
}

FUNDAMENTAL_LEAF_CANDIDATES: Tuple[int, ...] = (20, 50, 100, 200)

FUNDAMENTAL_REG_PARAMS: Dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 3,
    "learning_rate": 0.03,
    "min_child_weight": 100,
    "subsample": 0.70,
    "colsample_bytree": 0.70,
    "reg_alpha": 2.0,
    "reg_lambda": 10.0,
    "objective": "reg:absoluteerror",
    "random_state": settings.RANDOM_STATE,
    "n_jobs": -1,
}


def _optimize_class_weights_on_val(
    y_val: np.ndarray,
    probs_val: np.ndarray,
    min_class_recall: float = 0.15,
) -> np.ndarray:
    """Tune class probability multipliers strictly on validation data to avoid SIDEWAYS collapse."""
    best_w = np.array([1.0, 1.0, 1.0], dtype=float)
    base_preds = np.argmax(probs_val, axis=1)
    base_rec = [float((base_preds[y_val == k] == k).mean()) if (y_val == k).any() else 0.0 for k in range(3)]
    base_obj = (
        0.6 * float(f1_score(y_val, base_preds, average="macro", zero_division=0))
        + 0.4 * float(balanced_accuracy_score(y_val, base_preds))
    )
    best_obj = base_obj if min(base_rec) >= min_class_recall else -1.0

    for w1 in np.linspace(0.7, 1.8, 23):
        for w2 in np.linspace(0.6, 1.5, 19):
            w = np.array([1.0, float(w1), float(w2)], dtype=float)
            preds = np.argmax(probs_val * w, axis=1)
            rec = [float((preds[y_val == k] == k).mean()) if (y_val == k).any() else 0.0 for k in range(3)]
            if min(rec) < min_class_recall:
                continue
            obj = (
                0.6 * float(f1_score(y_val, preds, average="macro", zero_division=0))
                + 0.4 * float(balanced_accuracy_score(y_val, preds))
            )
            if obj > best_obj:
                best_obj = obj
                best_w = w
    return best_w


class HistGBDirectionClassifier:
    """Native-NaN HistGradientBoosting 3-class classifier with validation-tuned thresholds."""

    artifact_filename: str = "classifier.joblib"

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = params or FUNDAMENTAL_HGB_BASE_PARAMS.copy()
        self.model: Optional[HistGradientBoostingClassifier] = None
        self.feature_names: List[str] = []
        self.class_multipliers: np.ndarray = np.array([1.0, 1.0, 1.0], dtype=float)
        self.feature_importances_: Dict[str, float] = {}
        self.is_fitted: bool = False

    def fit(
        self,
        X: pd.DataFrame,
        y: Any,
        eval_set: Optional[List[tuple]] = None,
        balance_classes: bool = True,
        tune_thresholds: bool = True,
        sample_weight: Optional[np.ndarray] = None,
    ) -> HistGBDirectionClassifier:
        """Fit native-NaN HistGradientBoostingClassifier and optionally calibrate class multipliers on val."""
        self.feature_names = list(X.columns)
        hgb_params = dict(self.params)
        if sample_weight is not None or not balance_classes:
            hgb_params["class_weight"] = None

        y_arr = np.asarray(y, dtype=int)
        self.model = HistGradientBoostingClassifier(**hgb_params)
        self.model.fit(X[self.feature_names], y_arr, sample_weight=sample_weight)
        self.is_fitted = True

        self.class_multipliers = np.array([1.0, 1.0, 1.0], dtype=float)
        if eval_set and len(eval_set) > 0:
            X_val, y_val = eval_set[0]
            y_val_arr = np.asarray(y_val, dtype=int)
            val_probs = self._raw_predict_proba(pd.DataFrame(X_val)[self.feature_names])
            if tune_thresholds:
                self.class_multipliers = _optimize_class_weights_on_val(y_val_arr, val_probs)
            try:
                perm = permutation_importance(
                    self.model,
                    pd.DataFrame(X_val)[self.feature_names],
                    y_val_arr,
                    scoring="f1_macro",
                    n_repeats=3,
                    random_state=settings.RANDOM_STATE,
                    n_jobs=-1,
                )
                imp = np.maximum(np.asarray(perm["importances_mean"], dtype=float), 0.0)
                total = float(imp.sum())
                if total > 0:
                    imp = imp / total
                self.feature_importances_ = {f: float(imp[i]) for i, f in enumerate(self.feature_names)}
            except Exception:
                self.feature_importances_ = {}

        return self

    def _raw_predict_proba(self, X_sub: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Classifier has not been fitted yet.")
        raw_probs: Any = self.model.predict_proba(X_sub)
        probs = np.asarray(raw_probs, dtype=float)
        sums = probs.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        return probs / sums

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict normalized 3-class probabilities [P(Bear), P(Side), P(Bull)]."""
        return self._raw_predict_proba(X[self.feature_names])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict 3-class integer direction labels using validation-calibrated multipliers."""
        probs = self.predict_proba(X)
        return np.asarray(np.argmax(probs * self.class_multipliers, axis=1), dtype=int)

    def predict_dict(self, X: pd.DataFrame) -> List[Dict[str, Any]]:
        """Return human-readable direction labels and class probabilities."""
        probs = self.predict_proba(X)
        preds = self.predict(X)
        results = []
        for i in range(len(X)):
            dir_str = settings.REVERSE_DIRECTION_MAP.get(int(preds[i]), "SIDEWAYS")
            results.append({
                "predicted_direction": dir_str,
                "direction_probabilities": {
                    "BEARISH": float(round(probs[i][0], 4)),
                    "SIDEWAYS": float(round(probs[i][1], 4)),
                    "BULLISH": float(round(probs[i][2], 4)),
                },
                "confidence_pct": float(round(float(np.max(probs[i])) * 100.0, 1)),
            })
        return results

    def get_feature_importances(self) -> Dict[str, float]:
        """Return validation permutation feature importances keyed by feature name."""
        return dict(self.feature_importances_)

    def save(self, filepath: str) -> None:
        """Serialize fitted classifier wrapper via joblib."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Cannot save unfitted model.")
        joblib.dump(self, filepath)

    def load(self, filepath: str, feature_names: Optional[List[str]] = None) -> None:
        """Load fitted classifier wrapper from joblib artifact."""
        loaded = joblib.load(filepath)
        self.model = loaded.model
        self.params = getattr(loaded, "params", self.params)
        self.feature_names = feature_names or loaded.feature_names
        self.class_multipliers = np.asarray(getattr(loaded, "class_multipliers", [1.0, 1.0, 1.0]), dtype=float)
        self.feature_importances_ = dict(getattr(loaded, "feature_importances_", {}))
        self.is_fitted = True


def _load_all_psx_fundamental_panel(
    min_date: str = "2022-01-01",
    horizon_days: int = FUNDAMENTAL_HORIZON_DAYS,
    use_excess_return_target: bool = True,
) -> Optional[Tuple[pd.DataFrame, List[str]]]:
    """Load the cleaned all-PSX point-in-time fundamental panel for the given horizon."""
    panel_path = settings.BACKEND_DIR / "data" / "track_b_fundamental_panel.parquet"
    if not panel_path.exists():
        return None

    clean_col = f"target_clean_{horizon_days}d"
    end_col = f"target_end_date_{horizon_days}d"
    cls_col = f"target_excess_cls_{horizon_days}d" if use_excess_return_target else f"target_cls_{horizon_days}d"
    ret_col = f"target_excess_ret_{horizon_days}d_pct" if use_excess_return_target else f"target_ret_{horizon_days}d_pct"

    df_b = pd.read_parquet(panel_path)
    if cls_col not in df_b.columns or ret_col not in df_b.columns:
        cls_col = f"target_cls_{horizon_days}d"
        ret_col = f"target_ret_{horizon_days}d_pct"

    df_b["_dt"] = pd.to_datetime(df_b["trading_date"])
    mask = (
        df_b["has_verified_pit_fundamental"].fillna(False).astype(bool)
        & (pd.to_numeric(df_b["fund_statement_age_days"], errors="coerce") <= 365.0)
        & df_b[clean_col].fillna(False).astype(bool)
        & (df_b["_dt"] >= pd.Timestamp(min_date))
    )
    filtered = df_b[mask]
    if len(filtered) < 1000:
        return None

    sub = pd.DataFrame(filtered.copy())
    sub["date"] = sub["_dt"]
    if end_col in sub.columns:
        sub["target_end_date"] = pd.to_datetime(sub[end_col], errors="coerce")
    sub["ticker"] = pd.Series(sub["effective_ticker"]).astype(str).str.strip().str.upper()
    sub["future_direction"] = pd.Series(pd.to_numeric(sub[cls_col], errors="coerce"))
    sub["future_return_pct"] = pd.Series(pd.to_numeric(sub[ret_col], errors="coerce")).astype(float)

    feats = [c for c in ALL_PSX_FUNDAMENTAL_FEATURES if c in sub.columns]
    for c in feats:
        sub[c] = pd.Series(pd.to_numeric(sub[c], errors="coerce")).astype(np.float32)

    req_cols = ["future_direction", "future_return_pct", "close"]
    if "target_end_date" in sub.columns:
        req_cols.append("target_end_date")
    sub = (
        sub.dropna(subset=req_cols)
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )
    sub["future_direction"] = pd.Series(sub["future_direction"]).astype(int)
    return sub, feats


def run_fundamental_only_experiment(
    df: Optional[pd.DataFrame] = None,
    fundamental_features: Optional[List[str]] = None,
    save_bundle: bool = True,
    use_all_psx_panel: bool = True,
    horizon_days: int = FUNDAMENTAL_HORIZON_DAYS,
    use_excess_return_target: bool = True,
    use_filing_weights: bool = True,
) -> Dict[str, Any]:
    """Execute Experiment B: 3-class 120-day KSE-100 Excess-Return Fundamental-only model."""
    logger.info(
        "Starting Experiment B (Fundamental Only, %dd horizon, excess=%s, filing_wt=%s)...",
        horizon_days,
        use_excess_return_target,
        use_filing_weights,
    )
    data_source_label = "combined_universe_fallback"
    loaded = (
        _load_all_psx_fundamental_panel(
            horizon_days=horizon_days,
            use_excess_return_target=use_excess_return_target,
        )
        if use_all_psx_panel
        else None
    )

    if loaded is not None:
        work_df, active_features = loaded
        target_tag = "kse100_excess" if use_excess_return_target else "raw"
        data_source_label = f"track_b_fundamental_panel_all_psx_2022plus_{horizon_days}d_{target_tag}"
        logger.info(
            "Using full PSX PIT fundamental panel (%dd, %s): %d rows across %d tickers (%d features)",
            horizon_days, target_tag, len(work_df), work_df["ticker"].nunique(), len(active_features)
        )
    else:
        if df is None or fundamental_features is None:
            raise ValueError("df and fundamental_features are required when all-PSX panel is unavailable.")
        work_df = df.copy()
        active_features = list(fundamental_features)
        work_df["future_return_pct"] = work_df["future_20_day_return_pct"]
        if "fund_has_data" in work_df.columns:
            active_df = work_df[work_df["fund_has_data"] == 1].copy()
            if len(active_df) >= 200:
                logger.info(
                    "Restricting Experiment B to rows with published fundamentals (fund_has_data==1): %d -> %d rows",
                    len(work_df), len(active_df)
                )
                work_df = active_df

    splitter = WalkForwardSplitter(prediction_horizon_days=horizon_days)
    if "target_end_date" in work_df.columns:
        train_df, val_df, test_df, split_meta = splitter.split_purged_chronological(
            work_df,
            date_col="date",
            target_end_col="target_end_date",
        )
    else:
        train_df, val_df, test_df, split_meta = splitter.split(work_df)
    ticker_count: Optional[int] = len(set(work_df["ticker"])) if "ticker" in work_df.columns else None
    split_meta["ticker_count"] = ticker_count

    X_train = pd.DataFrame(train_df[active_features])
    y_train_cls = pd.Series(train_df["future_direction"])
    y_train_reg = pd.Series(train_df["future_return_pct"])

    X_val = pd.DataFrame(val_df[active_features])
    y_val_cls = pd.Series(val_df["future_direction"])
    y_val_reg = pd.Series(val_df["future_return_pct"])

    X_test = pd.DataFrame(test_df[active_features])
    y_test_cls = pd.Series(test_df["future_direction"])
    y_test_reg = pd.Series(test_df["future_return_pct"])

    # 1. Validation-only hyperparameter selection over min_samples_leaf (#18, #19, F2)
    # Inverse filing-frequency weighting ensures repeated daily rows of a single filing
    # do not over-weight individual quarterly reports during training.
    y_train_arr = np.asarray(y_train_cls, dtype=int)
    train_sw: Optional[np.ndarray] = None
    if use_filing_weights and "filing_uid" in train_df.columns:
        bal_sw = np.asarray(compute_sample_weight("balanced", y_train_arr), dtype=float)
        filing_counts = train_df["filing_uid"].map(train_df["filing_uid"].value_counts()).to_numpy(dtype=float)
        train_sw = bal_sw / np.maximum(filing_counts, 1.0)
        train_sw = train_sw * (len(train_sw) / float(train_sw.sum()))

    val_selection_log: List[Dict[str, Any]] = []
    best_clf: Optional[HistGBDirectionClassifier] = None
    best_val_obj = -1.0
    best_leaf = FUNDAMENTAL_HGB_BASE_PARAMS["min_samples_leaf"]

    y_val_arr = np.asarray(y_val_cls, dtype=int)
    for leaf in FUNDAMENTAL_LEAF_CANDIDATES:
        params = FUNDAMENTAL_HGB_BASE_PARAMS.copy()
        params["min_samples_leaf"] = leaf
        cand = HistGBDirectionClassifier(params=params)
        cand.fit(
            X_train,
            y_train_cls,
            eval_set=[(X_val, y_val_cls)],
            balance_classes=True,
            tune_thresholds=True,
            sample_weight=train_sw,
        )
        val_preds = cand.predict(X_val)
        val_f1 = float(f1_score(y_val_arr, val_preds, average="macro", zero_division=0))
        val_bal = float(balanced_accuracy_score(y_val_arr, val_preds))
        val_mcc = float(matthews_corrcoef(y_val_arr, val_preds))
        val_obj = 0.5 * val_f1 + 0.5 * val_bal
        val_selection_log.append({
            "min_samples_leaf": leaf,
            "val_macro_f1": round(val_f1, 4),
            "val_balanced_accuracy": round(val_bal, 4),
            "val_mcc": round(val_mcc, 4),
            "class_multipliers": [round(float(x), 3) for x in cand.class_multipliers],
        })
        if val_obj > best_val_obj:
            best_val_obj = val_obj
            best_clf = cand
            best_leaf = leaf

    assert best_clf is not None
    clf = best_clf

    # 2. Train regularized L1 Regressor on train-only winsorized returns (F5 fix)
    y_train_reg_arr = np.asarray(y_train_reg, dtype=float)
    lo, hi = np.percentile(y_train_reg_arr, [1.0, 99.0])
    y_train_reg_clipped = pd.Series(np.clip(y_train_reg_arr, lo, hi), index=y_train_reg.index)
    reg = XGBoostReturnRegressor(params=FUNDAMENTAL_REG_PARAMS.copy())
    reg.fit(X_train, y_train_reg_clipped, eval_set=[(X_val, y_val_reg)])

    # 3. Evaluate ONCE on untouched Purged Test set
    test_cls_preds = clf.predict(X_test)
    test_cls_proba = clf.predict_proba(X_test)
    y_test_cls_arr = np.asarray(y_test_cls, dtype=int)
    cls_metrics = evaluate_classification(y_test_cls_arr, test_cls_preds, test_cls_proba)
    cls_metrics["mcc"] = round(float(matthews_corrcoef(y_test_cls_arr, test_cls_preds)), 4)
    unique_pred_classes = len(np.unique(test_cls_preds))
    class_collapse = unique_pred_classes <= 1 or cls_metrics.get("balanced_accuracy", 0.0) <= 0.334

    test_reg_preds = reg.predict(X_test)
    reg_metrics = evaluate_regression(np.asarray(y_test_reg, dtype=float), test_reg_preds)

    # 4. Financial Backtest on Test set
    signals = pd.Series((test_cls_preds == 2).astype(int), index=test_df.index)
    backtester = FinancialBacktester()
    backtest_metrics = backtester.run_backtest(test_df, signals)

    results = {
        "experiment": "Experiment B: Fundamental Only",
        "model_type": "HistGradientBoostingClassifier",
        "selected_min_samples_leaf": best_leaf,
        "class_multipliers": [round(float(x), 3) for x in clf.class_multipliers],
        "validation_selection_log": val_selection_log,
        "horizon_days": horizon_days,
        "target_type": "kse100_excess_return" if use_excess_return_target else "raw_return",
        "feature_group": "fundamental_4_pillars",
        "feature_count": len(active_features),
        "data_source": data_source_label,
        "tickers_count": ticker_count,
        "active_fundamental_rows_only": True,
        "unique_predicted_classes": unique_pred_classes,
        "class_collapse_detected": bool(class_collapse),
        "split_metadata": split_meta,
        "classification_metrics": cls_metrics,
        "regression_metrics": reg_metrics,
        "backtest_metrics": backtest_metrics,
    }

    if save_bundle:
        bundle = ModelBundle(
            classifier=clf,
            regressor=reg,
            feature_names=active_features,
            metadata={
                "experiment": "Experiment B (Fundamental Only)",
                "version": f"fund_only_v2.1_all_psx_{horizon_days}d_excess_filingwt_hgb",
                "model_type": "HistGradientBoostingClassifier",
                "filing_weighted": bool(train_sw is not None),
                "selected_min_samples_leaf": best_leaf,
                "class_multipliers": results["class_multipliers"],
                "horizon_days": horizon_days,
                "target_type": results["target_type"],
                "data_source": data_source_label,
                "tickers_count": results["tickers_count"],
                "active_fundamental_rows_only": True,
                "class_collapse_detected": bool(class_collapse),
                "split_metadata": split_meta,
                "metrics": results,
            },
        )
        registry = ModelRegistry()
        registry.save_bundle(bundle, "fundamental_only_v1")

    return results
