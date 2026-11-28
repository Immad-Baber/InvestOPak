"""Experiment B: Fundamental Features Only for InvestOPak Module 1.

Trains and evaluates the standalone Fundamental-Only 3-class Classifier + Regressor
across all PSX stocks using verified point-in-time (PIT) financial ratios over a
60-trading-day fundamental horizon.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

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

FUNDAMENTAL_HORIZON_DAYS: int = 60

ALL_PSX_FUNDAMENTAL_FEATURES: List[str] = [
    "fund_pe_ratio", "fund_earnings_yield_pct", "fund_roe_v2", "fund_roa_v2",
    "fund_net_profit_margin_v2", "fund_operating_margin_v2", "fund_gross_margin_v2",
    "fund_is_loss_making", "is_financial_sector",
    "fund_debt_to_equity_v2", "fund_debt_to_assets_v2", "fund_equity_ratio_v2",
    "fund_ocf_to_net_income_v2", "fund_ocf_to_liabilities_v2", "fund_fcf_to_revenue_v2",
    "fund_revenue_growth_yoy", "fund_earnings_growth_yoy",
]

FUNDAMENTAL_RF_PARAMS: Dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": 8,
    "min_samples_leaf": 50,
    "class_weight": "balanced",
    "random_state": settings.RANDOM_STATE,
    "n_jobs": -1,
}


class RandomForestDirectionClassifier:
    """Balanced Random Forest 3-class classifier for sparse quarterly fundamentals."""

    artifact_filename: str = "classifier.joblib"

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = params or FUNDAMENTAL_RF_PARAMS.copy()
        self.model: Optional[Pipeline] = None
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        eval_set: Optional[List[tuple]] = None,
        balance_classes: bool = True,
    ) -> RandomForestDirectionClassifier:
        """Fit train-median imputer + balanced Random Forest on 3-class labels."""
        del eval_set  # unused by sklearn RandomForest
        self.feature_names = list(X.columns)
        rf_params = dict(self.params)
        if not balance_classes:
            rf_params["class_weight"] = None
        self.model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestClassifier(**rf_params)),
        ])
        self.model.fit(X[self.feature_names], y.astype(int))
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict 3-class integer direction labels (0=BEARISH, 1=SIDEWAYS, 2=BULLISH)."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Classifier has not been fitted yet.")
        return np.asarray(self.model.predict(X[self.feature_names]), dtype=int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict normalized 3-class probabilities [P(Bear), P(Side), P(Bull)]."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Classifier has not been fitted yet.")
        probs = np.asarray(self.model.predict_proba(X[self.feature_names]), dtype=float)
        sums = probs.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        return probs / sums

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
        """Return Gini feature importances keyed by feature name."""
        if not self.is_fitted or self.model is None:
            return {}
        rf = self.model.named_steps["rf"]
        return {f: float(rf.feature_importances_[i]) for i, f in enumerate(self.feature_names)}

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
        self.is_fitted = True


def _load_all_psx_fundamental_panel(
    min_date: str = "2022-01-01",
    horizon_days: int = FUNDAMENTAL_HORIZON_DAYS,
) -> Optional[Tuple[pd.DataFrame, List[str]]]:
    """Load the cleaned all-PSX point-in-time fundamental panel for the given horizon."""
    panel_path = settings.BACKEND_DIR / "data" / "track_b_fundamental_panel.parquet"
    if not panel_path.exists():
        return None

    clean_col = f"target_clean_{horizon_days}d"
    cls_col = f"target_cls_{horizon_days}d"
    ret_col = f"target_ret_{horizon_days}d_pct"

    df_b = pd.read_parquet(panel_path)
    df_b["_dt"] = pd.to_datetime(df_b["trading_date"])
    mask = (
        df_b["has_verified_pit_fundamental"].fillna(False).astype(bool)
        & (pd.to_numeric(df_b["fund_statement_age_days"], errors="coerce") <= 365.0)
        & df_b[clean_col].fillna(False).astype(bool)
        & (df_b["_dt"] >= pd.Timestamp(min_date))
    )
    sub: pd.DataFrame = df_b[mask].copy()
    if len(sub) < 1000:
        return None

    sub["date"] = sub["_dt"]
    sub["ticker"] = pd.Series(sub["effective_ticker"], index=sub.index).astype(str).str.strip().str.upper()
    sub["future_direction"] = pd.Series(sub[cls_col], index=sub.index).astype(int)
    sub["future_return_pct"] = np.asarray(pd.to_numeric(sub[ret_col], errors="coerce"), dtype=float)

    feats = [c for c in ALL_PSX_FUNDAMENTAL_FEATURES if c in sub.columns]
    for c in feats:
        sub[c] = np.asarray(pd.to_numeric(sub[c], errors="coerce"), dtype=np.float32)

    sub = (
        sub.dropna(subset=["future_direction", "future_return_pct", "close"])
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )
    return sub, feats


def run_fundamental_only_experiment(
    df: Optional[pd.DataFrame] = None,
    fundamental_features: Optional[List[str]] = None,
    save_bundle: bool = True,
    use_all_psx_panel: bool = True,
    horizon_days: int = FUNDAMENTAL_HORIZON_DAYS,
) -> Dict[str, Any]:
    """Execute Experiment B: 3-class 60-day Fundamental-only model across all PSX stocks."""
    logger.info("Starting Experiment B (Fundamental Only, %dd horizon)...", horizon_days)
    data_source_label = "combined_universe_fallback"
    loaded = _load_all_psx_fundamental_panel(horizon_days=horizon_days) if use_all_psx_panel else None

    if loaded is not None:
        work_df, active_features = loaded
        data_source_label = f"track_b_fundamental_panel_all_psx_2022plus_{horizon_days}d"
        logger.info(
            "Using full PSX PIT fundamental panel (%dd): %d rows across %d tickers (%d features)",
            horizon_days, len(work_df), work_df["ticker"].nunique(), len(active_features)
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
    train_df, val_df, test_df, split_meta = splitter.split(work_df)
    ticker_count: Optional[int] = (
        len(pd.unique(pd.Series(work_df["ticker"]).dropna()))
        if "ticker" in work_df.columns
        else None
    )
    split_meta["ticker_count"] = ticker_count

    X_train = pd.DataFrame(train_df[active_features])
    y_train_cls = pd.Series(train_df["future_direction"], index=train_df.index)
    y_train_reg = pd.Series(train_df["future_return_pct"], index=train_df.index)

    X_val = pd.DataFrame(val_df[active_features])
    y_val_cls = pd.Series(val_df["future_direction"], index=val_df.index)
    y_val_reg = pd.Series(val_df["future_return_pct"], index=val_df.index)

    X_test = pd.DataFrame(test_df[active_features])
    y_test_cls = pd.Series(test_df["future_direction"], index=test_df.index)
    y_test_reg = pd.Series(test_df["future_return_pct"], index=test_df.index)

    # 1. Train balanced Random Forest 3-Class Classifier on imputed PIT fundamentals
    clf = RandomForestDirectionClassifier(params=FUNDAMENTAL_RF_PARAMS.copy())
    clf.fit(X_train, y_train_cls, eval_set=[(X_val, y_val_cls)], balance_classes=True)

    # 2. Train Regressor on matching horizon returns
    reg = XGBoostReturnRegressor()
    reg.fit(X_train, y_train_reg, eval_set=[(X_val, y_val_reg)])

    # 3. Evaluate on untouched Purged Test set
    test_cls_preds = clf.predict(X_test)
    test_cls_proba = clf.predict_proba(X_test)
    cls_metrics = evaluate_classification(np.asarray(y_test_cls), test_cls_preds, test_cls_proba)
    unique_pred_classes = len(np.unique(test_cls_preds))
    class_collapse = unique_pred_classes <= 1 or cls_metrics.get("balanced_accuracy", 0.0) <= 0.334

    test_reg_preds = reg.predict(X_test)
    reg_metrics = evaluate_regression(np.asarray(y_test_reg), test_reg_preds)

    # 4. Financial Backtest on Test set
    signals = pd.Series((test_cls_preds == 2).astype(int), index=test_df.index)
    backtester = FinancialBacktester()
    backtest_metrics = backtester.run_backtest(test_df, signals)

    results = {
        "experiment": "Experiment B: Fundamental Only",
        "model_type": "RandomForestClassifier",
        "horizon_days": horizon_days,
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
                "version": f"fund_only_v1.3_all_psx_{horizon_days}d_rf",
                "model_type": "RandomForestClassifier",
                "horizon_days": horizon_days,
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
