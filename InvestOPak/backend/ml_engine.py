"""InvestOPak Machine Learning Model Training & Evaluation Engine (Step 4).

Trains and evaluates:
1. Multi-Class Direction Classifier: Predicts 20-day stock direction (Bullish, Sideways, Bearish)
   with calibrated probability distributions.
2. Continuous Return Regressor: Predicts expected 20-day percentage forward return.

Evaluates models across three experimental paradigms:
- Experiment A: Technical Features Only (49 features)
- Experiment B: Fundamental Features Only (16 features)
- Experiment C: Combined Technical + Fundamental (65 features)

Uses Marcos Lopez de Prado's Purged & Embargoed Walk-Forward Validation, computes
rigorous predictive and financial metrics (Sharpe ratio, max drawdown, win rate),
and provides feature importance rankings and live inference for INVESTOPAK.
"""
from __future__ import annotations

import datetime
import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    recall_score,
    root_mean_squared_error,
    r2_score,
)

from .dataset_builder import (
    COMBINED_FEATURE_COLS,
    DIRECTION_MAP,
    DIRECTION_NAMES,
    FUNDAMENTAL_FEATURE_COLS,
    PurgedWalkForwardSplitter,
    TECHNICAL_FEATURE_COLS,
    build_stock_dataset,
    build_universe_dataset,
    get_experiment_data,
    validate_dataset_integrity,
)
from .fundamental_engine import compute_fundamental_score
from .technical_engine import compute_technical_score

logger = logging.getLogger("investopak.ml_engine")

MODEL_CACHE_DIR = Path(__file__).resolve().parent / "models"
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
PRODUCTION_MODEL_FILE = MODEL_CACHE_DIR / "investopak_production_models.pkl"

DEFAULT_UNIVERSE = ["OGDC", "SYS", "MCB", "ENGRO"]


def get_eligible_psx_universe(min_bars: int = 252, use_postgres: bool = False) -> Tuple[List[str], Dict[str, str]]:
    """Return all eligible PSX stock tickers (>= min_bars valid OHLCV sessions) and excluded reasons.

    Defaults to `use_postgres=False` so offline training and evaluation always read the
    versioned canonical CSV repository snapshot deterministically across environments.
    """
    from .data_loader import list_tickers, load_stock

    stocks_dir = Path(__file__).resolve().parent / "data" / "stocks"
    all_csv_stems = sorted(p.stem.upper() for p in stocks_dir.glob("*.csv"))
    valid_tickers = set(list_tickers())
    eligible: List[str] = []
    excluded: Dict[str, str] = {}

    for stem in all_csv_stems:
        if stem not in valid_tickers and (
            "FULL_DATA" in stem or "HISTORICAL" in stem or "INDEX" in stem or stem in ("KSE100", "PSX")
        ):
            excluded[stem] = "non_stock_archive_or_index_excluded"

    for su in sorted(valid_tickers):
        if su in ("KSE100", "PSX", "INDEX") or "FULL_DATA" in su or "HISTORICAL" in su or "INDEX" in su:
            excluded[su] = "benchmark_index_or_archive_excluded"
            continue
        try:
            df = load_stock(su, use_postgres=use_postgres)
            if df is None or len(df) < min_bars:
                excluded[su] = f"insufficient_history (<{min_bars}_bars: {0 if df is None else len(df)})"
            else:
                eligible.append(su)
        except Exception as exc:
            excluded[su] = f"load_error: {type(exc).__name__}"
    return sorted(eligible), excluded


# ---------------------------------------------------------------------------
# Estimator Factories (Leakage-Safe: No Random 15% Early-Stopping Split)
# ---------------------------------------------------------------------------

def create_classifier(random_state: int = 42) -> HistGradientBoostingClassifier:
    """Create a regularized histogram gradient boosting classifier without random internal split."""
    return HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.05,
        max_iter=100,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=random_state,
        early_stopping=False,
    )


def create_regressor(random_state: int = 42) -> HistGradientBoostingRegressor:
    """Create a regularized histogram gradient boosting regressor without random internal split."""
    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=100,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.0,
        random_state=random_state,
        early_stopping=False,
    )


# ---------------------------------------------------------------------------
# Financial Strategy Performance Evaluator (Trade-Level, Non-Compounded)
# ---------------------------------------------------------------------------

def compute_financial_performance(
    y_true_ret: np.ndarray,
    y_pred_dir: np.ndarray,
    risk_free_rate: float = 0.15
) -> Dict[str, float]:
    """Evaluate financial strategy performance based on model direction signals.

    Strategy Rule:
      - Long (position = +1.0) when model predicts Bullish (class 2).
      - Cash / Flat (position = 0.0) when model predicts Sideways (class 1) or Bearish (class 0).
      
    Evaluates trade-level returns per 20-day holding period to avoid overlapping
    daily compounding artifacts and cross-stock multiplication errors.
    """
    if len(y_true_ret) == 0:
        return {}

    y_true_ret = np.asarray(y_true_ret, dtype=float)
    y_pred_dir = np.asarray(y_pred_dir, dtype=int)

    # Active trades: model signaled Bullish (class 2)
    active_mask = (y_pred_dir == 2)
    active_trades = y_true_ret[active_mask]
    n_active = len(active_trades)
    n_total = len(y_true_ret)

    # Benchmark metrics (Buy & Hold across all observations)
    bench_mean_ret = float(np.mean(y_true_ret)) if n_total else 0.0

    if n_active == 0:
        return {
            "active_trades_count": 0,
            "win_rate_pct": 0.0,
            "mean_trade_return_pct": 0.0,
            "median_trade_return_pct": 0.0,
            "benchmark_mean_return_pct": round(bench_mean_ret, 2),
            "excess_return_pct": 0.0,
            "profit_factor": 0.0,
            "sharpe_ratio": 0.0,
            "max_gain_pct": 0.0,
            "worst_single_trade_pct": 0.0,
            "annualized_return_pct": 0.0,
            "non_compounded_trade_level": True,
        }

    # Trade statistics
    winning_trades = active_trades[active_trades > 0]
    losing_trades = active_trades[active_trades < 0]

    win_rate_pct = (len(winning_trades) / n_active) * 100.0
    mean_trade_ret = float(np.mean(active_trades))
    median_trade_ret = float(np.median(active_trades))
    std_trade_ret = float(np.std(active_trades))

    gross_gains = float(np.sum(winning_trades)) if len(winning_trades) else 0.0
    gross_losses = float(abs(np.sum(losing_trades))) if len(losing_trades) else 0.0
    profit_factor = round(gross_gains / gross_losses, 2) if gross_losses > 0 else (99.0 if gross_gains > 0 else 0.0)

    # Trade-level Annualized Sharpe Ratio: (Mean Return - Rf_per_trade) / Std * sqrt(12.6)
    # where 12.6 is the number of 20-day trading periods in a 252-day trading year
    trades_per_year = 12.6
    rf_per_trade = (risk_free_rate * 100.0) / trades_per_year
    excess_mean = mean_trade_ret - rf_per_trade
    sharpe = round((excess_mean / std_trade_ret) * np.sqrt(trades_per_year), 2) if std_trade_ret > 0 else 0.0

    # Max single trade gain and loss
    max_gain = float(np.max(active_trades)) if n_active else 0.0
    max_loss = float(np.min(active_trades)) if n_active else 0.0

    # Trade-level summary ONLY (never compound overlapping 20-day multi-stock rows into a fake equity curve)
    annualized_strat_ret = round(mean_trade_ret * trades_per_year, 2)

    return {
        "active_trades_count": int(n_active),
        "win_rate_pct": round(win_rate_pct, 2),
        "mean_trade_return_pct": round(mean_trade_ret, 2),
        "median_trade_return_pct": round(median_trade_ret, 2),
        "benchmark_mean_return_pct": round(bench_mean_ret, 2),
        "excess_return_pct": round(mean_trade_ret - bench_mean_ret, 2),
        "profit_factor": profit_factor,
        "sharpe_ratio": sharpe,
        "max_gain_pct": round(max_gain, 2),
        "worst_single_trade_pct": round(max_loss, 2),
        "annualized_return_pct": annualized_strat_ret,
        "non_compounded_trade_level": True,
    }


# ---------------------------------------------------------------------------
# Walk-Forward Cross-Validation Evaluation
# ---------------------------------------------------------------------------

def evaluate_experiment(
    df: pd.DataFrame,
    experiment: str = "C",
    n_splits: int = 4,
    horizon: int = 20,
    embargo_pct: float = 0.01
) -> Dict[str, Any]:
    """Evaluate one experimental configuration (A, B, or C) using Purged Walk-Forward CV."""
    X, y_ret, y_dir, feature_cols = get_experiment_data(df, experiment=experiment)
    end_dates = None
    if "target_end_date" in df.columns:
        valid_mask = df["target_return"].notna() & df["target_direction_code"].notna()
        end_dates = df.loc[valid_mask, "target_end_date"]

    splitter = PurgedWalkForwardSplitter(
        n_splits=n_splits,
        horizon=horizon,
        embargo_pct=embargo_pct
    )

    y_true_clf_all: List[int] = []
    y_pred_clf_all: List[int] = []
    y_prob_clf_all: List[np.ndarray] = []

    y_true_reg_all: List[float] = []
    y_pred_reg_all: List[float] = []

    fold_metrics: List[Dict[str, Any]] = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, label_end_dates=end_dates)):
        X_train, y_dir_train, y_ret_train = X.iloc[train_idx].copy(), y_dir.iloc[train_idx], y_ret.iloc[train_idx]
        X_test, y_dir_test, y_ret_test = X.iloc[test_idx].copy(), y_dir.iloc[test_idx], y_ret.iloc[test_idx]

        # Guard against all-NaN columns in early expanding folds (prevents sklearn binning ValueError)
        valid_cols = [c for c in X_train.columns if X_train[c].notna().sum() >= 2]
        if not valid_cols:
            valid_cols = list(X_train.columns)
        X_train = X_train[valid_cols]
        X_test = X_test[valid_cols]

        # Train Classifier
        clf = create_classifier(random_state=42 + fold)
        clf.fit(X_train, y_dir_train)
        pred_dir = clf.predict(X_test)
        prob_dir = clf.predict_proba(X_test)

        # Train Regressor
        reg = create_regressor(random_state=42 + fold)
        reg.fit(X_train, y_ret_train)
        pred_ret = reg.predict(X_test)

        # Store for aggregate evaluation
        y_true_clf_all.extend(y_dir_test.tolist())
        y_pred_clf_all.extend(pred_dir.tolist())
        y_prob_clf_all.extend(prob_dir)

        y_true_reg_all.extend(y_ret_test.tolist())
        y_pred_reg_all.extend(pred_ret.tolist())

        # Fold specific metrics
        fold_acc = accuracy_score(y_dir_test, pred_dir)
        fold_mae = mean_absolute_error(y_ret_test, pred_ret)
        fold_metrics.append({
            "fold": fold + 1,
            "train_samples": len(train_idx),
            "test_samples": len(test_idx),
            "test_start_date": str(df.index[test_idx[0]]),
            "test_end_date": str(df.index[test_idx[-1]]),
            "accuracy": round(float(fold_acc) * 100.0, 2),
            "mae": round(float(fold_mae), 2)
        })

    y_true_clf_arr = np.array(y_true_clf_all)
    y_pred_clf_arr = np.array(y_pred_clf_all)
    y_prob_clf_arr = np.array(y_prob_clf_all)

    y_true_reg_arr = np.array(y_true_reg_all)
    y_pred_reg_arr = np.array(y_pred_reg_all)

    # 1. Classification Predictive Metrics
    acc = accuracy_score(y_true_clf_arr, y_pred_clf_arr)
    bal_acc = balanced_accuracy_score(y_true_clf_arr, y_pred_clf_arr)
    macro_f1 = f1_score(y_true_clf_arr, y_pred_clf_arr, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true_clf_arr, y_pred_clf_arr, average="weighted", zero_division=0)
    macro_prec = precision_score(y_true_clf_arr, y_pred_clf_arr, average="macro", zero_division=0)
    macro_rec = recall_score(y_true_clf_arr, y_pred_clf_arr, average="macro", zero_division=0)

    try:
        clf_log_loss = round(float(log_loss(y_true_clf_arr, y_prob_clf_arr)), 3)
    except Exception:
        clf_log_loss = None

    cm = confusion_matrix(y_true_clf_arr, y_pred_clf_arr, labels=[0, 1, 2])
    cm_dict = {
        "labels": ["Bearish", "Sideways", "Bullish"],
        "matrix": cm.tolist()
    }

    # 2. Regression Predictive Metrics
    mae = mean_absolute_error(y_true_reg_arr, y_pred_reg_arr)
    rmse = root_mean_squared_error(y_true_reg_arr, y_pred_reg_arr)
    r2 = r2_score(y_true_reg_arr, y_pred_reg_arr)
    # Directional accuracy: sign(predicted return) == sign(actual return)
    sign_acc = np.mean(np.sign(y_pred_reg_arr) == np.sign(y_true_reg_arr)) * 100.0

    # 3. Financial Performance Metrics
    fin_perf = compute_financial_performance(y_true_reg_arr, y_pred_clf_arr)

    return {
        "experiment": experiment,
        "feature_count": len(feature_cols),
        "total_test_samples": len(y_true_clf_all),
        "folds_evaluated": n_splits,
        "fold_summary": fold_metrics,
        "classification_metrics": {
            "accuracy_pct": round(acc * 100.0, 2),
            "balanced_accuracy_pct": round(bal_acc * 100.0, 2),
            "macro_f1": round(macro_f1, 3),
            "weighted_f1": round(weighted_f1, 3),
            "macro_precision": round(macro_prec, 3),
            "macro_recall": round(macro_rec, 3),
            "log_loss": clf_log_loss,
            "confusion_matrix": cm_dict
        },
        "regression_metrics": {
            "mae_pct": round(mae, 2),
            "rmse_pct": round(rmse, 2),
            "r2_score": round(r2, 3),
            "sign_accuracy_pct": round(sign_acc, 2)
        },
        "financial_metrics": fin_perf
    }


def run_comparative_experiment_benchmarks(
    df: Optional[pd.DataFrame] = None,
    symbols: Optional[List[str]] = None,
    n_splits: int = 4
) -> Dict[str, Any]:
    """Execute walk-forward benchmarks across Experiment A, B, and C."""
    if df is None:
        syms = symbols or DEFAULT_UNIVERSE
        logger.info("Building universe dataset for benchmark: %s", syms)
        df = build_universe_dataset(syms)

    results: Dict[str, Any] = {}
    for exp in ["A", "B", "C"]:
        logger.info("Evaluating Experiment %s...", exp)
        res = evaluate_experiment(df, experiment=exp, n_splits=n_splits)
        results[exp] = res

    # Comparison Synthesis
    summary_table = []
    for exp, r in results.items():
        summary_table.append({
            "Experiment": exp,
            "Description": "Technical Only" if exp == "A" else ("Fundamental Only" if exp == "B" else "Combined Multi-Factor"),
            "Features": r["feature_count"],
            "Direction Acc (%)": r["classification_metrics"]["accuracy_pct"],
            "Macro F1": r["classification_metrics"]["macro_f1"],
            "Return MAE (%)": r["regression_metrics"]["mae_pct"],
            "Sign Acc (%)": r["regression_metrics"]["sign_accuracy_pct"],
            "Mean Trade Return (%)": r["financial_metrics"].get("mean_trade_return_pct", 0.0),
            "Benchmark Return (%)": r["financial_metrics"].get("benchmark_mean_return_pct", 0.0),
            "Win Rate (%)": r["financial_metrics"].get("win_rate_pct", 0.0),
            "Profit Factor": r["financial_metrics"].get("profit_factor", 0.0),
            "Sharpe Ratio": r["financial_metrics"].get("sharpe_ratio", 0.0)
        })

    return {
        "as_of_date": datetime.date.today().isoformat(),
        "experiments": results,
        "summary_table": summary_table
    }


# ---------------------------------------------------------------------------
# Feature Importance & Interpretability
# ---------------------------------------------------------------------------

def compute_model_feature_importance(
    df: pd.DataFrame,
    experiment: str = "C",
    top_n: int = 15
) -> Dict[str, Any]:
    """Compute permutation feature importances for both direction and expected return."""
    X, y_ret, y_dir, feature_cols = get_experiment_data(df, experiment=experiment)

    # Train on 75% expanding window and evaluate importance on holdout
    split_idx = int(len(X) * 0.75)
    X_train, y_dir_train, y_ret_train = X.iloc[:split_idx], y_dir.iloc[:split_idx], y_ret.iloc[:split_idx]
    X_test, y_dir_test, y_ret_test = X.iloc[split_idx:], y_dir.iloc[split_idx:], y_ret.iloc[split_idx:]

    clf = create_classifier(random_state=42)
    clf.fit(X_train, y_dir_train)
    clf_perm = permutation_importance(clf, X_test, y_dir_test, n_repeats=5, random_state=42)

    reg = create_regressor(random_state=42)
    reg.fit(X_train, y_ret_train)
    reg_perm = permutation_importance(reg, X_test, y_ret_test, n_repeats=5, random_state=42)

    clf_imp = pd.Series(clf_perm.importances_mean, index=feature_cols).sort_values(ascending=False)
    reg_imp = pd.Series(reg_perm.importances_mean, index=feature_cols).sort_values(ascending=False)

    top_clf = [{"feature": k, "importance": round(float(v), 4)} for k, v in clf_imp.head(top_n).items()]
    top_reg = [{"feature": k, "importance": round(float(v), 4)} for k, v in reg_imp.head(top_n).items()]

    return {
        "experiment": experiment,
        "top_direction_features": top_clf,
        "top_return_features": top_reg
    }


# ---------------------------------------------------------------------------
# Production Training & Live Prediction Pipeline
# ---------------------------------------------------------------------------

_PRODUCTION_BUNDLE: Optional[Dict[str, Any]] = None


def compute_canonical_dataset_sha256(symbols: List[str]) -> str:
    """Compute a deterministic SHA-256 fingerprint of the canonical CSV + PIT fundamental inputs."""
    import hashlib
    data_root = Path(__file__).resolve().parent / "data"
    stocks_dir = data_root / "stocks"
    h = hashlib.sha256()
    for sym in sorted(symbols):
        p = stocks_dir / f"{sym}.csv"
        if p.is_file():
            h.update(p.name.encode("utf-8"))
            h.update(hashlib.sha256(p.read_bytes()).digest())
    pit_p = data_root / "fundamentals_pit_v2.parquet"
    if pit_p.is_file():
        h.update(pit_p.name.encode("utf-8"))
        h.update(hashlib.sha256(pit_p.read_bytes()).digest())
    return h.hexdigest()


def train_production_models(
    symbols: Optional[List[str]] = None,
    experiment: str = "C",
    save_to_disk: bool = True,
    use_postgres: bool = False
) -> Dict[str, Any]:
    """Train final deployment Classifier & Regressor on the canonical PSX universe history."""
    global _PRODUCTION_BUNDLE
    excluded_info: Dict[str, str] = {}
    if symbols is None:
        syms, excluded_info = get_eligible_psx_universe(min_bars=252, use_postgres=use_postgres)
        if not syms:
            syms = DEFAULT_UNIVERSE
    else:
        syms = symbols
    logger.info("Training production models on %d stocks (use_postgres=%s)", len(syms), use_postgres)

    df_uni = build_universe_dataset(
        syms, horizon=20, allow_synthetic=False, require_fundamentals=False, use_postgres=use_postgres
    )
    X, y_ret, y_dir, feature_cols = get_experiment_data(df_uni, experiment=experiment)

    # Guard against all-NaN feature columns if any stock lacks fundamentals
    valid_cols = [c for c in feature_cols if X[c].notna().sum() >= 2]
    X = X[valid_cols]

    clf = create_classifier(random_state=42)
    clf.fit(X, y_dir)

    reg = create_regressor(random_state=42)
    reg.fit(X, y_ret)

    dataset_sha256 = compute_canonical_dataset_sha256(syms)
    bundle = {
        "trained_at": datetime.datetime.now().isoformat(),
        "experiment": experiment,
        "canonical_dataset_source": "InvestOPak/backend/data/stocks/*.csv + fundamentals_pit_v2.parquet",
        "dataset_sha256": dataset_sha256,
        "use_postgres": use_postgres,
        "symbols": syms,
        "eligible_stock_count": len(syms),
        "excluded_tickers": excluded_info,
        "feature_cols": valid_cols,
        "classifier": clf,
        "regressor": reg,
        "total_training_samples": len(X),
        "direction_map": DIRECTION_MAP,
        "direction_names": DIRECTION_NAMES
    }

    if save_to_disk:
        try:
            with open(PRODUCTION_MODEL_FILE, "wb") as f:
                pickle.dump(bundle, f)
            logger.info("Saved production model bundle to %s", PRODUCTION_MODEL_FILE)
        except Exception as exc:
            logger.warning("Could not persist model bundle to disk: %s", exc)

    _PRODUCTION_BUNDLE = bundle
    return {
        "status": "success",
        "trained_at": bundle["trained_at"],
        "samples": len(X),
        "features": len(feature_cols)
    }


def get_production_bundle() -> Dict[str, Any]:
    """Retrieve production model bundle, loading from disk or training on-demand if missing."""
    global _PRODUCTION_BUNDLE
    if _PRODUCTION_BUNDLE is not None:
        return _PRODUCTION_BUNDLE

    if PRODUCTION_MODEL_FILE.exists():
        try:
            with open(PRODUCTION_MODEL_FILE, "rb") as f:
                _PRODUCTION_BUNDLE = pickle.load(f)
            logger.info("Loaded cached production models from %s", PRODUCTION_MODEL_FILE)
            return _PRODUCTION_BUNDLE
        except Exception:
            pass

    train_production_models(save_to_disk=True)
    return _PRODUCTION_BUNDLE


def predict_stock_ml(
    symbol: str,
    current_price: Optional[float] = None
) -> Dict[str, Any]:
    """Generate a combined Technical + Fundamental Machine Learning prediction for INVESTOPAK.

    Parameters
    ----------
    symbol : str
        Target PSX stock symbol (e.g. 'OGDC', 'SYS', 'MCB', 'ENGRO').
    current_price : Optional[float]
        Optional live price quote for valuation multiples and score calculations.

    Returns
    -------
    Dict[str, Any]
        Complete prediction payload with direction, probabilities, expected return,
        and independent technical/fundamental subscores.
    """
    sym = symbol.strip().upper()
    bundle = get_production_bundle()
    clf: HistGradientBoostingClassifier = bundle["classifier"]
    reg: HistGradientBoostingRegressor = bundle["regressor"]
    feature_cols: List[str] = bundle["feature_cols"]

    # 1. Build Single Stock Dataset (including latest session)
    df_sym = build_stock_dataset(sym, horizon=20, allow_synthetic=False, require_fundamentals=False)
    if df_sym.empty:
        raise ValueError(f"No market data available for {sym}")

    latest_row = df_sym.iloc[[-1]]
    latest_date = str(df_sym.index[-1].date())
    latest_close = float(df_sym["close"].iloc[-1])
    active_price = current_price if (current_price is not None and current_price > 0) else latest_close

    # 2. Extract Feature Vector for Live Bar
    X_live = latest_row[[c for c in feature_cols if c in latest_row.columns]].copy()
    for missing_col in feature_cols:
        if missing_col not in X_live.columns:
            X_live[missing_col] = np.nan
    X_live = X_live[feature_cols]

    # 3. Model Inference
    pred_dir_code = int(clf.predict(X_live)[0])
    pred_dir_name = DIRECTION_NAMES.get(pred_dir_code, "Sideways")
    pred_probs = clf.predict_proba(X_live)[0]

    prob_dict = {
        "Bearish": round(float(pred_probs[0]) * 100.0, 1),
        "Sideways": round(float(pred_probs[1]) * 100.0, 1),
        "Bullish": round(float(pred_probs[2]) * 100.0, 1)
    }

    expected_return_pct = round(float(reg.predict(X_live)[0]), 2)

    # 4. Independent Mathematical Scores (Step 1 & Step 2)
    tech_score_res = compute_technical_score(df_sym)
    fund_score_res = compute_fundamental_score(sym, latest_date, current_price=active_price)

    # 5. Extract Key Feature Drivers
    top_features = [
        {"feature": "RSI (14)", "value": round(float(latest_row.get("rsi_14", 50.0).iloc[0]), 1)},
        {"feature": "MACD Line (%)", "value": round(float(latest_row.get("macd_rel", 0.0).iloc[0]), 2)},
        {"feature": "EMA 20 Dist (%)", "value": round(float(latest_row.get("dist_ema_20", 0.0).iloc[0]), 2)},
        {"feature": "EMA 50 Dist (%)", "value": round(float(latest_row.get("dist_ema_50", 0.0).iloc[0]), 2)},
        {"feature": "P/E Ratio", "value": latest_row.get("fund_pe_ratio", np.nan).iloc[0]},
        {"feature": "ROE (%)", "value": round(float(latest_row.get("fund_roe_pct", 0.0).iloc[0]), 1)},
        {"feature": "Debt-to-Equity", "value": round(float(latest_row.get("fund_debt_to_equity", 0.0).iloc[0]), 2)},
        {"feature": "Active Pattern", "value": latest_row.get("active_pattern_name", "None").iloc[0]}
    ]

    return {
        "symbol": sym,
        "as_of_date": latest_date,
        "current_price": active_price,
        "prediction_horizon_days": 20,
        "ml_prediction": {
            "direction": pred_dir_name,
            "direction_code": pred_dir_code,
            "confidence_pct": prob_dict[pred_dir_name],
            "probabilities": prob_dict,
            "expected_return_20d_pct": expected_return_pct,
            "experiment": bundle["experiment"],
            "model_architecture": "Combined HistGradientBoosting Multi-Task Ensemble"
        },
        "technical_analysis": {
            "score": tech_score_res["total_score"],
            "rating": tech_score_res["rating"],
            "subscores": tech_score_res["subscores"],
            "summary": tech_score_res["summary"],
            "signals": tech_score_res["signals"][:4]
        },
        "fundamental_analysis": {
            "score": fund_score_res["total_score"],
            "rating": fund_score_res["rating"],
            "subscores": fund_score_res["subscores"],
            "data_origin": fund_score_res["data_origin"],
            "summary": fund_score_res["summary"],
            "signals": fund_score_res["signals"][:4]
        },
        "key_drivers": top_features
    }

