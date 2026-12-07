"""Unit tests for Machine Learning Model Training & Evaluation Engine (Step 4).

Validates multi-class direction classifier, continuous return regressor,
walk-forward evaluation metrics, and live INVESTOPAK prediction pipeline.
"""
import numpy as np
import pytest

from backend.ml_engine import (
    compute_financial_performance,
    evaluate_experiment,
    predict_stock_ml,
    train_production_models,
)
from backend.dataset_builder import build_stock_dataset


def test_financial_performance_simulator():
    """Verify strategy backtest calculations (trade-level returns, Sharpe, win rate, profit factor)."""
    # Synthetic sequence of 20-day returns and predicted directions
    np.random.seed(42)
    y_true_ret = np.array([5.0, -2.0, 8.0, -4.0, 6.0, 1.0, -3.0, 7.0])
    y_pred_dir = np.array([2,    1,    2,    0,    2,   1,    0,    2])   # 2=Bullish, 1=Sideways, 0=Bearish

    perf = compute_financial_performance(y_true_ret, y_pred_dir)
    assert perf["active_trades_count"] == 4  # exactly 4 Bullish trades
    assert perf["win_rate_pct"] == 100.0     # all 4 Bullish trades had positive return (5, 8, 6, 7)
    assert perf["mean_trade_return_pct"] == 6.5
    assert perf["median_trade_return_pct"] == 6.5
    assert perf["benchmark_mean_return_pct"] == 2.25
    assert perf["excess_return_pct"] == 4.25
    assert perf["profit_factor"] == 99.0
    assert perf["max_gain_pct"] == 8.0
    assert perf["worst_single_trade_pct"] == 5.0
    assert perf["sharpe_ratio"] > 0.0
    assert perf["non_compounded_trade_level"] is True


def test_train_and_predict_production_models():
    """Verify production model training and live stock inference."""
    # Train production models on benchmark universe
    train_res = train_production_models(symbols=["OGDC", "SYS"], save_to_disk=False)
    assert train_res["status"] == "success"
    assert train_res["samples"] > 1000
    assert train_res["features"] == 65

    # Run live inference on OGDC
    pred = predict_stock_ml("OGDC", current_price=310.0)
    assert pred["symbol"] == "OGDC"
    assert pred["current_price"] == 310.0
    assert pred["prediction_horizon_days"] == 20

    # ML Prediction validation
    ml = pred["ml_prediction"]
    assert ml["direction"] in ["Bullish", "Sideways", "Bearish"]
    assert ml["direction_code"] in [0, 1, 2]
    assert 0.0 <= ml["confidence_pct"] <= 100.0
    probs = ml["probabilities"]
    assert set(probs.keys()) == {"Bullish", "Sideways", "Bearish"}
    assert np.isclose(sum(probs.values()), 100.0, atol=1.0)
    assert isinstance(ml["expected_return_20d_pct"], float)

    # Technical Analysis validation
    tech = pred["technical_analysis"]
    assert 0.0 <= tech["score"] <= 100.0
    assert tech["rating"] in ["Strong Bullish", "Bullish", "Neutral", "Bearish", "Strong Bearish"]
    assert "trend" in tech["subscores"]

    # Fundamental Analysis validation
    fund = pred["fundamental_analysis"]
    assert 0.0 <= fund["score"] <= 100.0
    assert "profitability" in fund["subscores"]
    assert fund["data_origin"] in ["postgres", "benchmark_curated", "local_parquet"]

    # Key drivers
    assert len(pred["key_drivers"]) >= 5


def test_evaluate_experiment():
    """Verify walk-forward evaluation on Experiment C."""
    df_ogdc = build_stock_dataset("OGDC", horizon=20)
    eval_res = evaluate_experiment(df_ogdc, experiment="C", n_splits=3, horizon=20)

    assert eval_res["experiment"] == "C"
    assert eval_res["feature_count"] == 65
    assert eval_res["folds_evaluated"] == 3
    assert len(eval_res["fold_summary"]) == 3

    clf_m = eval_res["classification_metrics"]
    assert 0.0 <= clf_m["accuracy_pct"] <= 100.0
    assert 0.0 <= clf_m["macro_f1"] <= 1.0
    assert clf_m["confusion_matrix"]["labels"] == ["Bearish", "Sideways", "Bullish"]

    reg_m = eval_res["regression_metrics"]
    assert reg_m["mae_pct"] > 0.0
    assert 0.0 <= reg_m["sign_accuracy_pct"] <= 100.0

    fin_m = eval_res["financial_metrics"]
    assert "mean_trade_return_pct" in fin_m
    assert "worst_single_trade_pct" in fin_m
    assert fin_m.get("non_compounded_trade_level") is True
    assert "sharpe_ratio" in fin_m


def test_purged_splitter_multi_stock_no_trading_date_overlap():
    """Prove PurgedWalkForwardSplitter enforces >= horizon trading dates gap across multi-stock panels."""
    import pandas as pd
    from backend.dataset_builder import PurgedWalkForwardSplitter

    # Simulate 100 trading days x 5 stocks = 500 rows with multi-stock repeated dates
    dates = pd.bdate_range("2023-01-02", periods=100)
    idx = dates.repeat(5)
    X = pd.DataFrame({"f1": np.arange(len(idx), dtype=float)}, index=idx)
    splitter = PurgedWalkForwardSplitter(n_splits=3, horizon=20, embargo_pct=0.0)
    for train_idx, test_idx in splitter.split(X):
        if len(train_idx) == 0:
            continue
        max_tr_date = X.index[train_idx[-1]]
        min_te_date = X.index[test_idx[0]]
        gap_bdays = int(np.sum((dates > max_tr_date) & (dates <= min_te_date)))
        assert gap_bdays >= 20, f"Forward label overlap! Trading-date gap={gap_bdays} < 20"


def test_purged_splitter_suspended_stock_label_end_date_purge():
    """Prove PurgedWalkForwardSplitter purges rows whose label_end_date crosses test_start (suspended stocks)."""
    import pandas as pd
    from backend.dataset_builder import PurgedWalkForwardSplitter

    dates = pd.bdate_range("2023-01-02", periods=120)
    idx = dates.repeat(2)
    # Normal stock ends h=20 sessions later; suspended stock has a row whose label_end_date is 60 days later!
    end_dates = pd.Series(idx + pd.offsets.BDay(20), index=np.arange(len(idx)))
    end_dates.iloc[20] = dates[-1]
    X = pd.DataFrame({"f1": np.arange(len(idx), dtype=float)}, index=idx)
    splitter = PurgedWalkForwardSplitter(n_splits=3, horizon=20, embargo_pct=0.0)
    for train_idx, test_idx in splitter.split(X, label_end_dates=end_dates):
        if len(train_idx) == 0:
            continue
        test_start_dt = X.index[test_idx[0]]
        assert (pd.to_datetime(end_dates.iloc[train_idx]) < test_start_dt).all()


def test_eligible_psx_universe_excludes_archives():
    """Prove multi-stock historical dumps and indices are excluded from eligible equities."""
    from backend.ml_engine import get_eligible_psx_universe

    elig, excl = get_eligible_psx_universe(min_bars=252)
    elig_set = set(elig)
    for forbidden in ("SARMAAYA_ALL_HISTORICAL_DATA", "PSX_2025_FULL_DATA", "PSX_2005_FULL_DATA", "KSE100", "PSX"):
        assert forbidden not in elig_set
    assert len(elig) >= 450
    assert "OGDC" in elig_set


