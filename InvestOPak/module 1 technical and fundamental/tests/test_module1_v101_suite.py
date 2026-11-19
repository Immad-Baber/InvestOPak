"""Comprehensive 20-Point Automated Test Suite for InvestOPak Module 1 (Module 0 v1.0.1).

Covers all 20 Section 17 testing requirements plus deliberate future-leakage rejection tests:
1. Module 0 read-only dataset loading.
2. Dataset schema validation.
3. Ticker and date alignment.
4. Target calculation (20 actual trading sessions, never across ticker boundaries).
5. No target leakage (deliberate injection rejected).
6. Chronological train/test splitting.
7. Purging of overlapping label windows (train target_end_date < val_start_date).
8. Fundamental publication-date eligibility (deliberate future publication timestamp rejected).
9. Financial statement staleness handling.
10. Missing fundamentals handling & fallback.
11. Technical feature warm-up enforcement.
12. Train-only preprocessing (test distribution cannot alter train-fitted medians/sector map).
13. Classification probability normalization (unit sum & [0,1] bounds).
14. Regression output validity (finite, separate estimator from classifier).
15. Model artifact loading (all 3 v1.0.1 experiments + preprocessor + calibrator).
16. SHAP explanation consistency (additivity base + sum(phi) == prediction & non-contradiction).
17. Historical prediction timestamps (`as_of` strictly excludes future observations).
18. Unknown ticker handling (`status == 'inactive'`, never invents predictions).
19. API endpoints (`/health`, `/predict/{ticker}`, `/explain/{ticker}`, `/models`, `/evaluation`).
20. Reproducible experiment results (fixed random seed produces identical predictions).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

MODULE_DIR = Path(__file__).resolve().parent.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from api.app import app as standalone_app
from config import settings
from data_sources.module0_loader import (
    Module0ReadOnlyLoader,
    assert_strict_pit_integrity,
    validate_dataframe_schema,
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
    build_supervised_dataset_v101,
)
from models.classifier import XGBoostDirectionClassifier
from models.model_registry import ModelRegistry
from models.predict import predict_stock
from models.regressor import XGBoostReturnRegressor


def _make_synthetic_panel(n_days: int = 260, tickers: list[str] = ["AAA", "BBB"]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build deterministic synthetic Module 0-schema tables for fast, isolated unit testing."""
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    rng = np.random.default_rng(42)
    rows = []
    for t_idx, tkr in enumerate(tickers):
        base_price = 100.0 + 50.0 * t_idx
        prices = base_price * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=n_days))
        for i, dt in enumerate(dates):
            d_str = dt.strftime("%Y-%m-%d")
            ts = f"{d_str}T15:30:00+05:00"
            fav = f"{dates[max(0, i - 10)].strftime('%Y-%m-%d')}T15:30:00+05:00"
            p = float(prices[i])
            rows.append(
                {
                    "canonical_company_id": f"CID_{tkr}",
                    "original_ticker": tkr,
                    "canonical_ticker": tkr,
                    "effective_ticker": tkr,
                    "trading_date": d_str,
                    "available_from_timestamp": ts,
                    "prediction_timestamp": ts,
                    "open": p * 0.998,
                    "high": p * 1.01,
                    "low": p * 0.99,
                    "close": p,
                    "volume": 100_000.0,
                    "adjustment_status": "RAW_UNADJUSTED_FACTOR_1",
                    "ret_1d": 0.001,
                    "ret_5d": 0.01,
                    "ret_20d": 0.02,
                    "momentum_10d": 0.01,
                    "volatility_20d": 0.02,
                    "sma_20": p * 0.99,
                    "sma_50": p * 0.98,
                    "sma_200": p * 0.95 if i >= 199 else np.nan,
                    "ema_12": p * 0.995,
                    "ema_20": p * 0.99,
                    "ema_26": p * 0.985,
                    "ema_50": p * 0.98,
                    "dist_sma_20_pct": 0.01,
                    "dist_sma_50_pct": 0.02,
                    "dist_sma_200_pct": 0.05 if i >= 199 else np.nan,
                    "dist_ema_20_pct": 0.01,
                    "rsi_14": 55.0,
                    "macd_line": 0.5,
                    "macd_signal": 0.3,
                    "macd_diff": 0.2,
                    "bb_middle": p,
                    "bb_upper": p * 1.04,
                    "bb_lower": p * 0.96,
                    "bb_position": 0.5,
                    "atr_14": p * 0.02,
                    "obv": 1_000_000.0,
                    "volume_ratio_20d": 1.1,
                    "is_warmup_complete_20d": i >= 19,
                    "is_warmup_complete_200d": i >= 199,
                    "has_verified_pit_fundamental": i >= 30,
                    "fund_available_from_timestamp": fav if i >= 30 else pd.NaT,
                    "fund_eps": 12.0 if i >= 30 else np.nan,
                    "fund_revenue_pkr_millions": 5000.0 if i >= 30 else np.nan,
                    "fund_net_income_pkr_millions": 800.0 if i >= 30 else np.nan,
                    "fund_total_assets_pkr_millions": 20000.0 if i >= 30 else np.nan,
                    "fund_total_liabilities_pkr_millions": 11000.0 if i >= 30 else np.nan,
                    "fund_shareholders_equity_pkr_millions": 9000.0 if i >= 30 else np.nan,
                    "fund_operating_cash_flow_pkr_millions": 950.0 if i >= 30 else np.nan,
                    "fund_net_profit_margin_calc": 0.16 if i >= 30 else np.nan,
                    "fund_roa_calc": 0.04 if i >= 30 else np.nan,
                    "fund_roe_calc": 0.09 if i >= 30 else np.nan,
                    "fund_debt_to_assets_calc": 0.55 if i >= 30 else np.nan,
                    "fund_ocf_to_net_income_calc": 1.18 if i >= 30 else np.nan,
                    "fund_revenue_growth_yoy": 0.12 if i >= 30 else np.nan,
                    "fund_earnings_growth_yoy": 0.15 if i >= 30 else np.nan,
                }
            )
    aligned = pd.DataFrame(rows)
    idx_prices = 50000.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.01, size=n_days))
    indices = pd.DataFrame(
        {
            "index_symbol": "KSE100",
            "trading_date": [d.strftime("%Y-%m-%d") for d in dates],
            "open": idx_prices,
            "high": idx_prices * 1.005,
            "low": idx_prices * 0.995,
            "close": idx_prices,
            "volume": 200_000_000.0,
            "pct_change": 0.1,
        }
    )
    registry = pd.DataFrame(
        {
            "canonical_company_id": [f"CID_{t}" for t in tickers],
            "canonical_ticker": tickers,
            "company_name": [f"{t} Corp" for t in tickers],
            "sector_canonical": ["Energy", "Cement"][: len(tickers)],
            "is_financial_sector": [False] * len(tickers),
            "is_kse100": [True] * len(tickers),
        }
    )
    anomalies = pd.DataFrame(
        columns=["ticker", "trading_date", "daily_return_pct", "overnight_gap_pct", "classification", "rationale"]
    )
    return aligned, indices, registry, anomalies


# 1. Module 0 read-only dataset loading
def test_01_module0_readonly_loading():
    loader = Module0ReadOnlyLoader(version="v1.0.1")
    ogdc = loader.load_aligned_feature_view(ticker="OGDC")
    reg = loader.load_company_registry()
    idx = loader.load_market_indices()
    assert not ogdc.empty and len(ogdc) > 1000
    assert not reg.empty and "canonical_ticker" in reg.columns
    assert not idx.empty and "close" in idx.columns


# 2. Dataset schema validation
def test_02_dataset_schema_validation():
    bad_df = pd.DataFrame({"only_one_col": [1, 2, 3]})
    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataframe_schema(bad_df, "aligned_pit_feature_view")


# 3. Ticker and date alignment
def test_03_ticker_and_date_alignment():
    aligned, indices, registry, anomalies = _make_synthetic_panel(n_days=250)
    panel, _ = build_supervised_dataset_v101(aligned, indices, registry, anomalies)
    assert not panel.duplicated(subset=["effective_ticker", "trading_date"]).any()
    assert pd.to_datetime(panel["trading_date"]).is_monotonic_increasing


# 4. Target calculation (20 trading sessions, never crossing ticker boundaries)
def test_04_target_calculation_no_cross_ticker_shift():
    aligned, indices, registry, anomalies = _make_synthetic_panel(n_days=240, tickers=["AAA", "BBB"])
    panel, _ = build_supervised_dataset_v101(aligned, indices, registry, anomalies)
    for tkr, grp in panel.groupby("effective_ticker"):
        grp = grp.sort_values("trading_date").reset_index(drop=True)
        # Last 20 sessions of each ticker MUST have NaN forward target
        assert grp["target_return_20d_pct"].tail(20).isna().all()
        # Exact formula verification at index 10
        expected_ret = ((grp.loc[30, "close"] / grp.loc[10, "close"]) - 1.0) * 100.0
        assert np.isclose(grp.loc[10, "target_return_20d_pct"], expected_ret, atol=1e-6)
        assert grp.loc[10, "target_end_date"] == grp.loc[30, "trading_date"]


# 5. No target leakage (deliberate injection MUST be rejected)
def test_05_no_target_leakage_deliberate_injection():
    assert_no_target_leakage(TECHNICAL_FEATURES_V101)
    assert_no_target_leakage(FUNDAMENTAL_FEATURES_V101)
    assert_no_target_leakage(COMBINED_FEATURES_V101)
    for leaked_col in ["future_close", "target_return_20d_pct", "target_direction_code", "forward_close_20d", "next_session_open"]:
        with pytest.raises(ValueError, match="TARGET LEAKAGE"):
            assert_no_target_leakage(TECHNICAL_FEATURES_V101 + [leaked_col])


# 6. Chronological train/test splitting
def test_06_chronological_splitting():
    aligned, indices, registry, anomalies = _make_synthetic_panel(n_days=500)
    panel, _ = build_supervised_dataset_v101(aligned, indices, registry, anomalies)
    clean = panel[panel["is_eligible_common_clean"]].copy()
    splitter = WalkForwardSplitter(purge_window_days=20, embargo_days=5)
    tr, va, te, meta = splitter.split_purged_chronological(clean)
    assert pd.to_datetime(tr["trading_date"]).max() < pd.to_datetime(va["trading_date"]).min()
    assert pd.to_datetime(va["trading_date"]).max() < pd.to_datetime(te["trading_date"]).min()
    assert meta["zero_overlap_verified"] is True


# 7. Purging of overlapping label windows
def test_07_purging_overlapping_label_windows():
    aligned, indices, registry, anomalies = _make_synthetic_panel(n_days=500)
    panel, _ = build_supervised_dataset_v101(aligned, indices, registry, anomalies)
    clean = panel[panel["is_eligible_common_clean"]].copy()
    splitter = WalkForwardSplitter(purge_window_days=20, embargo_days=5)
    tr, va, te, meta = splitter.split_purged_chronological(clean)
    # Every train row's 20-session target_end_date MUST strictly precede val start
    assert pd.to_datetime(tr["target_end_date"]).max() < pd.to_datetime(va["trading_date"]).min()
    assert pd.to_datetime(va["target_end_date"]).max() < pd.to_datetime(te["trading_date"]).min()
    assert meta["purged_train_to_val_samples"] > 0
    assert meta["purged_val_to_test_samples"] > 0


# 8. Fundamental publication-date eligibility (deliberate future publication date rejected!)
def test_08_deliberate_future_fundamental_publication_rejected():
    aligned, indices, registry, anomalies = _make_synthetic_panel(n_days=230, tickers=["AAA"])
    # Deliberately inject future publication timestamp (+5 days ahead of prediction_timestamp)
    bad = aligned.copy()
    bad.loc[50, "fund_available_from_timestamp"] = "2026-12-31T15:30:00+05:00"
    with pytest.raises(ValueError, match="POINT-IN-TIME LEAKAGE DETECTED"):
        assert_strict_pit_integrity(bad)
    with pytest.raises(ValueError, match="POINT-IN-TIME LEAKAGE DETECTED"):
        build_supervised_dataset_v101(bad, indices, registry, anomalies)


# 9. Financial statement staleness handling
def test_09_financial_statement_staleness_handling():
    aligned, indices, registry, anomalies = _make_synthetic_panel(n_days=260, tickers=["AAA"])
    # Make rows 200..215 carry a 500-day stale statement
    aligned.loc[200:215, "fund_available_from_timestamp"] = "2021-01-01T15:30:00+05:00"
    panel, _ = build_supervised_dataset_v101(aligned, indices, registry, anomalies, max_staleness_days=365)
    stale_rows = panel[panel["fund_statement_age_days"] > 365]
    assert len(stale_rows) > 0
    assert (stale_rows["is_eligible_common_clean"] == False).all()
    assert stale_rows["common_cohort_status"].str.contains("STALE_FUNDAMENTAL").all()


# 10. Missing fundamentals handling
def test_10_missing_fundamentals_handling():
    aligned, indices, registry, anomalies = _make_synthetic_panel(n_days=260, tickers=["AAA"])
    aligned.loc[200:210, "has_verified_pit_fundamental"] = False
    aligned.loc[200:210, "fund_available_from_timestamp"] = pd.NaT
    panel, _ = build_supervised_dataset_v101(aligned, indices, registry, anomalies)
    no_fund = panel[panel["has_verified_pit_fundamental"] == False]
    assert (no_fund["is_eligible_common_clean"] == False).all()


# 11. Technical feature warm-up enforcement
def test_11_technical_feature_warmup():
    aligned, indices, registry, anomalies = _make_synthetic_panel(n_days=260, tickers=["AAA"])
    panel, _ = build_supervised_dataset_v101(aligned, indices, registry, anomalies)
    unwarmed = panel[panel["is_warmup_complete_200d"] == False]
    assert len(unwarmed) > 0
    assert (unwarmed["is_eligible_common_clean"] == False).all()
    assert (unwarmed["is_eligible_full_technical_clean"] == False).all()


# 12. Train-only preprocessing (test distribution cannot alter fitted parameters)
def test_12_train_only_preprocessing():
    aligned, indices, registry, anomalies = _make_synthetic_panel(n_days=260, tickers=["AAA", "BBB"])
    panel, _ = build_supervised_dataset_v101(aligned, indices, registry, anomalies)
    clean = panel[panel["is_eligible_common_clean"]].copy()
    tr = clean.iloc[:40].copy()
    te = clean.iloc[40:].copy()
    te["rsi_14"] = 99999.0  # Extreme test outlier
    te["sector_canonical"] = "UNSEEN_FUTURE_SECTOR"

    prep = TrainOnlyPreprocessor(feature_names=COMBINED_FEATURES_V101, impute_missing=True)
    prep.fit(tr)
    assert prep.feature_medians["rsi_14"] == pytest.approx(55.0, abs=1e-6)
    assert "UNSEEN_FUTURE_SECTOR" not in prep.sector_mapping

    X_te = prep.transform(te)
    assert (X_te["sector_code"] == -1.0).all()
    assert X_te["rsi_14"].max() <= prep.feature_upper_bounds["rsi_14"] + 1e-6


# 13. Classification probability normalization & 14. Regression output validity
def test_13_14_probability_normalization_and_regression_validity():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(150, 6)), columns=[f"f{i}" for i in range(6)])
    y_cls = pd.Series(rng.integers(0, 3, size=150))
    y_reg = pd.Series(rng.normal(1.0, 5.0, size=150))

    clf = XGBoostDirectionClassifier(params={**settings.XGB_CLASSIFIER_PARAMS, "n_estimators": 20}).fit(X, y_cls)
    reg = XGBoostReturnRegressor(params={**settings.XGB_REGRESSOR_PARAMS, "n_estimators": 20}).fit(X, y_reg)

    probs = clf.predict_proba(X)
    assert probs.shape == (150, 3)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    reg_preds = reg.predict(X)
    assert reg_preds.shape == (150,)
    assert np.all(np.isfinite(reg_preds))
    assert clf.model is not reg.model


# 15. Model artifact loading (requires run_experiments.py artifacts)
def test_15_model_artifact_loading():
    reg = ModelRegistry(artifacts_dir=settings.MODELS_V101_DIR)
    for name in ["exp_a_technical_v101", "exp_b_fundamental_v101", "exp_c_combined_v101"]:
        bundle = reg.load_bundle(name)
        assert bundle.classifier.is_fitted
        assert bundle.regressor.is_fitted
        assert bundle.preprocessor is not None and bundle.preprocessor.is_fitted
        assert bundle.calibrator is not None
        assert bundle.metadata["data_version"] == "v1.0.1"


# 16. SHAP explanation consistency
def test_16_shap_explanation_consistency():
    reg = ModelRegistry(artifacts_dir=settings.MODELS_V101_DIR)
    bundle = reg.load_bundle("exp_c_combined_v101")
    explainer = ShapExplainerEngine(bundle)

    res = predict_stock("OGDC", as_of_timestamp="2026-06-15", model_version="exp_c_combined_v101")
    assert res["status"] == "active"
    assert res["shap_additivity_error"] < 0.05
    # Verify predicted direction matches argmax of probabilities (zero contradiction)
    probs = res["probabilities"]
    argmax_dir = max(probs.items(), key=lambda kv: kv[1])[0]
    assert res["direction"] == argmax_dir
    assert abs(sum(probs.values()) - 1.0) <= 0.002


# 17. Historical prediction timestamps (strict as_of isolation)
def test_17_historical_prediction_timestamps():
    res_past = predict_stock("OGDC", as_of_timestamp="2025-06-15", model_version="exp_c_combined_v101")
    assert res_past["status"] == "active"
    assert res_past["trading_date"] <= "2025-06-15"

    res_early = predict_stock("OGDC", as_of_timestamp="2010-06-15", model_version="exp_c_combined_v101")
    # In 2010, no verified PIT fundamentals exist -> must transparently fall back to technical-only
    assert res_early["status"] == "active"
    assert res_early["trading_date"] <= "2010-06-15"
    assert res_early["model_version"] == "exp_a_technical_v101"
    assert any("fallback" in w.lower() for w in res_early["warnings"])


# 18. Unknown ticker handling
def test_18_unknown_ticker_handling():
    res = predict_stock("FAKE_PSX_9999")
    assert res["status"] == "inactive"
    assert "not found" in res["message"].lower()


# 19. API endpoints
def test_19_api_endpoints():
    client = TestClient(standalone_app)

    r_health = client.get("/api/module1/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"
    assert r_health.json()["data_version"] == "v1.0.1"
    assert r_health.json()["production_model_ready"] is True

    r_models = client.get("/api/module1/models")
    assert r_models.status_code == 200
    assert r_models.json()["count"] >= 3

    r_eval = client.get("/api/module1/evaluation")
    assert r_eval.status_code == 200
    eval_data = r_eval.json()
    assert "experiments" in eval_data and "exp_c_combined_v101" in eval_data["experiments"]

    r_pred = client.get("/api/module1/predict/OGDC", params={"as_of": "2026-06-15"})
    assert r_pred.status_code == 200
    p_data = r_pred.json()
    assert p_data["status"] == "active"
    assert p_data["horizon_trading_sessions"] == 20
    assert p_data["direction"] in ("BULLISH", "SIDEWAYS", "BEARISH")
    assert abs(sum(p_data["probabilities"].values()) - 1.0) <= 0.002

    r_exp = client.get("/api/module1/explain/OGDC", params={"as_of": "2026-06-15"})
    assert r_exp.status_code == 200
    assert r_exp.json()["status"] == "active"
    assert "technical_vs_fundamental" in r_exp.json()

    r_unk = client.get("/api/module1/predict/UNKNOWN_XYZ_TICKER")
    assert r_unk.status_code == 200
    assert r_unk.json()["status"] == "inactive"


# 20. Reproducible experiment results (same seed -> identical outputs)
def test_20_reproducible_experiment_results():
    rng = np.random.default_rng(123)
    X = pd.DataFrame(rng.normal(size=(120, 5)), columns=[f"c{i}" for i in range(5)])
    y_c = pd.Series(rng.integers(0, 3, size=120))
    y_r = pd.Series(rng.normal(0.0, 4.0, size=120))

    p_c = {**settings.XGB_CLASSIFIER_PARAMS, "n_estimators": 25, "random_state": 42, "tree_method": "hist"}
    p_r = {**settings.XGB_REGRESSOR_PARAMS, "n_estimators": 25, "random_state": 42, "tree_method": "hist"}

    c1 = XGBoostDirectionClassifier(params=p_c).fit(X, y_c).predict_proba(X)
    c2 = XGBoostDirectionClassifier(params=p_c).fit(X, y_c).predict_proba(X)
    r1 = XGBoostReturnRegressor(params=p_r).fit(X, y_r).predict(X)
    r2 = XGBoostReturnRegressor(params=p_r).fit(X, y_r).predict(X)

    assert np.allclose(c1, c2, atol=1e-7)
    assert np.allclose(r1, r2, atol=1e-7)


# Bonus verification: Next-session execution guard in ProvisionalSignalBacktester
def test_backtest_rejects_same_bar_execution():
    aligned, indices, registry, anomalies = _make_synthetic_panel(n_days=240, tickers=["AAA"])
    panel, _ = build_supervised_dataset_v101(aligned, indices, registry, anomalies)
    sub = panel[panel["is_eligible_common_clean"]].copy()
    bt = ProvisionalSignalBacktester(execution_price_col="next_session_open")
    trades, eq, metrics = bt.run(
        eval_df=sub,
        pred_direction_code=np.full(len(sub), 2),
        pred_bullish_prob=np.full(len(sub), 0.7),
        pred_expected_return_pct=np.full(len(sub), 5.0),
        indices_df=indices,
    )
    assert metrics["status"] == "PROVISIONAL_RAW_PRICE_BACKTEST"
    if not trades.empty:
        # Every executed trade MUST enter strictly after its signal date
        assert (pd.to_datetime(trades["entry_date"]) > pd.to_datetime(trades["signal_date"])).all()
