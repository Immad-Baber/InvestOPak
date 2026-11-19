"""Reusable Module 1 Prediction & Explainability Interface (Module 0 v1.0.1).

Implements Sections 12, 13, and 15:
- `predict_stock(ticker, as_of_timestamp=None, model_version="exp_c_combined_v101")`
- Strict read-only access to Module 0 v1.0.1 verified datasets.
- Historical point-in-time `as_of_timestamp` slicing (zero future leakage).
- Safety & confidence qualification:
  - Unknown ticker / insufficient history -> clear `status: "inactive"` (never invents forecasts).
  - Missing or stale fundamentals (> max_staleness_days) when combined/fundamental model requested ->
    explicit warning & optional qualified fallback to `exp_a_technical_v101` (or error if fundamental-only).
  - Out-of-universe ticker detection & out-of-distribution (OOD) z-score checks against training stats.
  - Validation-grounded confidence category (never calls high max-prob HIGH CONFIDENCE without evidence).
- Preserves independent Technical Score and Fundamental Score alongside ML predictions.
- Faithful exact TreeSHAP explanations matching the served model and calibrated probabilities.
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from ..config import settings
    from ..data_sources.module0_loader import Module0ReadOnlyLoader
    from ..evaluation.metrics import assign_calibrated_confidence_category
    from ..explainability.shap_explainer import ShapExplainerEngine
    from ..features.dataset_builder_v101 import (
        FUNDAMENTAL_FEATURES_V101,
        TECHNICAL_FEATURES_V101,
        compute_kse100_market_context,
    )
    from ..models.model_registry import ModelBundle, ModelRegistry
except (ImportError, ValueError):
    from config import settings
    from data_sources.module0_loader import Module0ReadOnlyLoader
    from evaluation.metrics import assign_calibrated_confidence_category
    from explainability.shap_explainer import ShapExplainerEngine
    from features.dataset_builder_v101 import (
        FUNDAMENTAL_FEATURES_V101,
        TECHNICAL_FEATURES_V101,
        compute_kse100_market_context,
    )
    from models.model_registry import ModelBundle, ModelRegistry

logger = logging.getLogger("investopak.module1.predict")

_BUNDLE_CACHE: Dict[str, Tuple[ModelBundle, ShapExplainerEngine]] = {}
_PANEL_CACHE: Optional[Dict[str, pd.DataFrame]] = None


def clear_prediction_caches() -> None:
    """Clear in-memory model and panel caches (useful after retraining or in tests)."""
    _BUNDLE_CACHE.clear()
    global _PANEL_CACHE
    _PANEL_CACHE = None


def _get_registry() -> ModelRegistry:
    return ModelRegistry(artifacts_dir=settings.MODELS_V101_DIR)


def get_model_and_explainer(model_version: str = settings.DEFAULT_V101_MODEL_VERSION) -> Tuple[ModelBundle, ShapExplainerEngine]:
    """Load and cache a versioned Module 1 v1.0.1 ModelBundle + SHAP explainer."""
    if model_version not in _BUNDLE_CACHE:
        reg = _get_registry()
        bundle = reg.load_bundle(model_version)
        explainer = ShapExplainerEngine(bundle)
        _BUNDLE_CACHE[model_version] = (bundle, explainer)
    return _BUNDLE_CACHE[model_version]


def _get_module0_tables() -> Dict[str, pd.DataFrame]:
    """Load and cache Module 0 v1.0.1 read-only feature & reference tables."""
    global _PANEL_CACHE
    if _PANEL_CACHE is None:
        loader = Module0ReadOnlyLoader(version=settings.MODULE0_DATA_VERSION)
        aligned = loader.load_aligned_feature_view()
        indices = loader.load_market_indices()
        registry = loader.load_company_registry()
        mkt_ctx = compute_kse100_market_context(indices)
        _PANEL_CACHE = {
            "aligned": aligned,
            "mkt_ctx": mkt_ctx,
            "registry": registry,
        }
    return _PANEL_CACHE


def _compute_independent_technical_subscore(row: pd.Series) -> Dict[str, Any]:
    """Independent deterministic rule-based Technical Score (0-100), preserved separate from ML."""
    score = 50.0
    rsi = row.get("rsi_14")
    if pd.notna(rsi):
        if 50 <= rsi <= 70:
            score += 10.0
        elif rsi > 75:
            score -= 8.0
        elif rsi < 30:
            score += 5.0
        else:
            score -= 6.0

    for col, weight in [("dist_sma_20_pct", 10.0), ("dist_sma_50_pct", 12.0), ("dist_sma_200_pct", 10.0)]:
        val = row.get(col)
        if pd.notna(val):
            score += weight if float(val) > 0 else -weight

    macd_diff = row.get("macd_diff")
    if pd.notna(macd_diff):
        score += 8.0 if float(macd_diff) > 0 else -8.0

    score = float(np.clip(score, 0.0, 100.0))
    stance = "BULLISH" if score >= 60.0 else ("BEARISH" if score <= 40.0 else "NEUTRAL")
    return {"technical_score": round(score, 1), "technical_stance": stance}


def _compute_independent_fundamental_subscore(row: pd.Series) -> Dict[str, Any]:
    """Independent deterministic rule-based Fundamental Score (0-100), preserved separate from ML."""
    if not bool(row.get("has_verified_pit_fundamental", False)):
        return {
            "fundamental_score": None,
            "fundamental_stance": "UNAVAILABLE",
        }

    score = 50.0
    npm = row.get("fund_net_profit_margin_calc")
    if pd.notna(npm):
        score += 10.0 if float(npm) > 0.10 else (-10.0 if float(npm) < 0 else 2.0)

    roa = row.get("fund_roa_calc")
    if pd.notna(roa):
        score += 8.0 if float(roa) > 0.05 else (-6.0 if float(roa) < 0 else 0.0)

    rev_g = row.get("fund_revenue_growth_yoy")
    if pd.notna(rev_g):
        score += 10.0 if float(rev_g) > 0.10 else (-8.0 if float(rev_g) < -0.05 else 0.0)

    earn_g = row.get("fund_earnings_growth_yoy")
    if pd.notna(earn_g):
        score += 10.0 if float(earn_g) > 0.10 else (-10.0 if float(earn_g) < -0.10 else 0.0)

    dta = row.get("fund_debt_to_assets_calc")
    if pd.notna(dta):
        score += 6.0 if float(dta) < 0.60 else (-6.0 if float(dta) > 0.85 else 0.0)

    score = float(np.clip(score, 0.0, 100.0))
    stance = "STRONG" if score >= 60.0 else ("WEAK" if score <= 40.0 else "NEUTRAL")
    return {"fundamental_score": round(score, 1), "fundamental_stance": stance}


def _enrich_single_inference_row(
    row_df: pd.DataFrame,
    mkt_ctx: pd.DataFrame,
    registry: pd.DataFrame,
) -> pd.DataFrame:
    """Compute the exact same causal technical, market, and PIT fundamental features as training."""
    df = row_df.copy().reset_index(drop=True)
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.strftime("%Y-%m-%d")
    df["_td"] = pd.to_datetime(df["trading_date"])

    reg = registry[["canonical_ticker", "sector_canonical", "is_financial_sector"]].drop_duplicates(
        subset=["canonical_ticker"], keep="first"
    )
    df = df.merge(reg, on="canonical_ticker", how="left")
    df["sector_canonical"] = df["sector_canonical"].fillna("Unknown").astype(str)
    df["is_financial_sector"] = df["is_financial_sector"].fillna(False).astype(float)

    mkt = mkt_ctx.copy()
    mkt["_mtd"] = pd.to_datetime(mkt["trading_date"])
    mkt = mkt.sort_values("_mtd")
    df = pd.merge_asof(
        df.sort_values("_td"),
        mkt.drop(columns=["trading_date"]),
        left_on="_td",
        right_on="_mtd",
        direction="backward",
        tolerance=pd.Timedelta(days=5),
    ).drop(columns=["_td", "_mtd"])

    close = pd.to_numeric(df["close"], errors="coerce")
    safe_close = close.replace(0.0, np.nan)
    safe_sma200 = pd.to_numeric(df["sma_200"], errors="coerce").replace(0.0, np.nan)
    safe_bb_mid = pd.to_numeric(df["bb_middle"], errors="coerce").replace(0.0, np.nan)

    df["atr_14_pct"] = (pd.to_numeric(df["atr_14"], errors="coerce") / safe_close) * 100.0
    df["bb_width_pct"] = (
        (pd.to_numeric(df["bb_upper"], errors="coerce") - pd.to_numeric(df["bb_lower"], errors="coerce"))
        / safe_bb_mid
    ) * 100.0
    df["dist_ema_12_pct"] = ((close / pd.to_numeric(df["ema_12"], errors="coerce").replace(0.0, np.nan)) - 1.0) * 100.0
    df["dist_ema_26_pct"] = ((close / pd.to_numeric(df["ema_26"], errors="coerce").replace(0.0, np.nan)) - 1.0) * 100.0
    df["dist_ema_50_pct"] = ((close / pd.to_numeric(df["ema_50"], errors="coerce").replace(0.0, np.nan)) - 1.0) * 100.0
    df["sma_50_200_spread_pct"] = (
        (pd.to_numeric(df["sma_50"], errors="coerce") - pd.to_numeric(df["sma_200"], errors="coerce"))
        / safe_sma200
    ) * 100.0
    df["ema_12_26_spread_pct"] = (
        (pd.to_numeric(df["ema_12"], errors="coerce") - pd.to_numeric(df["ema_26"], errors="coerce"))
        / safe_close
    ) * 100.0
    df["macd_rel_pct"] = (pd.to_numeric(df["macd_line"], errors="coerce") / safe_close) * 100.0
    df["macd_signal_rel_pct"] = (pd.to_numeric(df["macd_signal"], errors="coerce") / safe_close) * 100.0
    df["macd_diff_rel_pct"] = (pd.to_numeric(df["macd_diff"], errors="coerce") / safe_close) * 100.0
    df["rel_ret_20d_vs_kse100"] = (pd.to_numeric(df["ret_20d"], errors="coerce") * 100.0) - df["mkt_kse100_ret_20d"]

    pred_utc = pd.to_datetime(df["prediction_timestamp"], utc=True)
    fav_utc = pd.to_datetime(df["fund_available_from_timestamp"], utc=True)
    df["fund_statement_age_days"] = (pred_utc - fav_utc).dt.total_seconds() / 86400.0

    eps = pd.to_numeric(df["fund_eps"], errors="coerce")
    df["fund_earnings_yield_pct"] = (eps / safe_close) * 100.0
    df["fund_pe_ratio"] = np.where(eps > 0, safe_close / eps, np.nan)
    df["fund_is_loss_making"] = (
        pd.to_numeric(df["fund_net_income_pkr_millions"], errors="coerce") < 0
    ).astype(float)
    df.loc[df["fund_net_income_pkr_millions"].isna(), "fund_is_loss_making"] = np.nan

    df["fund_missing_equity"] = df["fund_shareholders_equity_pkr_millions"].isna().astype(float)
    df["fund_missing_ocf"] = df["fund_operating_cash_flow_pkr_millions"].isna().astype(float)
    df["fund_missing_rev_growth"] = df["fund_revenue_growth_yoy"].isna().astype(float)
    df["fund_missing_earn_growth"] = df["fund_earnings_growth_yoy"].isna().astype(float)
    df["fund_missing_assets"] = df["fund_total_assets_pkr_millions"].isna().astype(float)
    return df


def predict_stock(
    ticker: str,
    as_of_timestamp: Optional[str] = None,
    model_version: str = settings.DEFAULT_V101_MODEL_VERSION,
    *,
    as_of_date: Optional[str] = None,
    current_price: Optional[float] = None,
    allow_technical_fallback: bool = True,
) -> Dict[str, Any]:
    """Generate point-in-time 20-session forecast + faithful SHAP explanation for a PSX stock.

    Args:
        ticker: PSX stock symbol (e.g., 'OGDC', 'LUCK', 'MCB').
        as_of_timestamp: Optional ISO timestamp or date (e.g. '2026-06-15' or '2026-06-15T15:30:00+05:00').
                         Strictly filters to observations available on or before this timestamp.
        model_version: Saved v1.0.1 model bundle name (default: 'exp_c_combined_v101').
        as_of_date: Backwards-compatible alias for `as_of_timestamp`.
        current_price: Optional price override (only used for reporting; features remain strictly PIT).
        allow_technical_fallback: If combined model requested but verified fundamentals are missing
                                  or stale (> 365 days), transparently fall back to technical-only model.
    """
    clean_ticker = re.sub(r"(NC|XD|XR|XB|SPOT)$", "", str(ticker).strip().upper()).strip()
    effective_as_of = as_of_timestamp or as_of_date
    warnings_list: List[str] = [
        "Forecast targets 20-trading-session RAW-PRICE RETURN (excludes dividends and unadjusted corporate actions)."
    ]

    if not clean_ticker:
        return {
            "ticker": clean_ticker,
            "status": "inactive",
            "message": "Empty ticker symbol provided.",
            "data_version": settings.MODULE0_DATA_VERSION,
            "model_version": model_version,
            "warnings": ["Invalid empty ticker."],
        }

    # 1. Load Module 0 v1.0.1 read-only tables
    try:
        tables = _get_module0_tables()
    except Exception as exc:
        return {
            "ticker": clean_ticker,
            "status": "inactive",
            "message": f"Module 0 {settings.MODULE0_DATA_VERSION} data unavailable: {exc}",
            "data_version": settings.MODULE0_DATA_VERSION,
            "model_version": model_version,
            "warnings": [str(exc)],
        }

    aligned = tables["aligned"]
    stock_df = aligned[
        (aligned["canonical_ticker"] == clean_ticker) | (aligned["effective_ticker"] == clean_ticker)
    ].copy()

    if stock_df.empty:
        return {
            "ticker": clean_ticker,
            "status": "inactive",
            "message": f"Ticker '{clean_ticker}' not found in verified Module 0 {settings.MODULE0_DATA_VERSION} universe.",
            "data_version": settings.MODULE0_DATA_VERSION,
            "model_version": model_version,
            "warnings": ["Unknown ticker outside Module 0 v1.0.1 verified KSE-100 market panel."],
        }

    # 2. Strict historical point-in-time slicing
    if effective_as_of is not None:
        as_of_str = str(effective_as_of).strip()
        if len(as_of_str) <= 10:
            # Date-only input: interpret as end of PSX session (23:59:59+05:00)
            as_of_utc = pd.to_datetime(f"{as_of_str}T23:59:59+05:00", utc=True)
        else:
            as_of_ts = pd.to_datetime(as_of_str)
            if as_of_ts.tzinfo is None:
                as_of_ts = as_of_ts.tz_localize(settings.PSX_TIMEZONE)
            as_of_utc = as_of_ts.tz_convert("UTC")
        pred_utc = pd.to_datetime(stock_df["prediction_timestamp"], utc=True)
        stock_df = stock_df[pred_utc <= as_of_utc].copy()
        if stock_df.empty:
            return {
                "ticker": clean_ticker,
                "status": "inactive",
                "message": f"No verified historical observations for '{clean_ticker}' on or before {effective_as_of}.",
                "data_version": settings.MODULE0_DATA_VERSION,
                "model_version": model_version,
                "warnings": ["Requested as_of timestamp precedes available history."],
            }

    stock_df = stock_df.sort_values("trading_date").reset_index(drop=True)
    if len(stock_df) < 20:
        return {
            "ticker": clean_ticker,
            "status": "inactive",
            "message": f"Insufficient historical trading sessions ({len(stock_df)} < 20) for '{clean_ticker}'.",
            "data_version": settings.MODULE0_DATA_VERSION,
            "model_version": model_version,
            "warnings": ["Insufficient historical observations for reliable feature calculation."],
        }

    latest_raw = stock_df.iloc[[-1]].copy()
    row_enriched = _enrich_single_inference_row(latest_raw, tables["mkt_ctx"], tables["registry"])
    row0 = row_enriched.iloc[0]

    # 3. Check technical warm-up & fundamental availability/staleness
    warmup_200 = bool(row0.get("is_warmup_complete_200d", False))
    if not warmup_200:
        warnings_list.append(
            "Incomplete 200-session technical warm-up history; long-term moving average features are missing."
        )

    has_pit_fund = bool(row0.get("has_verified_pit_fundamental", False))
    stmt_age = row0.get("fund_statement_age_days")
    is_stale_fund = bool(pd.notna(stmt_age) and float(stmt_age) > float(settings.MAX_FUNDAMENTAL_STALENESS_DAYS))

    served_model_version = model_version
    needs_fund = any(k in model_version for k in ("combined", "fundamental"))

    if needs_fund and (not has_pit_fund or is_stale_fund):
        reason = (
            f"Verified PIT financial statement is stale ({float(stmt_age):.0f}d > {settings.MAX_FUNDAMENTAL_STALENESS_DAYS}d)."
            if is_stale_fund
            else "No verified point-in-time financial statement available on or before prediction timestamp."
        )
        if "fundamental" in model_version and "combined" not in model_version:
            return {
                "ticker": clean_ticker,
                "status": "inactive",
                "message": f"Fundamental-only model '{model_version}' cannot score '{clean_ticker}': {reason}",
                "prediction_timestamp": str(row0["prediction_timestamp"]),
                "data_version": settings.MODULE0_DATA_VERSION,
                "model_version": model_version,
                "warnings": warnings_list + [reason],
            }
        if allow_technical_fallback:
            warnings_list.append(
                f"{reason} Qualified fallback applied: serving 'exp_a_technical_v101' (Technical-Only)."
            )
            served_model_version = "exp_a_technical_v101"
        else:
            warnings_list.append(reason)

    # 4. Load model bundle & SHAP explainer
    try:
        bundle, explainer = get_model_and_explainer(served_model_version)
    except Exception as exc:
        return {
            "ticker": clean_ticker,
            "status": "inactive",
            "message": f"Model bundle '{served_model_version}' could not be loaded: {exc}",
            "data_version": settings.MODULE0_DATA_VERSION,
            "model_version": served_model_version,
            "warnings": warnings_list + [str(exc)],
        }

    # 5. Out-of-universe & OOD safety checks
    if bundle.preprocessor is not None:
        if bundle.preprocessor.training_tickers and clean_ticker not in bundle.preprocessor.training_tickers:
            warnings_list.append(
                f"Ticker '{clean_ticker}' was outside the '{served_model_version}' training universe; treat prediction with heightened caution."
            )
        X_eval = bundle.preprocessor.transform(row_enriched)
        ood_flags = bundle.preprocessor.detect_ood_features(row_enriched, z_threshold=4.0)
        if ood_flags:
            top_ood = ", ".join(f"{o['feature']} (z={o['z_score']})" for o in ood_flags[:3])
            warnings_list.append(f"Out-of-distribution feature value(s) detected relative to training data: {top_ood}.")
    else:
        X_eval = row_enriched[[c for c in bundle.feature_names if c in row_enriched.columns]].copy()
        ood_flags = []

    missing_tech = [c for c in bundle.feature_names if c in TECHNICAL_FEATURES_V101 and pd.isna(X_eval[c].iloc[0])]
    missing_fund = [c for c in bundle.feature_names if c in FUNDAMENTAL_FEATURES_V101 and pd.isna(X_eval[c].iloc[0])]
    if missing_tech:
        warnings_list.append(f"{len(missing_tech)} technical feature(s) missing at prediction timestamp.")
    if missing_fund:
        warnings_list.append(f"{len(missing_fund)} fundamental feature(s) missing at prediction timestamp.")

    # 6. Predict with calibrated probabilities & generate faithful SHAP explanation
    raw_probs = bundle.classifier.predict_proba(X_eval)
    if bundle.calibrator is not None:
        cal_probs = bundle.calibrator.transform(raw_probs)[0]
        cal_info = bundle.calibrator.to_dict()
    else:
        cal_probs = raw_probs[0]
        cal_info = {"applied": False, "method": "none"}

    cal_probs = np.clip(cal_probs, 0.0, 1.0)
    cal_probs = cal_probs / max(float(cal_probs.sum()), 1e-12)
    pred_idx = int(np.argmax(cal_probs))
    direction_upper = {0: "BEARISH", 1: "SIDEWAYS", 2: "BULLISH"}[pred_idx]
    max_p = float(cal_probs[pred_idx])
    conf_cat, conf_note = assign_calibrated_confidence_category(max_p, bundle.confidence_table)

    explanation = explainer.explain_instance(
        X_eval,
        ticker=clean_ticker,
        current_price=float(current_price) if (current_price and current_price > 0) else float(row0["close"]),
        calibrated_probs=cal_probs,
    )

    tech_sub = _compute_independent_technical_subscore(row0)
    fund_sub = _compute_independent_fundamental_subscore(row0)

    # Compact ordered explanation items for Section 15 schema
    explanations_compact = (
        explanation["top_positive_drivers"][:4] + explanation["top_negative_drivers"][:4]
    )

    # Normalize probabilities so rounded values still sum cleanly
    p_bear = round(float(cal_probs[0]), 4)
    p_side = round(float(cal_probs[1]), 4)
    p_bull = round(max(0.0, 1.0 - p_bear - p_side), 4)

    return {
        "ticker": clean_ticker,
        "status": "active",
        "prediction_timestamp": str(row0["prediction_timestamp"]),
        "trading_date": str(row0["trading_date"]),
        "current_price": round(float(current_price) if (current_price and current_price > 0) else float(row0["close"]), 2),
        "horizon_trading_sessions": settings.PREDICTION_HORIZON_DAYS,
        "target_price_basis": "RAW_PRICE_RETURN",
        "direction": direction_upper,
        "probabilities": {
            "BULLISH": p_bull,
            "SIDEWAYS": p_side,
            "BEARISH": p_bear,
        },
        "expected_return_20d_pct": explanation["forecast"]["expected_return_pct"],
        "confidence_category": conf_cat,
        "confidence_rationale": conf_note,
        "calibration_info": cal_info,
        "model_version": served_model_version,
        "requested_model_version": model_version,
        "data_version": settings.MODULE0_DATA_VERSION,
        "subscores": {
            "technical_score": tech_sub["technical_score"],
            "technical_stance": tech_sub["technical_stance"],
            "fundamental_score": fund_sub["fundamental_score"],
            "fundamental_stance": fund_sub["fundamental_stance"],
        },
        "explanations": explanations_compact,
        "technical_vs_fundamental": explanation["technical_vs_fundamental"],
        "top_technical_contributors": explanation["top_technical_contributors"],
        "top_fundamental_contributors": explanation["top_fundamental_contributors"],
        "top_positive_drivers": explanation["top_positive_drivers"],
        "top_negative_drivers": explanation["top_negative_drivers"],
        "factor_category_breakdown": explanation["factor_category_breakdown"],
        "narrative": explanation["narrative"],
        "shap_additivity_error": explanation["shap_additivity_error"],
        "forecast": explanation["forecast"],
        "ood_features": ood_flags,
        "warnings": warnings_list,
        "disclaimer": settings.DISCLAIMER_TEXT,
    }
