"""INVESTOPAK Explainability Engine (Layer 4).

Generates game-theoretic SHAP (Shapley Additive exPlanations) values for the
multi-class direction classifier and continuous 20-day return regressor.

Key Capabilities:
1. Exact Local Explanations:
   - Decomposes continuous predicted return into baseline + feature SHAP contributions:
     f(x) = E[f(x)] + sum(phi_i)
   - Identifies specific feature forces driving the predicted direction (Bullish/Sideways/Bearish).
2. Institutional Factor Category Attribution:
   - Aggregates 65 features into 6 core financial categories:
     Valuation, Profitability, Solvency, Trend, Momentum, and Volatility & Volume.
3. Natural-Language Investment Rationale:
   - Translates mathematical SHAP values into an executive narrative for investors.
4. Global Feature Importance:
   - Calculates mean absolute SHAP (|SHAP|) across the PSX universe to evaluate
     the macroeconomic balance between technical and fundamental drivers.
"""
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
try:
    import shap
except ImportError:
    shap = None
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from backend.dataset_builder import build_stock_dataset, build_universe_dataset
from backend.ml_engine import DIRECTION_NAMES, get_production_bundle


# ---------------------------------------------------------------------------
# Factor Taxonomy Mapping (65 Features -> 6 Financial Categories)
# ---------------------------------------------------------------------------

FEATURE_CATEGORY_MAP = {
    # 1. Valuation Ratios
    "fund_pe_ratio": "Valuation",
    "fund_pb_ratio": "Valuation",
    "fund_ps_ratio": "Valuation",

    # 2. Profitability & Efficiency
    "fund_roe_pct": "Profitability",
    "fund_roa_pct": "Profitability",
    "fund_net_margin_pct": "Profitability",
    "fund_yoy_rev_growth": "Profitability",
    "fund_yoy_ni_growth": "Profitability",
    "fund_is_loss_making": "Profitability",

    # 3. Solvency & Financial Health
    "fund_debt_to_equity": "Solvency",
    "fund_equity_ratio_pct": "Solvency",
    "fund_financial_leverage": "Solvency",
    "fund_ocf_to_ni_ratio": "Solvency",
    "fund_days_since_filing": "Solvency",
    "fund_is_stale": "Solvency",
    "fund_is_equity_negative": "Solvency",

    # 4. Technical Trend & Moving Averages
    "dist_sma_20": "Trend",
    "dist_sma_50": "Trend",
    "dist_sma_200": "Trend",
    "dist_ema_20": "Trend",
    "dist_ema_50": "Trend",
    "dist_ema_200": "Trend",
    "adx_14": "Trend",
    "plus_di": "Trend",
    "minus_di": "Trend",

    # 5. Technical Momentum & Oscillators
    "rsi_14": "Momentum",
    "macd_line": "Momentum",
    "macd_signal": "Momentum",
    "macd_hist": "Momentum",
    "macd_rel": "Momentum",
    "macd_hist_rel": "Momentum",
    "stoch_k": "Momentum",
    "stoch_d": "Momentum",
    "returns_1d": "Momentum",
    "returns_5d": "Momentum",
    "returns_20d": "Momentum",

    # 6. Volatility, Volume & Candlestick Formations
    "atr_14": "Volatility & Volume",
    "atr_pct": "Volatility & Volume",
    "bb_bandwidth": "Volatility & Volume",
    "bb_pctb": "Volatility & Volume",
    "volume_ratio": "Volatility & Volume",
    "obv_change_5d": "Volatility & Volume",
    "pattern_score_modifier": "Volatility & Volume",
}

# Candlestick patterns map to Volatility & Volume / Price Action
for pat in [
    "pat_doji", "pat_hammer", "pat_inverted_hammer", "pat_shooting_star", "pat_hanging_man",
    "pat_bullish_engulfing", "pat_bearish_engulfing", "pat_morning_star", "pat_evening_star",
    "pat_three_white_soldiers", "pat_three_black_crows", "pat_bullish_marubozu", "pat_bearish_marubozu",
    "pat_spinning_top", "pat_piercing_line", "pat_dark_cloud_cover", "pat_dragonfly_doji",
    "pat_gravestone_doji", "pat_bullish_harami", "pat_bearish_harami", "pat_tweezer_bottom", "pat_tweezer_top"
]:
    FEATURE_CATEGORY_MAP[pat] = "Volatility & Volume"

FEATURE_FRIENDLY_NAMES = {
    "fund_pe_ratio": "Price-to-Earnings (P/E)",
    "fund_pb_ratio": "Price-to-Book (P/B)",
    "fund_ps_ratio": "Price-to-Sales (P/S)",
    "fund_roe_pct": "Return on Equity (ROE)",
    "fund_roa_pct": "Return on Assets (ROA)",
    "fund_net_margin_pct": "Net Profit Margin",
    "fund_yoy_rev_growth": "YoY Revenue Growth",
    "fund_yoy_ni_growth": "YoY Net Income Growth",
    "fund_is_loss_making": "Loss-Making Company Flag",
    "fund_debt_to_equity": "Debt-to-Equity",
    "fund_equity_ratio_pct": "Equity-to-Assets Ratio (%)",
    "fund_financial_leverage": "Financial Leverage Multiplier",
    "fund_ocf_to_ni_ratio": "Cash Flow Quality (OCF/NI)",
    "fund_days_since_filing": "Days Since Statement Filing",
    "fund_is_stale": "Stale Financial Filing Flag",
    "fund_is_equity_negative": "Negative Equity Distress Flag",
    "dist_sma_20": "Distance to 20 SMA (%)",
    "dist_sma_50": "Distance to 50 SMA (%)",
    "dist_sma_200": "Distance to 200 SMA (%)",
    "dist_ema_20": "Distance to 20 EMA (%)",
    "dist_ema_50": "Distance to 50 EMA (%)",
    "dist_ema_200": "Distance to 200 EMA (%)",
    "adx_14": "Trend Strength (ADX)",
    "plus_di": "Positive Direction (+DI)",
    "minus_di": "Negative Direction (-DI)",
    "rsi_14": "RSI (14)",
    "stoch_k": "Stochastic %K",
    "stoch_d": "Stochastic %D",
    "macd_line": "MACD Line",
    "macd_signal": "MACD Signal Line",
    "macd_hist": "MACD Histogram",
    "macd_rel": "Relative MACD (%)",
    "macd_hist_rel": "Relative MACD Histogram (%)",
    "returns_1d": "1-Day Return (%)",
    "returns_5d": "5-Day Return (%)",
    "returns_20d": "20-Day Momentum (%)",
    "atr_14": "Average True Range (ATR)",
    "atr_pct": "ATR Volatility (%)",
    "bb_bandwidth": "Bollinger Bandwidth",
    "bb_pctb": "Bollinger %B",
    "volume_ratio": "Volume vs 20-Day SMA",
    "obv_change_5d": "5-Day OBV Change",
    "pattern_score_modifier": "Candlestick Score Modifier"
}


# ---------------------------------------------------------------------------
# Caching Tree Explainers
# ---------------------------------------------------------------------------

_EXPLAINER_CACHE: Dict[str, Any] = {}


def get_tree_explainers(bundle: Optional[Dict[str, Any]] = None):
    """Retrieve or initialize SHAP TreeExplainer instances for classifier and regressor."""
    global _EXPLAINER_CACHE
    if "regressor_explainer" in _EXPLAINER_CACHE and "classifier_explainer" in _EXPLAINER_CACHE:
        return _EXPLAINER_CACHE["classifier_explainer"], _EXPLAINER_CACHE["regressor_explainer"]

    if bundle is None:
        bundle = get_production_bundle()

    if shap is None:
        raise RuntimeError("The 'shap' package is required for explainability but is not installed. Install with: pip install shap")

    clf = bundle["classifier"]
    reg = bundle["regressor"]

    clf_explainer = shap.TreeExplainer(clf)
    reg_explainer = shap.TreeExplainer(reg)

    _EXPLAINER_CACHE["classifier_explainer"] = clf_explainer
    _EXPLAINER_CACHE["regressor_explainer"] = reg_explainer

    return clf_explainer, reg_explainer


# ---------------------------------------------------------------------------
# Core Local Explanation Engine
# ---------------------------------------------------------------------------

def explain_stock_prediction(
    symbol: str,
    current_price: Optional[float] = None,
    bundle: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Generate exact local SHAP explanations, category attributions, and plain-language rationale."""
    sym = symbol.upper()
    if bundle is None:
        bundle = get_production_bundle()

    clf: HistGradientBoostingClassifier = bundle["classifier"]
    reg: HistGradientBoostingRegressor = bundle["regressor"]
    feature_cols: List[str] = bundle["feature_cols"]

    # 1. Build Single Stock Dataset
    df_sym = build_stock_dataset(sym, horizon=20, allow_synthetic=False, require_fundamentals=False)
    if df_sym.empty:
        raise ValueError(f"No market data available for {sym}")

    latest_row = df_sym.iloc[[-1]]
    latest_date = str(df_sym.index[-1].date())
    latest_close = float(df_sym["close"].iloc[-1])
    active_price = current_price if (current_price is not None and current_price > 0) else latest_close

    # 2. Extract Feature Vector
    X_live = latest_row[[c for c in feature_cols if c in latest_row.columns]].copy()
    for col in feature_cols:
        if col not in X_live.columns:
            X_live[col] = np.nan
    X_live = X_live[feature_cols]

    # 3. Compute SHAP Values via TreeExplainer
    clf_explainer, reg_explainer = get_tree_explainers(bundle)

    # Regressor SHAP values: shape (1, n_features)
    shap_reg = reg_explainer.shap_values(X_live)
    if isinstance(shap_reg, list):
        shap_reg_arr = np.array(shap_reg[0])
    else:
        shap_reg_arr = np.array(shap_reg)[0]  # first row

    base_return = float(reg_explainer.expected_value[0])
    pred_return = float(reg.predict(X_live)[0])

    # Classifier SHAP values: shape (1, n_features, 3)
    shap_clf = clf_explainer.shap_values(X_live)
    if isinstance(shap_clf, list):
        # shap list of 3 arrays: [shape(1, n_feat), ...]
        shap_clf_arr = np.array([s[0] for s in shap_clf]).T  # shape (n_feat, 3)
    elif shap_clf.ndim == 3:
        shap_clf_arr = shap_clf[0]  # shape (n_feat, 3)
    else:
        shap_clf_arr = shap_clf

    pred_dir_code = int(clf.predict(X_live)[0])
    pred_dir_name = DIRECTION_NAMES.get(pred_dir_code, "Sideways")
    pred_probs = clf.predict_proba(X_live)[0]

    # 4. Feature-Level Attributions
    features_detail = []
    category_sums: Dict[str, float] = {
        "Valuation": 0.0,
        "Profitability": 0.0,
        "Solvency": 0.0,
        "Trend": 0.0,
        "Momentum": 0.0,
        "Volatility & Volume": 0.0
    }

    for idx, col in enumerate(feature_cols):
        raw_val = X_live[col].iloc[0]
        val_clean = None if pd.isna(raw_val) else float(raw_val)
        phi_ret = float(shap_reg_arr[idx])
        phi_dir = float(shap_clf_arr[idx, pred_dir_code])

        cat = FEATURE_CATEGORY_MAP.get(col, "Volatility & Volume")
        category_sums[cat] += phi_ret

        friendly_name = FEATURE_FRIENDLY_NAMES.get(col, col.replace("pat_", "Pattern: ").replace("_", " ").title())

        features_detail.append({
            "feature": col,
            "display_name": friendly_name,
            "category": cat,
            "value": val_clean,
            "return_impact_pct": round(phi_ret, 3),
            "direction_impact": round(phi_dir, 3),
            "abs_impact": abs(phi_ret)
        })

    # Sort by absolute impact on predicted return
    features_detail.sort(key=lambda x: x["abs_impact"], reverse=True)

    # 5. Top Positive & Negative Return Drivers
    positive_drivers = [f for f in features_detail if f["return_impact_pct"] > 0][:5]
    negative_drivers = [f for f in features_detail if f["return_impact_pct"] < 0][:5]

    # 6. Factor Category Summary
    total_abs_cat = sum(abs(v) for v in category_sums.values()) or 1.0
    category_breakdown = []
    for cat, val in category_sums.items():
        bias = "Bullish" if val > 0.1 else ("Bearish" if val < -0.1 else "Neutral")
        category_breakdown.append({
            "category": cat,
            "net_impact_pct": round(val, 2),
            "weight_pct": round((abs(val) / total_abs_cat) * 100.0, 1),
            "bias": bias
        })
    category_breakdown.sort(key=lambda x: x["weight_pct"], reverse=True)

    # 7. Waterfall Decomposition (E[y] + contributions = pred_y)
    waterfall_items = [{
        "label": "Base Baseline Return",
        "delta_pct": round(base_return, 2),
        "cumulative_pct": round(base_return, 2)
    }]

    running_sum = base_return
    for item in features_detail[:8]:
        running_sum += item["return_impact_pct"]
        waterfall_items.append({
            "label": item["display_name"],
            "delta_pct": item["return_impact_pct"],
            "cumulative_pct": round(running_sum, 2)
        })

    # Remainder of other features
    other_delta = pred_return - running_sum
    if abs(other_delta) > 0.01:
        waterfall_items.append({
            "label": "Other Combined Factors",
            "delta_pct": round(other_delta, 2),
            "cumulative_pct": round(pred_return, 2)
        })

    # 8. Plain-Language Investment Rationale
    narrative = _generate_investment_narrative(
        symbol=sym,
        pred_dir=pred_dir_name,
        confidence=pred_probs[pred_dir_code] * 100.0,
        pred_return=pred_return,
        base_return=base_return,
        positive_drivers=positive_drivers,
        negative_drivers=negative_drivers,
        categories=category_breakdown
    )

    return {
        "symbol": sym,
        "as_of_date": latest_date,
        "current_price": active_price,
        "prediction_horizon_days": 20,
        "forecast": {
            "direction": pred_dir_name,
            "direction_code": pred_dir_code,
            "confidence_pct": round(float(pred_probs[pred_dir_code]) * 100.0, 1),
            "expected_return_pct": round(pred_return, 2),
            "baseline_return_pct": round(base_return, 2)
        },
        "narrative": narrative,
        "factor_category_breakdown": category_breakdown,
        "top_positive_drivers": positive_drivers,
        "top_negative_drivers": negative_drivers,
        "waterfall_plot_data": waterfall_items,
        "all_feature_attributions": features_detail
    }


# ---------------------------------------------------------------------------
# Global Feature Importance (Universe Level)
# ---------------------------------------------------------------------------

def compute_global_feature_importance(
    symbols: Optional[List[str]] = None,
    sample_size: int = 500,
    bundle: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Compute global mean absolute SHAP values across representative historical universe data."""
    if bundle is None:
        bundle = get_production_bundle()

    feature_cols = bundle["feature_cols"]
    clf_explainer, reg_explainer = get_tree_explainers(bundle)

    # Build representative dataset
    target_symbols = symbols or ["OGDC", "SYS", "MCB", "ENGRO"]
    df_uni = build_universe_dataset(target_symbols, horizon=20, allow_synthetic=False, require_fundamentals=False)
    if len(df_uni) > sample_size:
        df_sample = df_uni.sample(n=sample_size, random_state=42)
    else:
        df_sample = df_uni

    X = df_sample[[c for c in feature_cols if c in df_sample.columns]].copy()
    for col in feature_cols:
        if col not in X.columns:
            X[col] = np.nan
    X = X[feature_cols]

    # Compute SHAP
    shap_reg = reg_explainer.shap_values(X)
    shap_clf = clf_explainer.shap_values(X)

    if isinstance(shap_reg, list):
        shap_reg = shap_reg[0]

    # Mean absolute impact across samples
    mean_abs_reg = np.nanmean(np.abs(shap_reg), axis=0)

    # For classifier, average across classes
    if isinstance(shap_clf, list):
        # list of 3 arrays each shape (n_samples, n_features)
        mean_abs_clf = np.mean([np.nanmean(np.abs(s), axis=0) for s in shap_clf], axis=0)
    elif shap_clf.ndim == 3:
        mean_abs_clf = np.nanmean(np.abs(shap_clf), axis=(0, 2))
    else:
        mean_abs_clf = np.nanmean(np.abs(shap_clf), axis=0)

    ranking = []
    tech_importance = 0.0
    fund_importance = 0.0

    for idx, col in enumerate(feature_cols):
        imp_ret = float(mean_abs_reg[idx])
        imp_dir = float(mean_abs_clf[idx])
        cat = FEATURE_CATEGORY_MAP.get(col, "Volatility & Volume")
        is_fundamental = cat in ["Valuation", "Profitability", "Solvency"]

        if is_fundamental:
            fund_importance += imp_ret
        else:
            tech_importance += imp_ret

        friendly = FEATURE_FRIENDLY_NAMES.get(col, col.replace("pat_", "Pattern: ").replace("_", " ").title())
        ranking.append({
            "feature": col,
            "display_name": friendly,
            "category": cat,
            "pillar": "Fundamental" if is_fundamental else "Technical",
            "return_mean_abs_shap": round(imp_ret, 3),
            "direction_mean_abs_shap": round(imp_dir, 3)
        })

    ranking.sort(key=lambda x: x["return_mean_abs_shap"], reverse=True)

    total_imp = tech_importance + fund_importance or 1.0
    pillar_split = {
        "technical_share_pct": round((tech_importance / total_imp) * 100.0, 1),
        "fundamental_share_pct": round((fund_importance / total_imp) * 100.0, 1)
    }

    return {
        "sample_size": len(X),
        "features_analyzed": len(feature_cols),
        "pillar_balance": pillar_split,
        "top_features": ranking[:15],
        "full_ranking": ranking
    }


# ---------------------------------------------------------------------------
# Natural Language Narrative Synthesis
# ---------------------------------------------------------------------------

def _generate_investment_narrative(
    symbol: str,
    pred_dir: str,
    confidence: float,
    pred_return: float,
    base_return: float,
    positive_drivers: List[Dict[str, Any]],
    negative_drivers: List[Dict[str, Any]],
    categories: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Translate raw SHAP numbers into concise, professional investment intelligence."""
    # Top Category
    top_cat = categories[0] if categories else {"category": "Technical", "bias": "Neutral"}

    # Direction Tone
    dir_tone = {
        "Bullish": "positive forward momentum",
        "Bearish": "downward defensive pressure",
        "Sideways": "range-bound consolidation"
    }.get(pred_dir, "neutral movement")

    headline = (
        f"INVESTOPAK AI assigns {symbol} a {pred_dir.upper()} conviction ({confidence:.1f}%) "
        f"with an expected 20-day return of {pred_return:+.2f}% (vs market baseline {base_return:+.2f}%)."
    )

    def _fmt_driver_val(v: Any) -> str:
        if v is None:
            return ""
        try:
            fv = float(v)
            if abs(fv) >= 100:
                return f" ({fv:.1f})"
            return f" ({fv:.2f})"
        except (TypeError, ValueError):
            return f" ({v})"

    pos_text_parts = []
    for p in positive_drivers[:3]:
        val_str = _fmt_driver_val(p.get("value"))
        pos_text_parts.append(f"{p['display_name']}{val_str} contributing {p['return_impact_pct']:+.2f}%")
    pos_summary = "; ".join(pos_text_parts) if pos_text_parts else "No dominant positive catalysts."

    neg_text_parts = []
    for n in negative_drivers[:3]:
        val_str = _fmt_driver_val(n.get("value"))
        neg_text_parts.append(f"{n['display_name']}{val_str} exerting {n['return_impact_pct']:+.2f}% drag")
    neg_summary = "; ".join(neg_text_parts) if neg_text_parts else "Minimal downside drag detected."

    driver_phrase = (
        "Primary upside conviction"
        if pred_dir == "Bullish"
        else ("Primary downside pressure" if pred_dir == "Bearish" else "Primary directional driver")
    )
    synthesis = (
        f"{driver_phrase} is shaped by {top_cat['category']} factors ({top_cat['bias']} bias). "
        f"Catalysts: {pos_summary}. "
        f"Headwinds: {neg_summary}."
    )

    return {
        "headline": headline,
        "executive_summary": synthesis,
        "directional_tone": dir_tone,
        "primary_pillar": top_cat["category"]
    }

