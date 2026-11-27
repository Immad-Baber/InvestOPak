"""SHAP Explainability Engine for InvestOPak Module 1.

Provides faithful game-theoretic local and global explanations for XGBoost
classification and regression models using shap.TreeExplainer (exact TreeSHAP).
Supports both legacy Module 1 bundles and Module 0 v1.0.1 bundles with:
1. Exact local return decomposition (base + sum(phi) == predicted return).
2. Exact local multiclass direction attribution for the predicted class.
3. High-level domain split: Technical vs Fundamental vs Market Context.
4. 6-Pillar factor category breakdown (Valuation, Profitability, Solvency,
   Trend, Momentum, Volatility & Volume, Market Context).
5. Faithful plain-language narrative that never contradicts model predictions.
6. Global feature importance summaries and plots.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

try:
    from ..config import settings
    from ..models.model_registry import ModelBundle
except (ImportError, ValueError):
    from config import settings
    from models.model_registry import ModelBundle

logger = logging.getLogger("investopak.module1.shap_explainer")


FEATURE_CATEGORY_MAP: Dict[str, str] = {
    # Valuation
    "pe_ratio": "Valuation",
    "pb_ratio": "Valuation",
    "ps_ratio": "Valuation",
    "peg_ratio": "Valuation",
    "fund_pe_ratio": "Valuation",
    "fund_pb_ratio": "Valuation",
    "fund_ps_ratio": "Valuation",
    "fund_earnings_yield_pct": "Valuation",
    "fund_eps": "Valuation",
    # Profitability
    "roe_pct": "Profitability",
    "roa_pct": "Profitability",
    "net_profit_margin_pct": "Profitability",
    "operating_margin_pct": "Profitability",
    "revenue_growth_yoy_pct": "Profitability",
    "net_profit_growth_yoy_pct": "Profitability",
    "is_loss_making": "Profitability",
    "fund_roe_pct": "Profitability",
    "fund_roa_pct": "Profitability",
    "fund_roe_calc": "Profitability",
    "fund_roa_calc": "Profitability",
    "fund_net_margin_pct": "Profitability",
    "fund_net_profit_margin_calc": "Profitability",
    "fund_yoy_rev_growth": "Profitability",
    "fund_yoy_ni_growth": "Profitability",
    "fund_revenue_growth_yoy": "Profitability",
    "fund_earnings_growth_yoy": "Profitability",
    "fund_revenue_pkr_millions": "Profitability",
    "fund_net_income_pkr_millions": "Profitability",
    "fund_operating_cash_flow_pkr_millions": "Profitability",
    "fund_ocf_to_net_income_calc": "Profitability",
    "fund_is_loss_making": "Profitability",
    # Solvency & Statement Freshness / Context
    "debt_to_equity": "Solvency",
    "equity_ratio_pct": "Solvency",
    "financial_leverage": "Solvency",
    "current_ratio": "Solvency",
    "days_since_statement_filing": "Solvency",
    "is_statement_stale": "Solvency",
    "is_equity_negative": "Solvency",
    "fund_debt_to_equity": "Solvency",
    "fund_debt_to_assets_calc": "Solvency",
    "fund_total_assets_pkr_millions": "Solvency",
    "fund_total_liabilities_pkr_millions": "Solvency",
    "fund_shareholders_equity_pkr_millions": "Solvency",
    "fund_equity_ratio_pct": "Solvency",
    "fund_financial_leverage": "Solvency",
    "fund_days_since_filing": "Solvency",
    "fund_statement_age_days": "Solvency",
    "fund_is_stale": "Solvency",
    "fund_is_equity_negative": "Solvency",
    "fund_missing_equity": "Solvency",
    "fund_missing_ocf": "Solvency",
    "fund_missing_rev_growth": "Solvency",
    "fund_missing_earn_growth": "Solvency",
    "fund_missing_assets": "Solvency",
    "is_financial_sector": "Solvency",
    "sector_code": "Solvency",
    # Technical Trend
    "dist_sma_20_pct": "Trend",
    "dist_sma_50_pct": "Trend",
    "dist_sma_200_pct": "Trend",
    "dist_ema_12_pct": "Trend",
    "dist_ema_20_pct": "Trend",
    "dist_ema_26_pct": "Trend",
    "dist_ema_50_pct": "Trend",
    "dist_ema_200_pct": "Trend",
    "sma_50_200_ratio": "Trend",
    "sma_50_200_spread_pct": "Trend",
    "ema_12_26_spread_pct": "Trend",
    "adx_14": "Trend",
    "plus_di_14": "Trend",
    "minus_di_14": "Trend",
    # Technical Momentum
    "rsi_14": "Momentum",
    "macd_line": "Momentum",
    "macd_signal": "Momentum",
    "macd_hist": "Momentum",
    "macd_diff": "Momentum",
    "macd_rel_pct": "Momentum",
    "macd_signal_rel_pct": "Momentum",
    "macd_diff_rel_pct": "Momentum",
    "stoch_k_14": "Momentum",
    "stoch_d_3": "Momentum",
    "log_ret_1d": "Momentum",
    "log_ret_5d": "Momentum",
    "log_ret_20d": "Momentum",
    "ret_1d": "Momentum",
    "ret_5d": "Momentum",
    "ret_20d": "Momentum",
    "momentum_10d": "Momentum",
    "rel_ret_20d_vs_kse100": "Momentum",
    # Volatility & Volume
    "atr_14_pct": "Volatility & Volume",
    "atr_14": "Volatility & Volume",
    "bb_bandwidth": "Volatility & Volume",
    "bb_width_pct": "Volatility & Volume",
    "bb_percent_b": "Volatility & Volume",
    "bb_position": "Volatility & Volume",
    "volatility_20d": "Volatility & Volume",
    "vol_to_sma20_ratio": "Volatility & Volume",
    "volume_ratio_20d": "Volatility & Volume",
    "obv_slope_5d": "Volatility & Volume",
    # Market Index Context
    "mkt_kse100_ret_5d": "Market Context",
    "mkt_kse100_ret_20d": "Market Context",
    "mkt_kse100_vol_20d": "Market Context",
    "mkt_kse100_dist_sma50_pct": "Market Context",
    "mkt_kse100_dist_sma200_pct": "Market Context",
}


def get_feature_category(feat: str) -> str:
    if feat in FEATURE_CATEGORY_MAP:
        return FEATURE_CATEGORY_MAP[feat]
    f = feat.lower()
    if f.startswith("mkt_"):
        return "Market Context"
    if any(k in f for k in ["rsi", "macd", "stoch", "ret_", "returns", "momentum"]):
        return "Momentum"
    if any(k in f for k in ["bb_", "atr", "vol", "obv"]):
        return "Volatility & Volume"
    if any(k in f for k in ["pe_", "pb_", "ps_", "peg_", "valuation", "earnings_yield", "eps"]):
        return "Valuation"
    if any(k in f for k in ["roe", "roa", "margin", "growth", "profit", "rev_", "revenue", "income", "ocf"]):
        return "Profitability"
    if any(k in f for k in ["debt", "equity", "leverage", "filing", "stale", "assets", "liabilities", "sector", "missing_"]):
        return "Solvency"
    return "Trend"


def get_feature_domain(feat: str) -> str:
    """Classify feature strictly into Technical, Fundamental, or Market Context."""
    f = feat.lower()
    if f.startswith("mkt_"):
        return "Market Context"
    if f.startswith("fund_") or f in ("is_financial_sector", "sector_code") or any(
        k in f for k in ["pe_ratio", "pb_ratio", "roe", "roa", "debt_to_", "equity_ratio", "filing", "stale", "loss_making"]
    ):
        return "Fundamental"
    return "Technical"


FRIENDLY_NAMES: Dict[str, str] = {
    "fund_pe_ratio": "Price-to-Earnings (P/E)",
    "fund_earnings_yield_pct": "Earnings Yield (%)",
    "fund_eps": "Earnings Per Share (EPS)",
    "fund_roe_calc": "Return on Equity (ROE)",
    "fund_roa_calc": "Return on Assets (ROA)",
    "fund_net_profit_margin_calc": "Net Profit Margin",
    "fund_debt_to_assets_calc": "Debt-to-Assets Ratio",
    "fund_ocf_to_net_income_calc": "Operating Cash Flow / Net Income",
    "fund_revenue_growth_yoy": "YoY Revenue Growth",
    "fund_earnings_growth_yoy": "YoY Earnings Growth",
    "fund_revenue_pkr_millions": "Revenue (PKR M)",
    "fund_net_income_pkr_millions": "Net Income (PKR M)",
    "fund_total_assets_pkr_millions": "Total Assets (PKR M)",
    "fund_total_liabilities_pkr_millions": "Total Liabilities (PKR M)",
    "fund_shareholders_equity_pkr_millions": "Shareholders' Equity (PKR M)",
    "fund_operating_cash_flow_pkr_millions": "Operating Cash Flow (PKR M)",
    "fund_statement_age_days": "Statement Age (Days)",
    "fund_is_loss_making": "Loss-Making Indicator",
    "is_financial_sector": "Financial Sector Indicator",
    "sector_code": "PSX Sector Group",
    "ret_1d": "1-Session Return",
    "ret_5d": "5-Session Return",
    "ret_20d": "20-Session Momentum Return",
    "momentum_10d": "10-Session Momentum",
    "volatility_20d": "20-Session Volatility",
    "atr_14_pct": "14-Session ATR (% of Price)",
    "bb_position": "Bollinger Band Position",
    "bb_width_pct": "Bollinger Band Width (%)",
    "dist_sma_20_pct": "Distance from 20D SMA",
    "dist_sma_50_pct": "Distance from 50D SMA",
    "dist_sma_200_pct": "Distance from 200D SMA",
    "dist_ema_12_pct": "Distance from 12D EMA",
    "dist_ema_20_pct": "Distance from 20D EMA",
    "dist_ema_26_pct": "Distance from 26D EMA",
    "dist_ema_50_pct": "Distance from 50D EMA",
    "sma_50_200_spread_pct": "50D vs 200D SMA Spread (%)",
    "ema_12_26_spread_pct": "12D vs 26D EMA Spread (%)",
    "rsi_14": "RSI (14)",
    "macd_rel_pct": "MACD Line (% of Price)",
    "macd_signal_rel_pct": "MACD Signal (% of Price)",
    "macd_diff_rel_pct": "MACD Histogram (% of Price)",
    "volume_ratio_20d": "Volume vs 20D Average",
    "mkt_kse100_ret_5d": "KSE-100 5D Return (%)",
    "mkt_kse100_ret_20d": "KSE-100 20D Return (%)",
    "mkt_kse100_vol_20d": "KSE-100 20D Volatility (%)",
    "mkt_kse100_dist_sma50_pct": "KSE-100 Distance from 50D SMA (%)",
    "mkt_kse100_dist_sma200_pct": "KSE-100 Distance from 200D SMA (%)",
    "rel_ret_20d_vs_kse100": "20D Relative Strength vs KSE-100 (%)",
}


def get_friendly_name(feat: str) -> str:
    if feat in FRIENDLY_NAMES:
        return FRIENDLY_NAMES[feat]
    clean = feat.replace("tech_", "").replace("fund_", "").replace("mkt_", "").replace("_", " ").title()
    clean = (
        clean.replace("Sma", "SMA")
        .replace("Ema", "EMA")
        .replace("Rsi", "RSI")
        .replace("Macd", "MACD")
        .replace("Atr", "ATR")
        .replace("Bb", "Bollinger")
        .replace("Kse100", "KSE-100")
    )
    return clean


def _extract_class_shap_vector(shap_vals: Any, class_idx: int, n_features: int) -> np.ndarray:
    """Normalize shap.TreeExplainer multiclass output across SHAP versions to shape (n_features,)."""
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[class_idx], dtype=float)
        return arr.reshape(-1)[:n_features]
    arr = np.asarray(shap_vals, dtype=float)
    if arr.ndim == 3:
        # Shape: (n_samples, n_features, n_classes)
        return arr[0, :, class_idx].reshape(-1)[:n_features]
    if arr.ndim == 2:
        if arr.shape[1] == n_features:
            return arr[0, :]
        if arr.shape[0] == n_features:
            return arr[:, class_idx]
    return arr.reshape(-1)[:n_features]


def _extract_global_clf_abs_importance(shap_vals: Any, n_features: int) -> np.ndarray:
    """Compute mean(|SHAP|) across samples and classes, shape (n_features,)."""
    if isinstance(shap_vals, list):
        stacked = np.stack([np.abs(np.asarray(v, dtype=float)) for v in shap_vals], axis=0)
        return stacked.mean(axis=(0, 1))[:n_features]
    arr = np.asarray(shap_vals, dtype=float)
    if arr.ndim == 3:
        # (n_samples, n_features, n_classes)
        return np.abs(arr).mean(axis=(0, 2))[:n_features]
    if arr.ndim == 2:
        return np.abs(arr).mean(axis=0)[:n_features]
    return np.abs(arr).reshape(-1)[:n_features]


class ShapExplainerEngine:
    """Exact TreeSHAP explanation suite for InvestOPak Module 1."""

    def __init__(self, bundle: ModelBundle):
        self.bundle = bundle
        self.feature_names = list(bundle.feature_names)
        logger.info("Initializing SHAP TreeExplainers for %d features...", len(self.feature_names))
        self.reg_explainer = shap.TreeExplainer(bundle.regressor.model)
        self.clf_explainer = shap.TreeExplainer(bundle.classifier.model)

    def _prepare_eval_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        X_eval = pd.DataFrame(index=X.index)
        for col in self.feature_names:
            if col in X.columns:
                X_eval[col] = pd.to_numeric(X[col], errors="coerce")
            else:
                X_eval[col] = np.nan
        return X_eval[self.feature_names]

    def explain_instance(
        self,
        X_single: pd.DataFrame,
        ticker: str,
        current_price: Optional[float] = None,
        calibrated_probs: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Generate faithful local explanation for both regressor and classifier."""
        if X_single.shape[0] != 1:
            X_single = X_single.iloc[[0]]

        X_eval = self._prepare_eval_frame(X_single)

        # 1. Regressor exact TreeSHAP decomposition
        shap_values_reg = self.reg_explainer.shap_values(X_eval)
        if isinstance(shap_values_reg, list):
            reg_phi = np.asarray(shap_values_reg[0], dtype=float).flatten()
        elif np.asarray(shap_values_reg).ndim > 1:
            reg_phi = np.asarray(shap_values_reg, dtype=float)[0].flatten()
        else:
            reg_phi = np.asarray(shap_values_reg, dtype=float).flatten()

        ev = self.reg_explainer.expected_value
        base_return = float(np.asarray(ev).flatten()[0])
        expected_return = float(self.bundle.regressor.predict(X_eval)[0])
        alpha_return = expected_return - base_return
        additivity_error = abs((base_return + float(np.sum(reg_phi))) - expected_return)

        # 2. Classifier probabilities & exact TreeSHAP for predicted class
        raw_probs = self.bundle.classifier.predict_proba(X_eval)[0]
        class_probs = np.asarray(calibrated_probs, dtype=float).flatten() if calibrated_probs is not None else raw_probs
        class_probs = class_probs / max(float(class_probs.sum()), 1e-12)
        pred_class_idx = int(np.argmax(class_probs))
        direction_label = {0: "Bearish", 1: "Sideways", 2: "Bullish"}.get(pred_class_idx, "Sideways")
        confidence_pct = round(float(class_probs[pred_class_idx]) * 100.0, 1)

        clf_shap_raw = self.clf_explainer.shap_values(X_eval)
        clf_phi_pred_class = _extract_class_shap_vector(clf_shap_raw, pred_class_idx, len(self.feature_names))

        # 3. Domain (Technical vs Fundamental vs Market Context) & 7-pillar breakdown
        categories = ["Valuation", "Profitability", "Solvency", "Trend", "Momentum", "Volatility & Volume", "Market Context"]
        cat_impacts: Dict[str, float] = {c: 0.0 for c in categories}
        cat_abs_weights: Dict[str, float] = {c: 0.0 for c in categories}
        domain_reg_net: Dict[str, float] = {"Technical": 0.0, "Fundamental": 0.0, "Market Context": 0.0}
        domain_reg_abs: Dict[str, float] = {"Technical": 0.0, "Fundamental": 0.0, "Market Context": 0.0}
        domain_clf_abs: Dict[str, float] = {"Technical": 0.0, "Fundamental": 0.0, "Market Context": 0.0}

        drivers_list = []
        for feat_name, phi_r, phi_c in zip(self.feature_names, reg_phi, clf_phi_pred_class):
            cat = get_feature_category(feat_name)
            dom = get_feature_domain(feat_name)
            phi_rf = float(phi_r)
            phi_cf = float(phi_c)
            val_raw = X_eval[feat_name].iloc[0]
            val_out = None if pd.isna(val_raw) else round(float(val_raw), 4)

            cat_impacts[cat] += phi_rf
            cat_abs_weights[cat] += abs(phi_rf)
            domain_reg_net[dom] += phi_rf
            domain_reg_abs[dom] += abs(phi_rf)
            domain_clf_abs[dom] += abs(phi_cf)

            drivers_list.append(
                {
                    "feature": feat_name,
                    "display_name": get_friendly_name(feat_name),
                    "domain": dom,
                    "category": cat,
                    "value": val_out,
                    "return_impact_pct": round(phi_rf, 4),
                    "direction_logodds_impact": round(phi_cf, 4),
                    "contribution_direction": "POSITIVE" if phi_rf > 0 else ("NEGATIVE" if phi_rf < 0 else "NEUTRAL"),
                }
            )

        total_cat_abs = sum(cat_abs_weights.values()) or 1.0
        cat_breakdown = [
            {
                "category": cat,
                "net_impact_pct": round(cat_impacts[cat], 3),
                "weight_pct": round((cat_abs_weights[cat] / total_cat_abs) * 100.0, 1),
            }
            for cat in categories
            if cat_abs_weights[cat] > 0 or cat != "Market Context"
        ]
        leading_pillar = max(cat_breakdown, key=lambda x: x["weight_pct"])["category"]

        tot_dom_reg = sum(domain_reg_abs.values()) or 1.0
        tot_dom_clf = sum(domain_clf_abs.values()) or 1.0
        tech_vs_fund = {
            "regressor_share_pct": {k: round((v / tot_dom_reg) * 100.0, 2) for k, v in domain_reg_abs.items()},
            "regressor_net_impact_pct": {k: round(v, 4) for k, v in domain_reg_net.items()},
            "classifier_share_pct": {k: round((v / tot_dom_clf) * 100.0, 2) for k, v in domain_clf_abs.items()},
        }

        catalysts = sorted([d for d in drivers_list if d["return_impact_pct"] > 0], key=lambda x: x["return_impact_pct"], reverse=True)
        headwinds = sorted([d for d in drivers_list if d["return_impact_pct"] < 0], key=lambda x: x["return_impact_pct"])
        top_tech = sorted([d for d in drivers_list if d["domain"] in ("Technical", "Market Context")], key=lambda x: abs(x["return_impact_pct"]), reverse=True)[:5]
        top_fund = sorted([d for d in drivers_list if d["domain"] == "Fundamental"], key=lambda x: abs(x["return_impact_pct"]), reverse=True)[:5]
        top_clf_drivers = sorted(drivers_list, key=lambda x: abs(x["direction_logodds_impact"]), reverse=True)[:6]

        def _fmt_val(v: Optional[float]) -> str:
            return "N/A" if v is None else f"{v:.2f}"

        cat_summary_text = (
            "; ".join(f"{c['display_name']} ({_fmt_val(c['value'])}) +{c['return_impact_pct']:.2f}%" for c in catalysts[:3])
            if catalysts
            else "No notable positive return contributors"
        )
        head_summary_text = (
            "; ".join(f"{h['display_name']} ({_fmt_val(h['value'])}) {h['return_impact_pct']:.2f}%" for h in headwinds[:3])
            if headwinds
            else "No notable negative return contributors"
        )

        headline = (
            f"Prediction: {direction_label.upper()} ({confidence_pct:.1f}% probability) | "
            f"Expected 20-session raw return: {expected_return:+.2f}% (model baseline {base_return:+.2f}%)."
        )
        exec_summary = (
            f"Primary attribution pillar: {leading_pillar} "
            f"(Technical share {tech_vs_fund['regressor_share_pct']['Technical']:.1f}%, "
            f"Fundamental share {tech_vs_fund['regressor_share_pct']['Fundamental']:.1f}%, "
            f"Market Context {tech_vs_fund['regressor_share_pct']['Market Context']:.1f}%). "
            f"Upward drivers: {cat_summary_text}. Downward drivers: {head_summary_text}."
        )

        return {
            "ticker": ticker,
            "status": "success",
            "shap_additivity_error": round(float(additivity_error), 6),
            "forecast": {
                "direction": direction_label,
                "direction_code": pred_class_idx,
                "expected_return_pct": round(expected_return, 2),
                "baseline_return_pct": round(base_return, 2),
                "alpha_return_pct": round(alpha_return, 2),
                "confidence_pct": confidence_pct,
                "probabilities": {
                    "bearish": round(float(class_probs[0]) * 100.0, 1),
                    "sideways": round(float(class_probs[1]) * 100.0, 1),
                    "bullish": round(float(class_probs[2]) * 100.0, 1),
                },
                "probabilities_unit": {
                    "BEARISH": round(float(class_probs[0]), 4),
                    "SIDEWAYS": round(float(class_probs[1]), 4),
                    "BULLISH": round(float(class_probs[2]), 4),
                },
            },
            "narrative": {
                "headline": headline,
                "executive_summary": exec_summary,
                "primary_pillar": leading_pillar,
            },
            "technical_vs_fundamental": tech_vs_fund,
            "factor_category_breakdown": cat_breakdown,
            "top_positive_drivers": catalysts[:6],
            "top_negative_drivers": headwinds[:6],
            "top_technical_contributors": top_tech,
            "top_fundamental_contributors": top_fund,
            "top_direction_drivers": top_clf_drivers,
        }

    def compute_global_summary(
        self,
        X_sample: pd.DataFrame,
        max_samples: int = 1000,
        random_state: int = settings.RANDOM_STATE,
    ) -> Dict[str, Any]:
        """Compute quantitative global SHAP importance and Technical vs Fundamental attribution."""
        if len(X_sample) > max_samples:
            X_sub = X_sample.sample(n=max_samples, random_state=random_state)
        else:
            X_sub = X_sample
        X_eval = self._prepare_eval_frame(X_sub)

        reg_phi = np.asarray(self.reg_explainer.shap_values(X_eval), dtype=float)
        if reg_phi.ndim == 3:
            reg_phi = reg_phi[:, :, 0]
        reg_mean_abs = np.abs(reg_phi).mean(axis=0)

        clf_phi = self.clf_explainer.shap_values(X_eval)
        clf_mean_abs = _extract_global_clf_abs_importance(clf_phi, len(self.feature_names))

        reg_tot = float(reg_mean_abs.sum()) or 1.0
        clf_tot = float(clf_mean_abs.sum()) or 1.0

        reg_rows = []
        clf_rows = []
        dom_reg: Dict[str, float] = {"Technical": 0.0, "Fundamental": 0.0, "Market Context": 0.0}
        dom_clf: Dict[str, float] = {"Technical": 0.0, "Fundamental": 0.0, "Market Context": 0.0}

        for feat, r_imp, c_imp in zip(self.feature_names, reg_mean_abs, clf_mean_abs):
            dom = get_feature_domain(feat)
            cat = get_feature_category(feat)
            dom_reg[dom] += float(r_imp)
            dom_clf[dom] += float(c_imp)
            reg_rows.append(
                {
                    "feature": feat,
                    "display_name": get_friendly_name(feat),
                    "domain": dom,
                    "category": cat,
                    "mean_abs_shap": round(float(r_imp), 5),
                    "share_pct": round(float(r_imp / reg_tot * 100.0), 2),
                }
            )
            clf_rows.append(
                {
                    "feature": feat,
                    "display_name": get_friendly_name(feat),
                    "domain": dom,
                    "category": cat,
                    "mean_abs_shap": round(float(c_imp), 5),
                    "share_pct": round(float(c_imp / clf_tot * 100.0), 2),
                }
            )

        reg_rows.sort(key=lambda x: x["mean_abs_shap"], reverse=True)
        clf_rows.sort(key=lambda x: x["mean_abs_shap"], reverse=True)

        return {
            "samples_explained": int(len(X_eval)),
            "regressor_domain_share_pct": {k: round(v / reg_tot * 100.0, 2) for k, v in dom_reg.items()},
            "classifier_domain_share_pct": {k: round(v / clf_tot * 100.0, 2) for k, v in dom_clf.items()},
            "regressor_top_features": reg_rows[:15],
            "classifier_top_features": clf_rows[:15],
            "top_technical_regressor": [r for r in reg_rows if r["domain"] in ("Technical", "Market Context")][:8],
            "top_fundamental_regressor": [r for r in reg_rows if r["domain"] == "Fundamental"][:8],
            "top_technical_classifier": [r for r in clf_rows if r["domain"] in ("Technical", "Market Context")][:8],
            "top_fundamental_classifier": [r for r in clf_rows if r["domain"] == "Fundamental"][:8],
        }

    def generate_global_importance_plots(
        self,
        X_sample: pd.DataFrame,
        output_dir: Optional[Path] = None,
        prefix: str = "shap",
    ) -> Dict[str, str]:
        """Generate and save global SHAP importance plots for regression and classification."""
        if output_dir is None:
            output_dir = settings.PLOTS_DIR
        output_dir.mkdir(parents=True, exist_ok=True)

        X_eval = self._prepare_eval_frame(X_sample)

        # 1. Regressor Global Summary Plot
        reg_phi = self.reg_explainer.shap_values(X_eval)
        plt.figure(figsize=(10, 8))
        shap.summary_plot(reg_phi, X_eval, show=False, max_display=15)
        plt.title("InvestOPak 20-Session Return Regressor — Global Feature Importance (SHAP)", fontsize=11)
        plt.tight_layout()
        reg_plot_path = output_dir / f"{prefix}_regressor_summary.png"
        plt.savefig(reg_plot_path, dpi=150)
        plt.close()

        # 2. Classifier Global Summary Bar Plot
        clf_phi = self.clf_explainer.shap_values(X_eval)
        plt.figure(figsize=(10, 8))
        if isinstance(clf_phi, list):
            shap.summary_plot(clf_phi, X_eval, class_names=["Bearish", "Sideways", "Bullish"], show=False, max_display=15)
        elif np.asarray(clf_phi).ndim == 3:
            # Bar plot of mean absolute SHAP across classes
            mean_abs = np.abs(np.asarray(clf_phi)).mean(axis=(0, 2))
            order = np.argsort(mean_abs)[-15:]
            plt.barh([get_friendly_name(self.feature_names[i]) for i in order], mean_abs[order], color="#2563eb")
            plt.xlabel("Mean |SHAP value| across classes")
        else:
            shap.summary_plot(clf_phi, X_eval, show=False, max_display=15)
        plt.title("InvestOPak 20-Session Direction Classifier — Global Feature Importance (SHAP)", fontsize=11)
        plt.tight_layout()
        clf_plot_path = output_dir / f"{prefix}_classifier_summary.png"
        plt.savefig(clf_plot_path, dpi=150)
        plt.close()

        logger.info("Saved SHAP summary plots to %s", output_dir)
        return {
            "regressor_plot": str(reg_plot_path),
            "classifier_plot": str(clf_plot_path),
        }
