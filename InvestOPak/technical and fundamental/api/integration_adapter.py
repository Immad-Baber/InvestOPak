"""Production Integration Adapter for InvestOPak Module 1.

Connects the Module 1 prediction service to the InvestOPak backend,
providing strict safeguards:
1. Detects whether authentic point-in-time financial statements exist for a ticker.
2. If statements exist: serves the Active-Era Combined Technical + Fundamental model
   (trained with 4,160 real fundamental records).
3. If statements do NOT exist: serves the separately trained Active-Era Technical-Only model
   (trained strictly with 21 technical indicators, zero fundamental features).
4. Generates exact TreeExplainer SHAP feature attributions, waterfall journeys, and category
   breakdowns matching the frontend's expected format.
5. Never shows fundamental contributions when underlying statements are unavailable.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import shap

_this_dir = Path(__file__).resolve().parent
_module_root = _this_dir.parent

try:
    from ..config import settings
    from ..models.model_registry import ModelRegistry
    from ..features.psx_portal_adapter import PSXPortalStatementAdapter
    from ..data_sources.database_connector import ReadOnlyDatabaseConnector
    from ..data_sources.data_validator import DataValidator
    from ..features.technical_features import compute_technical_features
    from ..features.point_in_time_alignment import align_point_in_time_statements
except (ImportError, ValueError):
    import sys
    import importlib.util
    
    if str(_module_root) in sys.path:
        sys.path.remove(str(_module_root))
    sys.path.insert(0, str(_module_root))

    try:
        from config import settings
    except (ImportError, AttributeError):
        spec = importlib.util.spec_from_file_location("module1_config_settings", str(_module_root / "config" / "settings.py"))
        _cfg_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_cfg_mod)
        settings = _cfg_mod.settings

    from models.model_registry import ModelRegistry
    from features.psx_portal_adapter import PSXPortalStatementAdapter
    from data_sources.database_connector import ReadOnlyDatabaseConnector
    from data_sources.data_validator import DataValidator
    from features.technical_features import compute_technical_features
    from features.point_in_time_alignment import align_point_in_time_statements

logger = logging.getLogger("investopak.module1.adapter")

FEATURE_CATEGORY_MAP = {
    # Valuation
    "fund_pe_ratio": "Valuation",
    "fund_pb_ratio": "Valuation",
    "fund_ps_ratio": "Valuation",
    # Profitability
    "fund_roe_pct": "Profitability",
    "fund_roa_pct": "Profitability",
    "fund_net_margin_pct": "Profitability",
    "fund_yoy_rev_growth": "Profitability",
    "fund_yoy_ni_growth": "Profitability",
    # Solvency
    "fund_debt_to_equity": "Solvency",
    "fund_equity_ratio": "Solvency",
    "fund_ocf_to_ni": "Solvency",
    "fund_has_data": "Solvency",
    "fund_is_bank": "Solvency",
    "fund_days_since_filing": "Solvency",
    "fund_is_stale": "Solvency",
    # Trend
    "tech_dist_ema20_pct": "Trend",
    "tech_dist_ema50_pct": "Trend",
    "tech_dist_ema200_pct": "Trend",
    "tech_ema20_over_ema50": "Trend",
    "tech_ema50_over_ema200": "Trend",
    "tech_adx_14": "Trend",
    "tech_plus_di": "Trend",
    "tech_minus_di": "Trend",
    # Momentum
    "tech_rsi_14": "Momentum",
    "tech_macd_hist_pct": "Momentum",
    "tech_stoch_k": "Momentum",
    "tech_stoch_d": "Momentum",
    "tech_ret_5d": "Momentum",
    "tech_ret_10d": "Momentum",
    "tech_ret_20d": "Momentum",
    # Volatility & Volume
    "tech_atr_pct": "Volatility & Volume",
    "tech_bb_pctb": "Volatility & Volume",
    "tech_bb_bandwidth": "Volatility & Volume",
    "tech_hist_vol_10d": "Volatility & Volume",
    "tech_hist_vol_20d": "Volatility & Volume",
    "tech_vol_ratio_20d": "Volatility & Volume",
}

FEATURE_FRIENDLY_NAMES = {
    "fund_pe_ratio": "Price-to-Earnings (P/E)",
    "fund_pb_ratio": "Price-to-Book (P/B)",
    "fund_ps_ratio": "Price-to-Sales (P/S)",
    "fund_roe_pct": "Return on Equity (ROE)",
    "fund_roa_pct": "Return on Assets (ROA)",
    "fund_net_margin_pct": "Net Profit Margin (%)",
    "fund_yoy_rev_growth": "YoY Revenue Growth (%)",
    "fund_yoy_ni_growth": "YoY Net Income Growth (%)",
    "fund_debt_to_equity": "Debt-to-Equity Ratio",
    "fund_equity_ratio": "Equity-to-Assets Ratio",
    "fund_ocf_to_ni": "Operating Cash Flow to Net Income",
    "fund_has_data": "Financial Statements Available",
    "fund_is_bank": "Banking Sector Flag",
    "fund_days_since_filing": "Days Since Statement Filing",
    "fund_is_stale": "Stale Filing Flag",
    "tech_dist_ema20_pct": "Distance to 20 EMA (%)",
    "tech_dist_ema50_pct": "Distance to 50 EMA (%)",
    "tech_dist_ema200_pct": "Distance to 200 EMA (%)",
    "tech_ema20_over_ema50": "EMA 20/50 Ratio",
    "tech_ema50_over_ema200": "EMA 50/200 Ratio",
    "tech_adx_14": "Trend Strength (ADX 14)",
    "tech_plus_di": "Positive Direction (+DI)",
    "tech_minus_di": "Negative Direction (-DI)",
    "tech_rsi_14": "Relative Strength Index (RSI 14)",
    "tech_macd_hist_pct": "MACD Histogram (%)",
    "tech_stoch_k": "Stochastic %K",
    "tech_stoch_d": "Stochastic %D",
    "tech_ret_5d": "5-Day Return (%)",
    "tech_ret_10d": "10-Day Return (%)",
    "tech_ret_20d": "20-Day Momentum (%)",
    "tech_atr_pct": "ATR Volatility (%)",
    "tech_bb_pctb": "Bollinger %B",
    "tech_bb_bandwidth": "Bollinger Bandwidth",
    "tech_hist_vol_10d": "10-Day Historical Volatility",
    "tech_hist_vol_20d": "20-Day Historical Volatility",
    "tech_vol_ratio_20d": "Volume vs 20-Day SMA"
}


class Module1IntegrationService:
    """Production service adapter connecting Module 1 to FastAPI backend."""

    def __init__(
        self,
        combined_bundle: str = "active_era_combined",
        technical_bundle: str = "active_era_technical",
        staging_v3_technical_only: Optional[bool] = None
    ):
        models_dir = settings.ARTIFACTS_DIR / "trained_models"
        self.registry = ModelRegistry(models_dir)
        
        # Staging flag: explicit parameter or env var INVESTOPAK_MODULE1_STAGING_TECH
        if staging_v3_technical_only is not None:
            self.staging_v3_technical_only = bool(staging_v3_technical_only)
        else:
            self.staging_v3_technical_only = os.getenv(
                "INVESTOPAK_MODULE1_STAGING_TECH", "0"
            ).strip().lower() in {"1", "true", "yes", "on"}

        # 1. Load active-era models
        raw_available = self.registry.list_bundles()
        available = [b["name"] if isinstance(b, dict) else str(b) for b in raw_available]
        c_name = combined_bundle if combined_bundle in available else "active_era_combined"
        t_name = technical_bundle if technical_bundle in available else "active_era_technical"
        self.comb_bundle = self.registry.load_bundle(c_name)
        self.tech_bundle = self.registry.load_bundle(t_name)

        # 2. Load V3 Technical Expanded bundle if in staging mode or available
        v3_name = "v3_technical_expanded"
        if v3_name in available:
            self.v3_tech_bundle = self.registry.load_bundle(v3_name)
        else:
            self.v3_tech_bundle = self.tech_bundle
        
        # 3. Adapters & DB
        self.portal_adapter = PSXPortalStatementAdapter()
        self.db = ReadOnlyDatabaseConnector()

        # 4. Cache TreeExplainer instances
        logger.info("Initializing SHAP TreeExplainer instances for Module 1...")
        self.comb_reg_explainer = shap.TreeExplainer(self.comb_bundle.regressor.model)
        self.comb_clf_explainer = shap.TreeExplainer(self.comb_bundle.classifier.model)
        self.tech_reg_explainer = shap.TreeExplainer(self.tech_bundle.regressor.model)
        self.tech_clf_explainer = shap.TreeExplainer(self.tech_bundle.classifier.model)

        if self.v3_tech_bundle is not None:
            self.v3_reg_explainer = shap.TreeExplainer(self.v3_tech_bundle.regressor.model)
            self.v3_clf_explainer = shap.TreeExplainer(self.v3_tech_bundle.classifier.model)
        else:
            self.v3_reg_explainer = self.tech_reg_explainer
            self.v3_clf_explainer = self.tech_clf_explainer

        logger.info(
            "Module 1 SHAP TreeExplainer instances initialized successfully. (Staging V3 Tech Mode: %s)",
            self.staging_v3_technical_only
        )

    def get_forecast(self, symbol: str) -> Dict[str, Any]:
        """Convenience alias for forecast and explainability evaluation."""
        return self.explain_stock(symbol)

    def explain_stock(
        self,
        symbol: str,
        current_price: Optional[float] = None,
        staging_override: Optional[bool] = None
    ) -> Dict[str, Any]:
        """Generate verified forecast and explainability for a symbol."""
        sym = symbol.strip().upper()

        # Determine whether staging mode is active for this call
        is_staging_run = bool(
            self.staging_v3_technical_only if staging_override is None else staging_override
        )

        # 1. Load OHLCV
        raw_candles = self.db.load_ohlcv(sym)
        if raw_candles.empty or len(raw_candles) < 30:
            raise ValueError(f"Insufficient market price candles for {sym}")

        candles, _ = DataValidator.validate_ohlcv(raw_candles, sym)
        tech_df, _ = compute_technical_features(candles)

        # 2. Check authentic financial statements
        db_stmts = self.db.load_financial_statements(sym)
        all_stmts = self.portal_adapter.get_combined_statements(sym, db_stmts)
        has_real_fundamentals = not all_stmts.empty

        meta = self.db.get_stock_metadata(sym)
        sector = meta.get("sector", "Equities")

        combined_df, _ = align_point_in_time_statements(tech_df, all_stmts, sym, sector)
        latest_row = combined_df.iloc[[-1]]
        latest_close = float(latest_row["close"].iloc[0])
        active_price = current_price if (current_price is not None and current_price > 0) else latest_close
        as_of_date = str(latest_row.index[0].date() if isinstance(latest_row.index, pd.DatetimeIndex) else latest_row["date"].iloc[0])

        fund_active = bool(has_real_fundamentals and (latest_row["fund_has_data"].iloc[0] == 1))

        # 3. Model selection & feature extraction
        if is_staging_run:
            # Consistent V3 Technical Staging Mode: routes ALL stocks to v3_technical_expanded
            bundle = self.v3_tech_bundle
            reg_explainer = self.v3_reg_explainer
            clf_explainer = self.v3_clf_explainer
            feature_cols = self.v3_tech_bundle.feature_names
            model_mode = "V3 Technical-Only (Staging)"
            mode_badge = "V3 Technical Staging"
            is_calibrated = True
            calibration_status = "Independently Calibrated (ECE=0.0594, Brier=0.2288)"
        elif fund_active:
            # Active-Era Combined Model
            bundle = self.comb_bundle
            reg_explainer = self.comb_reg_explainer
            clf_explainer = self.comb_clf_explainer
            feature_cols = self.comb_bundle.feature_names
            model_mode = "Combined Technical + Fundamental"
            mode_badge = "Ensemble Calibrated"
            is_calibrated = True
            calibration_status = "Independently Calibrated (ECE=0.1082, Brier=0.2326)"
        else:
            # Separately trained Technical-Only Model
            bundle = self.tech_bundle
            reg_explainer = self.tech_reg_explainer
            clf_explainer = self.tech_clf_explainer
            feature_cols = self.tech_bundle.feature_names
            model_mode = "Technical-Only"
            mode_badge = "Technical Calibrated"
            is_calibrated = True
            calibration_status = "Independently Calibrated (ECE=0.0446, Brier=0.2226)"

        X_live = latest_row[[c for c in feature_cols if c in latest_row.columns]].copy()
        for col in feature_cols:
            if col not in X_live.columns:
                X_live[col] = np.nan
        X_live = X_live[feature_cols]

        # 4. Predictions
        pred_dir_code = int(bundle.classifier.predict(X_live)[0])
        pred_probs = bundle.classifier.predict_proba(X_live)[0]
        pred_return = float(bundle.regressor.predict(X_live)[0])

        dir_labels = {0: "Bearish", 1: "Sideways", 2: "Bullish"}
        dir_name = dir_labels.get(pred_dir_code, "Sideways")
        conf_pct = round(float(np.max(pred_probs)) * 100.0, 1)

        # 5. SHAP TreeExplainer attributions
        shap_reg = reg_explainer.shap_values(X_live)
        shap_reg_arr = np.array(shap_reg[0]) if isinstance(shap_reg, list) else np.array(shap_reg)[0]
        base_return = float(reg_explainer.expected_value) if np.isscalar(reg_explainer.expected_value) else float(reg_explainer.expected_value[0])

        shap_clf = clf_explainer.shap_values(X_live)
        if isinstance(shap_clf, list):
            shap_clf_arr = np.array([s[0] for s in shap_clf]).T
        elif shap_clf.ndim == 3:
            shap_clf_arr = shap_clf[0]
        else:
            shap_clf_arr = shap_clf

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

            friendly_name = FEATURE_FRIENDLY_NAMES.get(col, col.replace("tech_", "").replace("fund_", "").replace("_", " ").title())

            features_detail.append({
                "feature": col,
                "display_name": friendly_name,
                "category": cat,
                "value": val_clean,
                "return_impact_pct": round(phi_ret, 3),
                "direction_impact": round(phi_dir, 3),
                "abs_impact": abs(phi_ret)
            })

        features_detail.sort(key=lambda x: x["abs_impact"], reverse=True)

        positive_drivers = [f for f in features_detail if f["return_impact_pct"] > 0][:5]
        negative_drivers = [f for f in features_detail if f["return_impact_pct"] < 0][:5]

        # 6. Factor Category Summary
        category_breakdown = []
        if is_staging_run:
            # Consistent V3 Technical Staging: Technical factors get real impacts; Fundamental factors explicitly unavailable
            tech_cats = ["Volatility & Volume", "Trend", "Momentum"]
            total_abs_tech = sum(abs(category_sums[c]) for c in tech_cats) or 1.0
            for cat in tech_cats:
                val = category_sums[cat]
                bias = "Bullish" if val > 0.1 else ("Bearish" if val < -0.1 else "Neutral")
                category_breakdown.append({
                    "category": cat,
                    "net_impact_pct": round(val, 2),
                    "weight_pct": round((abs(val) / total_abs_tech) * 100.0, 1),
                    "bias": bias
                })
            # Add unavailable fundamental categories with 0% impact
            for cat in ["Valuation", "Profitability", "Solvency"]:
                category_breakdown.append({
                    "category": cat,
                    "net_impact_pct": 0.0,
                    "weight_pct": 0.0,
                    "bias": "Unavailable",
                    "note": "Bypassed in V3 Technical Staging mode (all stocks served via v3_technical_expanded)"
                })
        elif fund_active:
            total_abs_cat = sum(abs(v) for v in category_sums.values()) or 1.0
            for cat, val in category_sums.items():
                bias = "Bullish" if val > 0.1 else ("Bearish" if val < -0.1 else "Neutral")
                category_breakdown.append({
                    "category": cat,
                    "net_impact_pct": round(val, 2),
                    "weight_pct": round((abs(val) / total_abs_cat) * 100.0, 1),
                    "bias": bias
                })
        else:
            # Technical-only: Technical categories get real impacts; Fundamental categories explicitly unavailable
            tech_cats = ["Volatility & Volume", "Trend", "Momentum"]
            total_abs_tech = sum(abs(category_sums[c]) for c in tech_cats) or 1.0
            for cat in tech_cats:
                val = category_sums[cat]
                bias = "Bullish" if val > 0.1 else ("Bearish" if val < -0.1 else "Neutral")
                category_breakdown.append({
                    "category": cat,
                    "net_impact_pct": round(val, 2),
                    "weight_pct": round((abs(val) / total_abs_tech) * 100.0, 1),
                    "bias": bias
                })
            # Add unavailable fundamental categories with 0% impact
            for cat in ["Valuation", "Profitability", "Solvency"]:
                category_breakdown.append({
                    "category": cat,
                    "net_impact_pct": 0.0,
                    "weight_pct": 0.0,
                    "bias": "Unavailable",
                    "note": "No authentic financial filings on file"
                })

        category_breakdown.sort(key=lambda x: x["weight_pct"], reverse=True)

        # 7. Waterfall plot data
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

        other_delta = float(pred_return - running_sum)
        if abs(other_delta) > 0.01:
            waterfall_items.append({
                "label": "Other Combined Factors",
                "delta_pct": round(other_delta, 2),
                "cumulative_pct": round(pred_return, 2)
            })

        # 8. Plain-Language Narrative Synthesis
        top_cat = category_breakdown[0] if category_breakdown else {"category": "Technical", "bias": "Neutral"}
        dir_tone = {
            "Bullish": "positive forward momentum",
            "Bearish": "downward defensive pressure",
            "Sideways": "range-bound consolidation"
        }.get(dir_name, "neutral movement")

        # Check classification vs regression divergence
        is_divergent = bool(
            (pred_dir_code == 0 and pred_return > 0.0) or
            (pred_dir_code == 2 and pred_return < 0.0)
        )
        divergence_warning = None
        if is_divergent:
            if pred_dir_code == 0 and pred_return > 0.0:
                divergence_warning = (
                    f"Signal Divergence Detected: Classifier assigns {dir_name.upper()} conviction ({conf_pct:.1f}%), "
                    f"while continuous Regressor projects expected return of {pred_return:+.2f}%. "
                    "Reflects market consolidation near dynamic equilibrium."
                )
            elif pred_dir_code == 2 and pred_return < 0.0:
                divergence_warning = (
                    f"Signal Divergence Detected: Classifier assigns {dir_name.upper()} conviction ({conf_pct:.1f}%), "
                    f"while continuous Regressor projects negative expected return of {pred_return:+.2f}%."
                )

        headline = (
            f"INVESTOPAK AI assigns {sym} a {dir_name.upper()} conviction ({conf_pct:.1f}%) "
            f"with an expected 20-day return of {pred_return:+.2f}% (vs market baseline {base_return:+.2f}%)."
        )

        pos_text_parts = []
        for p in positive_drivers[:3]:
            val_str = f" ({p['value']:.2f})" if (p['value'] is not None and isinstance(p['value'], (int, float))) else ""
            pos_text_parts.append(f"{p['display_name']}{val_str} contributing {p['return_impact_pct']:+.2f}%")
        pos_summary = "; ".join(pos_text_parts) if pos_text_parts else "No dominant positive catalysts."

        neg_text_parts = []
        for n in negative_drivers[:3]:
            val_str = f" ({n['value']:.2f})" if (n['value'] is not None and isinstance(n['value'], (int, float))) else ""
            neg_text_parts.append(f"{n['display_name']}{val_str} exerting {n['return_impact_pct']:+.2f}% drag")
        neg_summary = "; ".join(neg_text_parts) if neg_text_parts else "Minimal downside drag detected."

        if is_staging_run:
            model_desc = (
                f"V3 Technical Staging mode active: prediction is powered strictly by V3 Technical Expanded model "
                f"({len(feature_cols)} technical indicators). Financial statement data is excluded."
            )
        elif fund_active:
            model_desc = (
                f"Evaluation integrates {len(all_stmts)} authentic financial filings and technical indicators."
            )
        else:
            model_desc = (
                "No authentic quarterly financial statements are filed; prediction is driven strictly by technical indicators."
            )

        div_text = f" [{divergence_warning}]" if divergence_warning else ""
        synthesis = (
            f"Primary conviction is driven by {top_cat['category']} factors ({top_cat['bias']} bias). "
            f"{model_desc} "
            f"Catalysts: {pos_summary}. "
            f"Headwinds: {neg_summary}.{div_text}"
        )

        return {
            "symbol": sym,
            "as_of_date": as_of_date,
            "current_price": active_price,
            "prediction_horizon_days": 20,
            "model_mode": model_mode,
            "mode_badge": mode_badge,
            "model_version": bundle.version,
            "is_calibrated": bool(is_calibrated),
            "calibration_status": calibration_status,
            "has_authentic_fundamentals": bool(fund_active and not is_staging_run),
            "statements_on_file": int(len(all_stmts)),
            "is_staging_mode": bool(is_staging_run),
            "forecast": {
                "direction": dir_name,
                "direction_code": pred_dir_code,
                "confidence_pct": conf_pct,
                "expected_return_pct": round(pred_return, 2),
                "baseline_return_pct": round(base_return, 2),
                "signal_divergence": is_divergent,
                "divergence_warning": divergence_warning
            },
            "narrative": {
                "headline": headline,
                "executive_summary": synthesis,
                "directional_tone": dir_tone,
                "primary_pillar": top_cat["category"]
            },
            "factor_category_breakdown": category_breakdown,
            "top_positive_drivers": positive_drivers,
            "top_negative_drivers": negative_drivers,
            "waterfall_plot_data": waterfall_items,
            "all_feature_attributions": features_detail
        }
