"""Conflict detection rules (rule-based disconfirmation).

Identifies contradictions between price trends, momentum oscillators, volume,
and HMM regime classifications:
  1. price_vs_ema_vs_macd : Trend vs momentum divergence
  2. rsi_overbought_bullish : Overbought condition within a Bullish regime (or oversold in Bearish)
  3. obv_divergence        : Price movement unsupported by On-Balance Volume
  4. volatility_spike      : Recent ATR elevated above historical baseline
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd


def detect_conflicts(
    df: pd.DataFrame,
    ind: Dict[str, Any],
    regime_info: Dict[str, Any],
    market_info: Dict[str, Any] | None = None
) -> List[Dict[str, str]]:
    """Examine indicators and regime to return active conflicts: [{rule, severity, text}]."""
    conflicts: List[Dict[str, str]] = []
    if df is None or len(df) < 20:
        return conflicts

    close = df["close"]
    last_close = float(close.iloc[-1])

    # 1. Price vs EMA vs MACD momentum
    try:
        ema_lines = ind.get("ema", {}).get("lines", {})
        macd_frame = ind.get("_macd", {}).get("frame")
        if ema_lines and macd_frame is not None and len(macd_frame) > 0:
            first_ema_series = next(iter(ema_lines.values()))
            first_ema_valid = first_ema_series.dropna()
            if len(first_ema_valid) > 0:
                fast_ema = float(first_ema_valid.iloc[-1])
                hist = float(macd_frame["hist"].dropna().iloc[-1])
                if last_close > fast_ema and hist < -0.05:
                    conflicts.append({
                        "rule": "price_vs_ema_vs_macd",
                        "severity": "caution",
                        "text": f"Price (Rs. {last_close:.2f}) trades above EMA, but MACD momentum is negative (hist: {hist:.2f}), indicating waning upside momentum."
                    })
                elif last_close < fast_ema and hist > 0.05:
                    conflicts.append({
                        "rule": "price_vs_ema_vs_macd",
                        "severity": "caution",
                        "text": f"Price (Rs. {last_close:.2f}) trades below EMA, but MACD momentum is positive (hist: {hist:.2f}), suggesting counter-trend momentum."
                    })
    except Exception:
        pass

    # 2. RSI Overbought in Bullish Regime / Oversold in Bearish Regime
    try:
        rsi_series = ind.get("rsi", {}).get("lines", {}).get("rsi")
        if rsi_series is not None:
            rsi_valid = rsi_series.dropna()
            if len(rsi_valid) > 0:
                rsi_val = float(rsi_valid.iloc[-1])
                reg_label = regime_info.get("label", "")
                if reg_label == "Bullish" and rsi_val >= 70.0:
                    conflicts.append({
                        "rule": "rsi_overbought_bullish",
                        "severity": "warning",
                        "text": f"Stock is in a Bullish regime, but RSI ({rsi_val:.1f}) is overbought (\u2265 70), indicating near-term exhaustion and pullback risk."
                    })
                elif reg_label == "Bearish" and rsi_val <= 30.0:
                    conflicts.append({
                        "rule": "rsi_oversold_bearish",
                        "severity": "caution",
                        "text": f"Stock is in a Bearish regime, but RSI ({rsi_val:.1f}) is oversold (\u2264 30), signaling potential mean-reversion bounce risk."
                    })
    except Exception:
        pass

    # 3. OBV Divergence (over 20 sessions)
    try:
        obv_series = ind.get("obv", {}).get("lines", {}).get("obv")
        if obv_series is not None and len(close) >= 20:
            obv_valid = obv_series.dropna()
            if len(obv_valid) >= 20:
                price_chg = (close.iloc[-1] / close.iloc[-20]) - 1.0
                obv_diff = obv_valid.iloc[-1] - obv_valid.iloc[-20]
                if price_chg > 0.03 and obv_diff < 0:
                    conflicts.append({
                        "rule": "obv_divergence",
                        "severity": "warning",
                        "text": "Bearish OBV divergence: Price advanced over the last 20 sessions while On-Balance Volume fell, signaling lack of institutional volume support."
                    })
                elif price_chg < -0.03 and obv_diff > 0:
                    conflicts.append({
                        "rule": "obv_divergence",
                        "severity": "caution",
                        "text": "Bullish OBV divergence: Price declined over the last 20 sessions while On-Balance Volume rose, signaling quiet volume accumulation."
                    })
    except Exception:
        pass

    # 4. Volatility Spike (ATR vs 60-day baseline)
    try:
        atr_series = ind.get("atr", {}).get("lines", {}).get("atr")
        if atr_series is not None:
            atr_valid = atr_series.dropna()
            if len(atr_valid) >= 30:
                curr_atr = float(atr_valid.iloc[-1])
                baseline_window = min(len(atr_valid), 60)
                mean_atr = float(atr_valid.iloc[-baseline_window:].mean())
                if mean_atr > 0 and curr_atr >= 1.4 * mean_atr:
                    spike_pct = int(((curr_atr / mean_atr) - 1.0) * 100)
                    conflicts.append({
                        "rule": "volatility_spike",
                        "severity": "warning",
                        "text": f"Volatility spike: Current ATR ({curr_atr:.2f}) is {spike_pct}% above its {baseline_window}-day average ({mean_atr:.2f}), widening risk bounds."
                    })
    except Exception:
        pass

    # 5. Macro Market vs Stock Regime Divergence
    try:
        if market_info:
            m_code = market_info.get("code")
            s_code = regime_info.get("code")
            if s_code == "Bullish" and m_code == "Bearish":
                conflicts.append({
                    "rule": "market_vs_stock_regime",
                    "severity": "warning",
                    "text": f"Macro headwind: Stock exhibits a Bullish setup, but the broader KSE-100 benchmark is in a Trending Bearish regime ({market_info.get('confidence', 0)}% confidence). High risk of broader market drag."
                })
            elif s_code == "Bearish" and m_code == "Bullish":
                conflicts.append({
                    "rule": "market_vs_stock_regime",
                    "severity": "caution",
                    "text": f"Macro divergence: Stock exhibits a Bearish setup despite the broader KSE-100 benchmark being in a Trending Bullish regime. Check for company-specific headwinds."
                })
    except Exception:
        pass

    return conflicts


def detect_multimodal_conflicts(
    ticker: str,
    as_of_date: Optional[str] = None,
    forecasts: Optional[Dict[str, Any]] = None,
    technical_snapshot: Optional[Dict[str, Any]] = None,
    fundamentals: Optional[Dict[str, Any]] = None,
    news_snapshot: Optional[Dict[str, Any]] = None,
    regime_info: Optional[Dict[str, Any]] = None,
    risk_assessment: Optional[Dict[str, Any]] = None,
    sector: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Unified Rule-Based Multimodal Conflict Detector (FYP1 Final).

    Covers 6 conflict categories:
      A. Technical vs Technical (RSI vs MACD, Price vs EMA/MACD)
      B. Technical/Forecast vs Fundamental (bank-aware: D/E skipped for Financial/Banks)
      C. Technical/Forecast vs News Sentiment (missing news is NOT treated as negative)
      D. Stock Forecast vs KSE-100 Market Regime
      E. Cross-Horizon Disagreement (bidirectional 5D / 10D / 20D)
      F. Forecast Conviction vs Investment Risk / Liquidity
    """
    from datetime import datetime, timezone

    ts = as_of_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    conflicts: List[Dict[str, Any]] = []

    tech = technical_snapshot or {}
    fc = forecasts or {}
    fund = fundamentals or {}
    news = news_snapshot or {}
    reg = regime_info or {}
    risk = risk_assessment or {}

    is_bank = bool(sector and any(k in sector.lower() for k in ("bank", "financial", "insurance", "leasing", "modaraba")))

    def _add(
        rule_id: str,
        category: str,
        conflict_type: str,
        severity: str,
        horizon: str,
        explanation: str,
        evidence: Dict[str, Any],
        source_component: str,
        data_availability: str = "available",
    ) -> None:
        conflicts.append({
            "rule_id": rule_id,
            "category": category,
            "conflict_type": conflict_type,
            "severity": severity,
            "horizon": horizon,
            "explanation": explanation,
            "evidence": evidence,
            "source_component": source_component,
            "data_availability": data_availability,
            "timestamp": ts,
        })

    # Helper to extract directional bias ("bullish", "bearish", "neutral") from horizon forecast
    def _horizon_bias(h_key: str) -> Tuple[Optional[str], float, Optional[Dict[str, Any]]]:
        h_obj = fc.get(h_key)
        if not isinstance(h_obj, dict) or h_obj.get("status") == "unavailable":
            return None, 0.0, None
        probs = h_obj.get("probabilities") or {}
        pred = str(h_obj.get("predicted_label") or "")
        conf = float(h_obj.get("confidence") or 0.0)
        p_up = float(probs.get("Bullish", probs.get("Up", 0.0)))
        p_dn = float(probs.get("Bearish", probs.get("Down/Flat", 0.0)))
        if "bull" in pred.lower() or pred == "Up":
            return "bullish", conf, {"predicted_label": pred, "p_up": p_up, "p_down": p_dn, "confidence": conf}
        if "bear" in pred.lower() or "down" in pred.lower():
            return "bearish", conf, {"predicted_label": pred, "p_up": p_up, "p_down": p_dn, "confidence": conf}
        return "neutral", conf, {"predicted_label": pred, "p_up": p_up, "p_down": p_dn, "confidence": conf}

    # --- Category A: Technical vs Technical ---
    rsi_14 = tech.get("rsi_14")
    macd_hist = tech.get("macd_hist")
    close_px = tech.get("close")
    ema_20 = tech.get("ema_20")

    if rsi_14 is not None and macd_hist is not None:
        try:
            r_val, m_val = float(rsi_14), float(macd_hist)
            if r_val >= 70.0 and m_val < 0.0:
                _add(
                    "tech_rsi_overbought_macd_bearish", "A", "technical_vs_technical", "warning", "short_term",
                    f"RSI(14) is overbought ({r_val:.1f} >= 70) while MACD histogram is negative ({m_val:.3f}), signaling fading upside momentum.",
                    {"rsi_14": round(r_val, 2), "macd_hist": round(m_val, 4)},
                    "technical_engine",
                )
            elif r_val <= 30.0 and m_val > 0.0:
                _add(
                    "tech_rsi_oversold_macd_bullish", "A", "technical_vs_technical", "caution", "short_term",
                    f"RSI(14) is oversold ({r_val:.1f} <= 30) while MACD histogram turned positive ({m_val:.3f}), indicating early mean-reversion vs weak trend.",
                    {"rsi_14": round(r_val, 2), "macd_hist": round(m_val, 4)},
                    "technical_engine",
                )
        except (TypeError, ValueError):
            pass

    if close_px is not None and ema_20 is not None and macd_hist is not None:
        try:
            c_v, e_v, m_v = float(close_px), float(ema_20), float(macd_hist)
            if c_v > e_v and m_v < 0.0:
                _add(
                    "tech_price_above_ema_macd_neg", "A", "technical_vs_technical", "caution", "short_term",
                    f"Price ({c_v:.2f}) remains above EMA20 ({e_v:.2f}), but MACD histogram ({m_v:.3f}) has crossed negative.",
                    {"close": round(c_v, 2), "ema_20": round(e_v, 2), "macd_hist": round(m_v, 4)},
                    "technical_engine",
                )
            elif c_v < e_v and m_v > 0.0:
                _add(
                    "tech_price_below_ema_macd_pos", "A", "technical_vs_technical", "info", "short_term",
                    f"Price ({c_v:.2f}) is below EMA20 ({e_v:.2f}) while MACD histogram ({m_v:.3f}) is recovering positive.",
                    {"close": round(c_v, 2), "ema_20": round(e_v, 2), "macd_hist": round(m_v, 4)},
                    "technical_engine",
                )
        except (TypeError, ValueError):
            pass

    # --- Category B: Technical / Forecast vs Fundamental (bank-aware) ---
    b5, c5, ev5 = _horizon_bias("5d")
    b10, c10, ev10 = _horizon_bias("10d")
    b20, c20, ev20 = _horizon_bias("20d")
    bullish_any = (b5 == "bullish") or (b10 == "bullish") or (b20 == "bullish")
    bearish_any = (b5 == "bearish") or (b10 == "bearish") or (b20 == "bearish")

    fund_avail = "available" if fund else "missing"
    if fund:
        pe = fund.get("pe_ratio") or fund.get("pe")
        de = fund.get("debt_to_equity") or fund.get("de_ratio")
        yoy_eps = fund.get("earnings_growth_yoy") or fund.get("eps_growth_yoy")
        roe = fund.get("roe")
        try:
            if bullish_any and pe is not None and float(pe) > 30.0:
                _add(
                    "fund_high_pe_vs_bullish_forecast", "B", "forecast_vs_fundamental", "caution", "20d",
                    f"Bullish forecast faces rich valuation headwind (P/E = {float(pe):.1f} > 30.0).",
                    {"pe_ratio": round(float(pe), 2), "is_bank": is_bank},
                    "fundamental_panel",
                )
            if bullish_any and yoy_eps is not None and float(yoy_eps) < -0.15:
                _add(
                    "fund_earnings_contraction_vs_bullish", "B", "forecast_vs_fundamental", "warning", "20d",
                    f"Bullish technical/forecast setup conflicts with YoY earnings contraction ({float(yoy_eps)*100:.1f}%).",
                    {"earnings_growth_yoy": round(float(yoy_eps), 4)},
                    "fundamental_panel",
                )
            if not is_bank and bullish_any and de is not None and float(de) > 2.5:
                _add(
                    "fund_high_leverage_vs_bullish", "B", "forecast_vs_fundamental", "warning", "20d",
                    f"Elevated non-financial leverage (Debt/Equity = {float(de):.2f} > 2.5) conflicts with bullish outlook.",
                    {"debt_to_equity": round(float(de), 2), "is_bank": False},
                    "fundamental_panel",
                )
            if bearish_any and pe is not None and 0 < float(pe) < 8.0 and (roe is None or float(roe) > 0.12):
                _add(
                    "fund_deep_value_vs_bearish", "B", "forecast_vs_fundamental", "info", "20d",
                    f"Near-term bearish technical/forecast setup contrasts with low valuation (P/E = {float(pe):.1f}).",
                    {"pe_ratio": round(float(pe), 2)},
                    "fundamental_panel",
                )
        except (TypeError, ValueError):
            pass

    # --- Category C: Technical / Forecast vs News Sentiment ---
    has_news = bool(news.get("news_has_article") or (news.get("article_count_7d") or 0) > 0)
    news_sent = news.get("sentiment_score") or news.get("news_sentiment_7d")
    if has_news and news_sent is not None:
        try:
            ns = float(news_sent)
            if bullish_any and ns <= -0.25:
                _add(
                    "news_negative_vs_bullish_forecast", "C", "forecast_vs_news", "warning", "5d",
                    f"Negative recent news sentiment ({ns:.2f}) conflicts with bullish model/technical signals.",
                    {"news_sentiment": round(ns, 3), "article_count_7d": news.get("article_count_7d")},
                    "news_sentiment_panel", "available",
                )
            elif bearish_any and ns >= 0.25:
                _add(
                    "news_positive_vs_bearish_forecast", "C", "forecast_vs_news", "caution", "5d",
                    f"Positive recent news sentiment ({ns:.2f}) diverges from bearish technical/forecast signals.",
                    {"news_sentiment": round(ns, 3), "article_count_7d": news.get("article_count_7d")},
                    "news_sentiment_panel", "available",
                )
        except (TypeError, ValueError):
            pass

    # --- Category D: Forecast vs Market Regime (KSE-100 HMM) ---
    m_regime = str(reg.get("regime") or reg.get("label") or reg.get("code") or "")
    m_bear = "bear" in m_regime.lower()
    m_bull = "bull" in m_regime.lower()
    if m_bear and (b5 == "bullish" or b10 == "bullish" or b20 == "bullish"):
        _add(
            "regime_bearish_vs_bullish_forecast", "D", "forecast_vs_market_regime", "warning", "10d",
            f"Stock forecast is Bullish while KSE-100 HMM regime is {m_regime}, indicating broad market headwind.",
            {"kse100_regime": m_regime, "5d_bias": b5, "10d_bias": b10, "20d_bias": b20},
            "hmm_regime_engine",
        )
    elif m_bull and (b5 == "bearish" or b10 == "bearish"):
        _add(
            "regime_bullish_vs_bearish_forecast", "D", "forecast_vs_market_regime", "caution", "10d",
            f"Stock forecast is Bearish despite KSE-100 HMM regime being {m_regime}, indicating idiosyncratic weakness.",
            {"kse100_regime": m_regime, "5d_bias": b5, "10d_bias": b10},
            "hmm_regime_engine",
        )

    # --- Category E: Bidirectional Cross-Horizon Disagreement (5D vs 10D vs 20D) ---
    pairs = [("5d", b5, ev5, "10d", b10, ev10), ("5d", b5, ev5, "20d", b20, ev20), ("10d", b10, ev10, "20d", b20, ev20)]
    for h1, d1, e1, h2, d2, e2 in pairs:
        if d1 in ("bullish", "bearish") and d2 in ("bullish", "bearish") and d1 != d2:
            _add(
                f"horizon_conflict_{h1}_vs_{h2}", "E", "cross_horizon_disagreement", "warning", f"{h1}_vs_{h2}",
                f"Cross-horizon divergence: {h1.upper()} is {d1.title()} ({e1.get('predicted_label')}) while {h2.upper()} is {d2.title()} ({e2.get('predicted_label')}).",
                {h1: e1, h2: e2},
                "forecasting_models",
            )

    # --- Category F: Forecast Conviction vs Investment Risk / Liquidity ---
    r_metrics = risk.get("metrics") or {}
    risk_cls = str(risk.get("risk_classification") or "")
    risk_score = risk.get("heuristic_risk_score") if risk.get("heuristic_risk_score") is not None else risk.get("risk_score")
    zv_pct = r_metrics.get("zero_volume_ratio_60d_pct")
    zv_ratio = (float(zv_pct) / 100.0) if zv_pct is not None else float(risk.get("zero_volume_ratio_60d") or 0.0)
    med_turn = r_metrics.get("median_turnover_20d_pkr") if r_metrics.get("median_turnover_20d_pkr") is not None else risk.get("median_turnover_20d_pkr")
    liq_flag = bool(zv_ratio >= 0.20)
    max_bull_conf = max([c for b, c in ((b5, c5), (b10, c10), (b20, c20)) if b == "bullish"], default=0.0)
    if max_bull_conf >= 0.55 and (risk_cls in ("Elevated", "High") or (risk_score is not None and float(risk_score) >= 60.0)):
        _add(
            "risk_high_vs_bullish_conviction", "F", "confidence_vs_risk", "warning", "all",
            f"Bullish forecast conviction ({max_bull_conf*100:.1f}%) is paired with {risk_cls or 'Elevated'} investment risk (score {risk_score}).",
            {"max_bullish_confidence": round(max_bull_conf, 4), "risk_classification": risk_cls, "risk_score": risk_score},
            "risk_engine",
        )
    if liq_flag and (b5 == "bullish" or b10 == "bullish" or b20 == "bullish"):
        _add(
            "liquidity_thin_vs_bullish_forecast", "F", "confidence_vs_liquidity", "high", "all",
            f"Thin liquidity (60D zero-volume ratio {zv_ratio*100:.1f}%) impairs execution of bullish signals.",
            {"zero_volume_ratio_60d_pct": round(zv_ratio * 100.0, 2), "median_turnover_20d_pkr": med_turn},
            "risk_engine",
        )

    sev_counts = {
        "high": sum(1 for c in conflicts if c["severity"] == "high"),
        "warning": sum(1 for c in conflicts if c["severity"] == "warning"),
        "caution": sum(1 for c in conflicts if c["severity"] == "caution"),
        "info": sum(1 for c in conflicts if c["severity"] == "info"),
    }

    return {
        "ticker": ticker.upper(),
        "as_of_date": ts,
        "conflicts": conflicts,
        "total_count": len(conflicts),
        "severity_counts": sev_counts,
        "data_availability": {
            "technical": "available" if tech else "missing",
            "fundamental": fund_avail,
            "news_sentiment": "available" if has_news else "missing",
            "hmm_regime": "available" if reg else "missing",
            "risk_assessment": "available" if (risk and risk.get("status") != "insufficient_data" and not risk.get("insufficient_history")) else "partial",
        },
    }
