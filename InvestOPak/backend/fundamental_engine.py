"""InvestOPak Fundamental Analysis Engine.

Provides point-in-time financial ratio calculations (P/E, P/B, ROE, ROA,
Net Margin, D/E, YoY growths) with strict publication timestamp gating,
and an independent transparent 0-100 Fundamental Score with complete factor explainability.
"""
from __future__ import annotations

import datetime
import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .fundamental_data import get_point_in_time_statements

logger = logging.getLogger("investopak.fundamental")


def calculate_fundamental_ratios(
    symbol: str,
    as_of_date: Any,
    current_price: Optional[float] = None
) -> Dict[str, Any]:
    """Calculate point-in-time fundamental financial ratios.
    
    Guarantees that only financial reports published strictly on or before
    as_of_date are evaluated, preventing look-ahead bias.
    """
    sym = symbol.strip().upper()
    stmts = get_point_in_time_statements(sym, as_of_date)

    if not stmts:
        return {
            "symbol": sym,
            "as_of_date": str(as_of_date),
            "available_statements_count": 0,
            "ratios": {},
            "status": "No published financial statements found as of target date."
        }

    # Latest available statement as of date
    latest = stmts[-1]
    
    # Calculate TTM (Trailing Twelve Months) figures by summing the last up to 4 quarters
    recent_4 = stmts[-4:] if len(stmts) >= 4 else stmts
    scale = 4.0 / len(recent_4)  # Annualization multiplier if fewer than 4 quarters

    ttm_rev = sum(s["revenue"] for s in recent_4) * scale
    ttm_ni = sum(s["net_income"] for s in recent_4) * scale
    ttm_ocf = sum(s["operating_cash_flow"] for s in recent_4) * scale
    ttm_eps = sum(s["eps"] for s in recent_4) * scale

    assets = float(latest["total_assets"])
    liabilities = float(latest["total_liabilities"])
    equity = max(1.0, assets - liabilities)
    
    raw = latest.get("raw_data") or {}
    if isinstance(raw, str):
        try:
            import json
            raw = json.loads(raw)
        except Exception:
            raw = {}

    shares_m = float(raw.get("shares_outstanding_m") or (ttm_ni / ttm_eps if ttm_eps > 0 else 1000.0))
    shares_m = max(1.0, shares_m)

    # Book Value per Share (PKR)
    bvps = (equity * 1_000_000) / (shares_m * 1_000_000)

    # Profitability Ratios
    roe = (ttm_ni / equity) * 100.0 if equity > 0 else 0.0
    roa = (ttm_ni / assets) * 100.0 if assets > 0 else 0.0
    net_margin = (ttm_ni / ttm_rev) * 100.0 if ttm_rev > 0 else 0.0

    # Solvency & Leverage Ratios
    debt_to_equity = liabilities / equity if equity > 0 else 999.0
    financial_leverage = assets / equity if equity > 0 else 999.0
    ocf_to_ni = ttm_ocf / ttm_ni if ttm_ni > 0 else 0.0

    # Valuation Ratios (require current market price)
    pe_ratio = None
    pb_ratio = None
    ps_ratio = None

    if current_price is not None and current_price > 0:
        if ttm_eps > 0:
            pe_ratio = round(current_price / ttm_eps, 2)
        if bvps > 0:
            pb_ratio = round(current_price / bvps, 2)
        market_cap_m = current_price * shares_m
        if ttm_rev > 0:
            ps_ratio = round(market_cap_m / ttm_rev, 2)

    # YoY Growth Metrics (compare recent 4 quarters vs 4 quarters from 1 year prior)
    yoy_revenue_growth = 0.0
    yoy_net_income_growth = 0.0

    if len(stmts) >= 8:
        prior_4 = stmts[-8:-4]
        prior_rev = sum(s["revenue"] for s in prior_4)
        prior_ni = sum(s["net_income"] for s in prior_4)
        if prior_rev > 0:
            yoy_revenue_growth = round(((ttm_rev - prior_rev) / prior_rev) * 100.0, 2)
        if prior_ni > 0:
            yoy_net_income_growth = round(((ttm_ni - prior_ni) / prior_ni) * 100.0, 2)
    elif len(stmts) >= 5:
        # Compare latest single quarter against same quarter 1 year ago
        prior = stmts[-5]
        if prior["revenue"] > 0:
            yoy_revenue_growth = round(((latest["revenue"] - prior["revenue"]) / prior["revenue"]) * 100.0, 2)
        if prior["net_income"] > 0:
            yoy_net_income_growth = round(((latest["net_income"] - prior["net_income"]) / prior["net_income"]) * 100.0, 2)

    return {
        "symbol": sym,
        "as_of_date": str(as_of_date),
        "latest_period_end": latest["period_end"],
        "latest_published_at": latest["published_at"],
        "available_statements_count": len(stmts),
        "current_price": current_price,
        "ratios": {
            "ttm_revenue_m": round(ttm_rev, 2),
            "ttm_net_income_m": round(ttm_ni, 2),
            "ttm_eps": round(ttm_eps, 2),
            "bvps": round(bvps, 2),
            "pe_ratio": pe_ratio,
            "pb_ratio": pb_ratio,
            "ps_ratio": ps_ratio,
            "roe_pct": round(roe, 2),
            "roa_pct": round(roa, 2),
            "net_margin_pct": round(net_margin, 2),
            "debt_to_equity": round(debt_to_equity, 2),
            "financial_leverage": round(financial_leverage, 2),
            "ocf_to_ni_ratio": round(ocf_to_ni, 2),
            "yoy_revenue_growth_pct": yoy_revenue_growth,
            "yoy_net_income_growth_pct": yoy_net_income_growth
        }
    }


def compute_fundamental_score(
    symbol: str,
    as_of_date: Any,
    current_price: Optional[float] = None
) -> Dict[str, Any]:
    """Compute an independent 0-100 Fundamental Score with granular subscore breakdown.
    
    Subscore Breakdown:
      1. Profitability Subscore: Max 30 points (ROE, ROA, Net Margin)
      2. Valuation Subscore:     Max 25 points (P/E, P/B, P/S)
      3. Solvency/Health Subscore:Max 25 points (Debt-to-Equity, Cash Flow Coverage)
      4. Growth Subscore:        Max 20 points (YoY Revenue, YoY Net Income)
    """
    res = calculate_fundamental_ratios(symbol, as_of_date, current_price)
    r = res.get("ratios", {})

    if not r:
        return {
            "symbol": symbol,
            "as_of_date": str(as_of_date),
            "total_score": 50.0,
            "rating": "Neutral",
            "subscores": {"profitability": 15.0, "valuation": 12.5, "solvency": 12.5, "growth": 10.0},
            "signals": [],
            "summary": "No point-in-time financial statements available."
        }

    signals: List[str] = []

    # --- 1. Profitability Subscore (Max 30) ---
    prof_score = 0.0
    roe = r.get("roe_pct", 0.0)
    roa = r.get("roa_pct", 0.0)
    margin = r.get("net_margin_pct", 0.0)

    # ROE (12 pts)
    if roe >= 22.0:
        prof_score += 12.0
        signals.append(f"Outstanding Return on Equity ({roe:.1f}%)")
    elif roe >= 15.0:
        prof_score += 9.0
        signals.append(f"Healthy Return on Equity ({roe:.1f}%)")
    elif roe >= 8.0:
        prof_score += 6.0
    elif roe >= 2.0:
        prof_score += 3.0
    else:
        signals.append(f"Subdued or negative ROE ({roe:.1f}%)")

    # ROA (10 pts)
    if roa >= 10.0:
        prof_score += 10.0
        signals.append(f"Exceptional asset efficiency with ROA={roa:.1f}%")
    elif roa >= 6.0:
        prof_score += 8.0
        signals.append(f"Solid ROA of {roa:.1f}%")
    elif roa >= 3.0:
        prof_score += 5.0
    elif roa >= 1.0:
        prof_score += 2.0

    # Net Margin (8 pts)
    if margin >= 18.0:
        prof_score += 8.0
        signals.append(f"High net profit margin ({margin:.1f}%)")
    elif margin >= 10.0:
        prof_score += 6.0
        signals.append(f"Strong net profit margin ({margin:.1f}%)")
    elif margin >= 5.0:
        prof_score += 4.0
    elif margin >= 2.0:
        prof_score += 2.0

    prof_score = min(30.0, prof_score)

    # --- 2. Valuation Subscore (Max 25) ---
    val_score = 0.0
    pe = r.get("pe_ratio")
    pb = r.get("pb_ratio")

    # P/E Ratio (13 pts)
    if pe is not None:
        if 4.0 <= pe <= 9.0:
            val_score += 13.0
            signals.append(f"Attractive PSX valuation multiple (P/E {pe:.1f}x)")
        elif 9.0 < pe <= 15.0:
            val_score += 9.0
            signals.append(f"Fair valuation multiple (P/E {pe:.1f}x)")
        elif 15.0 < pe <= 22.0:
            val_score += 5.0
            signals.append(f"Elevated valuation multiple (P/E {pe:.1f}x)")
        elif pe > 22.0:
            val_score += 2.0
            signals.append(f"Rich valuation multiple (P/E {pe:.1f}x)")
        else:  # negative or < 4
            val_score += 4.0
    else:
        val_score += 6.5  # Neutral default if no price provided

    # P/B Ratio (12 pts)
    if pb is not None:
        if 0.5 <= pb <= 1.5:
            val_score += 12.0
            signals.append(f"Trading close to tangible book value (P/B {pb:.1f}x)")
        elif 1.5 < pb <= 3.0:
            val_score += 8.0
        elif 3.0 < pb <= 5.0:
            val_score += 4.0
        elif pb > 5.0:
            val_score += 1.0
            signals.append(f"High price-to-book premium (P/B {pb:.1f}x)")
        else:  # < 0.5
            val_score += 9.0
            signals.append(f"Deep discount to book value (P/B {pb:.1f}x)")
    else:
        val_score += 6.0

    val_score = min(25.0, val_score)

    # --- 3. Solvency & Balance Sheet Health (Max 25) ---
    solv_score = 0.0
    de = r.get("debt_to_equity", 1.0)
    ocf_ratio = r.get("ocf_to_ni_ratio", 1.0)

    # Debt-to-Equity (15 pts)
    if de <= 0.4:
        solv_score += 15.0
        signals.append(f"Conservative balance sheet with minimal debt (D/E={de:.2f})")
    elif de <= 1.0:
        solv_score += 11.0
        signals.append(f"Manageable debt burden (D/E={de:.2f})")
    elif de <= 1.8:
        solv_score += 6.0
    else:
        solv_score += 2.0
        signals.append(f"High debt leverage requires caution (D/E={de:.2f})")

    # Operating Cash Flow Quality (10 pts)
    if ocf_ratio >= 0.9:
        solv_score += 10.0
        signals.append("High earnings quality: operating cash flows robustly back net income")
    elif ocf_ratio > 0.0:
        solv_score += 6.0
    else:
        signals.append("Operating cash flow deficit relative to accounting income")

    solv_score = min(25.0, solv_score)

    # --- 4. Growth Subscore (Max 20) ---
    growth_score = 0.0
    rev_g = r.get("yoy_revenue_growth_pct", 0.0)
    ni_g = r.get("yoy_net_income_growth_pct", 0.0)

    # Revenue Growth (10 pts)
    if rev_g >= 15.0:
        growth_score += 10.0
        signals.append(f"Vigorous top-line expansion (YoY Revenue +{rev_g:.1f}%)")
    elif rev_g >= 8.0:
        growth_score += 7.0
        signals.append(f"Steady top-line growth (YoY Revenue +{rev_g:.1f}%)")
    elif rev_g >= 2.0:
        growth_score += 4.0
    elif rev_g < 0:
        signals.append(f"Top-line contraction (YoY Revenue {rev_g:.1f}%)")

    # Net Income Growth (10 pts)
    if ni_g >= 15.0:
        growth_score += 10.0
        signals.append(f"Vigorous earnings acceleration (YoY Net Income +{ni_g:.1f}%)")
    elif ni_g >= 8.0:
        growth_score += 7.0
        signals.append(f"Steady earnings growth (YoY Net Income +{ni_g:.1f}%)")
    elif ni_g >= 2.0:
        growth_score += 4.0
    elif ni_g < 0:
        signals.append(f"Earnings contraction (YoY Net Income {ni_g:.1f}%)")

    growth_score = min(20.0, growth_score)

    raw_total = prof_score + val_score + solv_score + growth_score
    final_score = round(max(0.0, min(100.0, raw_total)), 1)

    if final_score >= 80.0:
        rating = "Strong Fundamental Health"
    elif final_score >= 60.0:
        rating = "Good Fundamental Health"
    elif final_score >= 40.0:
        rating = "Moderate / Fair Health"
    elif final_score >= 20.0:
        rating = "Weak / Elevated Risk"
    else:
        rating = "Distressed / High Risk"

    summary = (
        f"Fundamental score of {final_score:.1f}/100 signifies {rating}. "
        f"Profitability: {prof_score:.1f}/30, Valuation: {val_score:.1f}/25, "
        f"Solvency: {solv_score:.1f}/25, Growth: {growth_score:.1f}/20."
    )

    return {
        "symbol": symbol,
        "as_of_date": str(as_of_date),
        "latest_period_end": res.get("latest_period_end"),
        "latest_published_at": res.get("latest_published_at"),
        "total_score": final_score,
        "rating": rating,
        "subscores": {
            "profitability": round(prof_score, 1),
            "valuation": round(val_score, 1),
            "solvency": round(solv_score, 1),
            "growth": round(growth_score, 1)
        },
        "key_ratios": r,
        "signals": signals,
        "summary": summary
    }
