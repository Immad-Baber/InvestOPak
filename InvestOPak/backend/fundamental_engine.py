"""InvestOPak Fundamental Analysis Engine.

Provides point-in-time financial ratio calculations (P/E, P/B, ROE, ROA,
Net Margin, D/E, YoY growths) with strict publication timestamp gating,
sector-aware solvency modeling for commercial banks and financial institutions,
loss-making enterprise valuation corrections, and an independent transparent
0-100 Fundamental Score with complete factor explainability.
"""
from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .fundamental_data import get_point_in_time_statements

logger = logging.getLogger("investopak.fundamental")

_SECTORS_CACHE: Optional[Dict[str, str]] = None


def get_stock_sector(symbol: str) -> str:
    """Retrieve official PSX sector for a stock."""
    global _SECTORS_CACHE
    sym = symbol.strip().upper()
    if _SECTORS_CACHE is None:
        sectors_file = Path(__file__).resolve().parent / "data" / "stock_sectors.json"
        if sectors_file.exists():
            try:
                with open(sectors_file, "r", encoding="utf-8") as f:
                    _SECTORS_CACHE = json.load(f)
            except Exception:
                _SECTORS_CACHE = {}
        else:
            _SECTORS_CACHE = {}

    sec = _SECTORS_CACHE.get(sym)
    if sec:
        return sec

    # Fallback: check PostgreSQL market.stocks table if available
    from backend.db.database import engine, is_postgres_available
    if is_postgres_available() and engine is not None:
        try:
            from sqlalchemy import text
            with engine.connect() as conn:
                row = conn.execute(text("SELECT sector FROM market.stocks WHERE symbol = :sym LIMIT 1"), {"sym": sym}).first()
                if row and row[0]:
                    _SECTORS_CACHE[sym] = str(row[0])
                    return str(row[0])
        except Exception:
            pass

    return "Equities"


def calculate_fundamental_ratios(
    symbol: str,
    as_of_date: Any,
    current_price: Optional[float] = None,
    allow_synthetic: bool = False
) -> Dict[str, Any]:
    """Calculate point-in-time fundamental financial ratios.
    
    Guarantees that only financial reports published strictly on or before
    as_of_date are evaluated, preventing look-ahead bias.
    """
    sym = symbol.strip().upper()
    sector = get_stock_sector(sym)
    stmts = get_point_in_time_statements(sym, as_of_date, allow_synthetic=allow_synthetic)

    if not stmts:
        return {
            "symbol": sym,
            "sector": sector,
            "as_of_date": str(as_of_date),
            "available_statements_count": 0,
            "is_synthetic": False,
            "data_origin": "missing",
            "ratios": {},
            "status": "No published financial statements found as of target date."
        }

    # Latest available statement as of date
    latest = stmts[-1]
    is_synthetic = any(s.get("is_synthetic", False) for s in stmts)
    data_origin = latest.get("data_origin", "benchmark_curated")
    
    # Calculate TTM (Trailing Twelve Months) figures by summing the last up to 4 quarters
    recent_4 = stmts[-4:] if len(stmts) >= 4 else stmts
    scale = 4.0 / len(recent_4)  # Annualization multiplier if fewer than 4 quarters
    ttm_is_partial = len(stmts) < 4

    ttm_rev = sum(s["revenue"] for s in recent_4) * scale
    ttm_ni = sum(s["net_income"] for s in recent_4) * scale
    ttm_ocf = sum(s["operating_cash_flow"] for s in recent_4) * scale
    ttm_eps = sum(s["eps"] for s in recent_4) * scale

    assets = float(latest.get("total_assets") or 0.0)
    if "total_liabilities" in latest:
        liabilities = float(latest["total_liabilities"])
        equity = float(latest.get("total_equity", assets - liabilities))
    elif "total_equity" in latest:
        equity = float(latest["total_equity"])
        liabilities = float(latest.get("total_liabilities", max(0.0, assets - equity)))
    else:
        liabilities = float(latest.get("total_liabilities", 0.0))
        equity = assets - liabilities
    is_equity_negative = equity <= 0

    # Earnings status classification
    if ttm_eps > 0 and ttm_ni > 0:
        earnings_status = "profitable"
    elif ttm_eps < 0 or ttm_ni < 0:
        earnings_status = "loss_making"
    else:
        earnings_status = "zero_earnings"

    raw = latest.get("raw_data") or {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raw = {}

    shares_m = float(raw.get("shares_outstanding_m") or (abs(ttm_ni) / abs(ttm_eps) if ttm_eps != 0 else 1000.0))
    shares_m = max(1.0, shares_m)

    # Book Value per Share (PKR)
    bvps = (equity * 1_000_000) / (shares_m * 1_000_000) if not is_equity_negative else 0.0

    # Profitability Ratios
    roe = (ttm_ni / equity) * 100.0 if (equity > 0 and not is_equity_negative) else 0.0
    roa = (ttm_ni / assets) * 100.0 if assets > 0 else 0.0
    net_margin = (ttm_ni / ttm_rev) * 100.0 if ttm_rev > 0 else 0.0

    # Solvency & Leverage Ratios
    debt_to_equity = (liabilities / equity) if (equity > 0 and not is_equity_negative) else 999.0
    financial_leverage = (assets / equity) if (equity > 0 and not is_equity_negative) else 999.0
    equity_ratio_pct = (equity / assets) * 100.0 if assets > 0 else 0.0  # Key banking capital adequacy metric
    ocf_to_ni = (ttm_ocf / ttm_ni) if ttm_ni > 0 else 0.0

    # Check for stale filings (> 365 days from as_of_date)
    pub_str = str(latest["published_at"])
    try:
        pub_dt = datetime.datetime.fromisoformat(pub_str)
        if isinstance(as_of_date, str):
            as_of_dt = datetime.datetime.fromisoformat(f"{as_of_date[:10]}T09:15:00+05:00")
        elif isinstance(as_of_date, datetime.datetime):
            as_of_dt = as_of_date
        else:
            as_of_dt = datetime.datetime.fromisoformat(f"{str(as_of_date)[:10]}T09:15:00+05:00")
        days_since_filing = max(0, (as_of_dt.date() - pub_dt.date()).days)
    except Exception:
        days_since_filing = 0
    is_stale = days_since_filing > 365

    # Valuation Ratios (require valid current market price)
    pe_ratio = None
    pb_ratio = None
    ps_ratio = None

    if current_price is not None and current_price > 0:
        if ttm_eps > 0:
            pe_ratio = round(current_price / ttm_eps, 2)
        if bvps > 0 and not is_equity_negative:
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
        prior = stmts[-5]
        if prior["revenue"] > 0:
            yoy_revenue_growth = round(((latest["revenue"] - prior["revenue"]) / prior["revenue"]) * 100.0, 2)
        if prior["net_income"] > 0:
            yoy_net_income_growth = round(((latest["net_income"] - prior["net_income"]) / prior["net_income"]) * 100.0, 2)

    return {
        "symbol": sym,
        "sector": sector,
        "as_of_date": str(as_of_date),
        "latest_period_end": latest["period_end"],
        "latest_published_at": latest["published_at"],
        "days_since_filing": days_since_filing,
        "is_stale": is_stale,
        "available_statements_count": len(stmts),
        "ttm_is_partial": ttm_is_partial,
        "is_synthetic": is_synthetic,
        "data_origin": data_origin,
        "earnings_status": earnings_status,
        "is_equity_negative": is_equity_negative,
        "current_price": current_price,
        "ratios": {
            "is_equity_negative": is_equity_negative,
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
            "equity_ratio_pct": round(equity_ratio_pct, 2),
            "financial_leverage": round(financial_leverage, 2),
            "ocf_to_ni_ratio": round(ocf_to_ni, 2),
            "yoy_revenue_growth_pct": yoy_revenue_growth,
            "yoy_net_income_growth_pct": yoy_net_income_growth
        }
    }


def compute_fundamental_score(
    symbol: str,
    as_of_date: Any,
    current_price: Optional[float] = None,
    allow_synthetic: bool = False
) -> Dict[str, Any]:
    """Compute an independent 0-100 Fundamental Score with sector-aware and risk-adjusted explainability.
    
    Subscore Breakdown:
      1. Profitability Subscore: Max 30 points (ROE, ROA, Net Margin)
      2. Valuation Subscore:     Max 25 points (P/E, P/B, P/S)
      3. Solvency/Health Subscore:Max 25 points (Sector-aware: Capital Adequacy for banks, D/E for corporates)
      4. Growth Subscore:        Max 20 points (YoY Revenue, YoY Net Income)
    """
    res = calculate_fundamental_ratios(symbol, as_of_date, current_price, allow_synthetic=allow_synthetic)
    r = res.get("ratios", {})

    if not r:
        return {
            "symbol": symbol,
            "sector": res.get("sector", "Equities"),
            "as_of_date": str(as_of_date),
            "total_score": None,
            "rating": "Unrated (Missing Financial Data)",
            "subscores": {"profitability": 0.0, "valuation": 0.0, "solvency": 0.0, "growth": 0.0},
            "is_synthetic": False,
            "data_origin": "missing",
            "signals": ["No published financial statements available on or before prediction timestamp."],
            "summary": "Fundamental analysis unavailable: no point-in-time financial statements found."
        }

    signals: List[str] = []
    sector = res.get("sector", "Equities")
    is_bank = "Bank" in sector or "Financial" in sector
    is_equity_negative = res.get("is_equity_negative", False)
    earnings_status = res.get("earnings_status", "profitable")
    is_stale = res.get("is_stale", False)
    ttm_is_partial = res.get("ttm_is_partial", False)

    if res.get("is_synthetic"):
        signals.append("NOTICE: Fundamental metrics derived from synthetic benchmark modeling.")
    if ttm_is_partial:
        signals.append(f"Caution: TTM figures annualized from {res.get('available_statements_count')} available quarter(s).")

    # --- 1. Profitability Subscore (Max 30) ---
    prof_score = 0.0
    roe = r.get("roe_pct", 0.0)
    roa = r.get("roa_pct", 0.0)
    margin = r.get("net_margin_pct", 0.0)

    if earnings_status == "loss_making":
        prof_score = 0.0
        signals.append("Loss-making enterprise: Net income is negative (Profitability scored 0.0/30)")
    else:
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
            signals.append(f"Subdued or marginal ROE ({roe:.1f}%)")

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
    ttm_eps = r.get("ttm_eps", 0.0)

    # P/E Ratio (13 pts) - Fixed: negative/loss-making companies receive 0 points
    if current_price is None or current_price <= 0:
        val_score += 6.5  # Neutral default ONLY when market price is not provided
        signals.append("Market price quote unavailable for P/E valuation (neutral default applied)")
    elif earnings_status == "loss_making":
        val_score += 0.0
        signals.append(f"Unprofitable company (Negative TTM EPS: {ttm_eps:.2f}) - Zero P/E valuation points awarded")
    elif earnings_status == "zero_earnings":
        val_score += 0.0
        signals.append("Zero TTM EPS - Zero P/E valuation points awarded")
    elif pe is not None and pe > 0:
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
        else:  # 0 < pe < 4.0
            val_score += 6.0
            signals.append(f"Extremely low P/E multiple ({pe:.1f}x) - potential value trap/cyclical peak caution")

    # P/B Ratio (12 pts)
    if is_equity_negative:
        val_score += 0.0
        signals.append("Negative book equity (balance sheet insolvency risk) - Zero P/B points awarded")
    elif current_price is None or current_price <= 0:
        val_score += 6.0
    elif pb is not None and pb > 0:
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

    val_score = min(25.0, val_score)

    # --- 3. Solvency & Balance Sheet Health (Max 25) - Sector-Aware ---
    solv_score = 0.0
    de = r.get("debt_to_equity", 1.0)
    equity_ratio = r.get("equity_ratio_pct", 10.0)
    ocf_ratio = r.get("ocf_to_ni_ratio", 1.0)
    ttm_ni = r.get("ttm_net_income_m", 0.0)

    if is_equity_negative:
        solv_score = 0.0
        signals.append("CRITICAL: Balance sheet insolvency (Total liabilities exceed total assets)")
    elif is_bank:
        # Commercial Banks & Financial Institutions: Solvency evaluated by Capital Adequacy / Equity-to-Assets
        if equity_ratio >= 8.0:
            solv_score += 15.0
            signals.append(f"Strong bank capital adequacy: Equity/Assets={equity_ratio:.1f}% (above SBP prudential benchmarks)")
        elif equity_ratio >= 6.0:
            solv_score += 11.0
            signals.append(f"Adequate bank capital cushion: Equity/Assets={equity_ratio:.1f}%")
        elif equity_ratio >= 4.0:
            solv_score += 6.0
            signals.append(f"Marginal bank capital ratio: Equity/Assets={equity_ratio:.1f}%")
        else:
            solv_score += 2.0
            signals.append(f"Under-capitalized bank: Equity/Assets={equity_ratio:.1f}% (solvency risk)")

        # Earnings stability backing deposits
        if ttm_ni > 0:
            solv_score += 10.0
            signals.append("Positive net interest earnings robustly support debt & deposit obligations")
        else:
            signals.append("Bank reporting net loss: high capital impairment risk")
    else:
        # Standard Corporate Non-Financial Equities: Evaluated by Debt-to-Equity & OCF coverage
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
    if earnings_status == "loss_making":
        growth_score += 0.0
        signals.append("Earnings growth unrewarded due to ongoing operating net losses")
    else:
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

    # Stale Filing Delinquency Penalty (-10 pts)
    stale_penalty = 0.0
    if is_stale:
        stale_penalty = 10.0
        signals.append(f"PENALTY: Delinquent financial filings ({res.get('days_since_filing')} days since last report; >365 days): -10 pts")

    raw_total = prof_score + val_score + solv_score + growth_score - stale_penalty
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
        "sector": sector,
        "as_of_date": str(as_of_date),
        "latest_period_end": res.get("latest_period_end"),
        "latest_published_at": res.get("latest_published_at"),
        "days_since_filing": res.get("days_since_filing"),
        "is_stale": is_stale,
        "is_synthetic": res.get("is_synthetic", False),
        "data_origin": res.get("data_origin", "missing"),
        "total_score": final_score,
        "rating": rating,
        "subscores": {
            "profitability": round(prof_score, 1),
            "valuation": round(val_score, 1),
            "solvency": round(solv_score, 1),
            "growth": round(growth_score, 1),
            "stale_penalty": round(stale_penalty, 1)
        },
        "key_ratios": r,
        "signals": signals,
        "summary": summary
    }


CANONICAL_FUNDAMENTAL_MODEL_FEATURES: List[str] = [
    "fund_pe_ratio",
    "fund_earnings_yield_pct",
    "fund_roe_v2",
    "fund_roa_v2",
    "fund_net_profit_margin_v2",
    "fund_operating_margin_v2",
    "fund_gross_margin_v2",
    "fund_is_loss_making",
    "is_financial_sector",
    "fund_debt_to_equity_v2",
    "fund_debt_to_assets_v2",
    "fund_equity_ratio_v2",
    "fund_ocf_to_net_income_v2",
    "fund_ocf_to_liabilities_v2",
    "fund_fcf_to_revenue_v2",
    "fund_revenue_growth_yoy",
    "fund_earnings_growth_yoy",
]


def build_fundamental_model_features(
    symbol: str,
    as_of_date: Any,
    current_price: Optional[float] = None,
    allow_synthetic: bool = False,
) -> pd.DataFrame:
    """Build a 1-row DataFrame matching the exact 17-feature schema of fundamental_only_v1 (F4).

    Guarantees identical feature names and units (decimal ratios vs percentage earnings yield)
    between offline training (`track_b_fundamental_panel.parquet`) and live backend serving.
    Missing ratios are kept as NaN for native handling by HistGradientBoostingClassifier.
    """
    res = calculate_fundamental_ratios(symbol, as_of_date, current_price=current_price, allow_synthetic=allow_synthetic)
    r = res.get("ratios") or {}
    sector_str = str(res.get("sector") or "").lower()
    is_fin = 1.0 if any(k in sector_str for k in ("bank", "insurance", "leasing", "modaraba", "investment", "mutual fund")) else 0.0

    if not r:
        row = {c: np.nan for c in CANONICAL_FUNDAMENTAL_MODEL_FEATURES}
        row["is_financial_sector"] = is_fin
        return pd.DataFrame([row], columns=CANONICAL_FUNDAMENTAL_MODEL_FEATURES)

    stmts = get_point_in_time_statements(symbol, as_of_date, allow_synthetic=allow_synthetic)
    latest = stmts[-1] if stmts else {}
    liab = float(latest.get("total_liabilities") or 0.0)
    ttm_ocf = sum(float(s.get("operating_cash_flow") or 0.0) for s in (stmts[-4:] if len(stmts) >= 4 else stmts)) * (4.0 / max(1, min(4, len(stmts)))) if stmts else np.nan
    ttm_eps = r.get("ttm_eps")
    is_eq_neg = bool(res.get("is_equity_negative", False))
    has_yoy = len(stmts) >= 5

    pe = float(r["pe_ratio"]) if r.get("pe_ratio") is not None else np.nan
    ey = (float(ttm_eps) / float(current_price)) * 100.0 if (current_price is not None and current_price > 0 and ttm_eps is not None) else np.nan
    eq_ratio = float(r["equity_ratio_pct"]) / 100.0 if r.get("equity_ratio_pct") is not None else np.nan
    dte_raw = r.get("debt_to_equity")
    dte = float(dte_raw) if (dte_raw is not None and not is_eq_neg and float(dte_raw) < 999.0) else np.nan

    row = {
        "fund_pe_ratio": pe,
        "fund_earnings_yield_pct": ey,
        "fund_roe_v2": (float(r["roe_pct"]) / 100.0) if (r.get("roe_pct") is not None and not is_eq_neg) else np.nan,
        "fund_roa_v2": (float(r["roa_pct"]) / 100.0) if r.get("roa_pct") is not None else np.nan,
        "fund_net_profit_margin_v2": (float(r["net_margin_pct"]) / 100.0) if r.get("net_margin_pct") is not None else np.nan,
        "fund_operating_margin_v2": np.nan,
        "fund_gross_margin_v2": np.nan,
        "fund_is_loss_making": 1.0 if res.get("earnings_status") == "loss_making" else 0.0,
        "is_financial_sector": is_fin,
        "fund_debt_to_equity_v2": dte,
        "fund_debt_to_assets_v2": (1.0 - eq_ratio) if np.isfinite(eq_ratio) else np.nan,
        "fund_equity_ratio_v2": eq_ratio,
        "fund_ocf_to_net_income_v2": float(r["ocf_to_ni_ratio"]) if r.get("ocf_to_ni_ratio") is not None else np.nan,
        "fund_ocf_to_liabilities_v2": (float(ttm_ocf) / liab) if (liab > 0 and np.isfinite(ttm_ocf)) else np.nan,
        "fund_fcf_to_revenue_v2": np.nan,
        "fund_revenue_growth_yoy": (float(r["yoy_revenue_growth_pct"]) / 100.0) if (has_yoy and r.get("yoy_revenue_growth_pct") is not None) else np.nan,
        "fund_earnings_growth_yoy": (float(r["yoy_net_income_growth_pct"]) / 100.0) if (has_yoy and r.get("yoy_net_income_growth_pct") is not None) else np.nan,
    }
    return pd.DataFrame([row], columns=CANONICAL_FUNDAMENTAL_MODEL_FEATURES).astype(np.float32)
