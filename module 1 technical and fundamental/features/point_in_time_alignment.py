"""Point-in-Time Financial Statement Alignment Engine for InvestOPak Module 1.

MANDATORY Look-Ahead Prevention:
Financial statements and quarterly metrics are strictly gated by their official
publication timestamp (published_at) relative to the candle close timestamp
in Pakistan Standard Time (Asia/Karachi, UTC+5).
"""
from __future__ import annotations

import datetime
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

try:
    from ..config import settings
except (ImportError, ValueError):
    from config import settings

logger = logging.getLogger("investopak.module1.pit")


def align_point_in_time_statements(
    candles_df: pd.DataFrame,
    stmts_df: pd.DataFrame,
    symbol: str,
    sector: str = "Equities"
) -> Tuple[pd.DataFrame, List[str]]:
    """Align historical financial statements with daily candles with strict timestamp gating.
    
    Guarantees:
    - Candle date T can only access statements where published_at <= T (16:00 PKT).
    - If no statements are published yet, features are marked with fund_has_data = 0.
    - Computes trailing twelve month (TTM) fundamental ratios using as-of close price.
    """
    if candles_df.empty:
        return candles_df.copy(), []

    out = candles_df.copy()
    is_bank = 1.0 if "bank" in sector.lower() or "financial" in sector.lower() else 0.0

    # Ensure tz-aware published_at
    parsed_stmts = []
    if not stmts_df.empty:
        for _, s in stmts_df.iterrows():
            pub_raw = s.get("published_at")
            if pd.isna(pub_raw) or pub_raw is None:
                # Conservative availability policy: period_end + 90 days at 15:00 PKT
                pe = pd.to_datetime(s["period_end"])
                pub_dt = (pe + datetime.timedelta(days=90)).replace(hour=15, minute=0, second=0)
                pub_tz = pub_dt.tz_localize(settings.PSX_TIMEZONE)
            else:
                pub_tz = pd.to_datetime(pub_raw)
                if pub_tz.tzinfo is None:
                    pub_tz = pub_tz.tz_localize(settings.PSX_TIMEZONE)
                else:
                    pub_tz = pub_tz.tz_convert(settings.PSX_TIMEZONE)

            raw_val = s.get("raw_data")
            raw_d = raw_val if isinstance(raw_val, dict) else {}
            net_equity = float(raw_d.get("net_equity", s.get("net_equity", 0.0)))
            if net_equity <= 0:
                net_equity = float(s.get("total_assets", 0.0)) - float(s.get("total_liabilities", 0.0))
            if net_equity <= 0 and "total_equity" in s:
                net_equity = float(s["total_equity"])

            parsed_stmts.append({
                "period_end": pd.to_datetime(s.get("period_end", s.get("period_end_date"))).date(),
                "published_at": pub_tz,
                "revenue": float(s.get("revenue", 0.0)),
                "net_income": float(s.get("net_income", s.get("net_profit", 0.0))),
                "eps": float(s.get("eps", 0.0)),
                "total_assets": float(s.get("total_assets", 0.0)),
                "total_liabilities": float(s.get("total_liabilities", 0.0)),
                "operating_cash_flow": float(s.get("operating_cash_flow", 0.0)),
                "net_equity": max(0.01, net_equity),
                "shares_m": float(raw_d.get("shares_outstanding_m") or s.get("shares_m") or (s.get("shares_outstanding", 1.0) / 1e6 if (s.get("shares_outstanding") or 0) > 1000 else 1.0))
            })

    parsed_stmts.sort(key=lambda x: x["published_at"])

    # Output feature lists
    fund_features = [
        "fund_has_data", "fund_is_bank", "fund_pe_ratio", "fund_pb_ratio", "fund_ps_ratio",
        "fund_roe_pct", "fund_roa_pct", "fund_net_margin_pct", "fund_debt_to_equity",
        "fund_equity_ratio", "fund_ocf_to_ni", "fund_yoy_rev_growth", "fund_yoy_ni_growth",
        "fund_days_since_filing", "fund_is_stale"
    ]

    records: List[Dict[str, Any]] = []

    for idx, row in out.iterrows():
        if isinstance(idx, (pd.Timestamp, datetime.datetime)) and getattr(idx, "hour", 0) != 0:
            cutoff_dt = pd.to_datetime(idx)
            if cutoff_dt.tzinfo is None:
                cutoff_dt = cutoff_dt.tz_localize(settings.PSX_TIMEZONE)
            else:
                cutoff_dt = cutoff_dt.tz_convert(settings.PSX_TIMEZONE)
            c_date = cutoff_dt.date()
        else:
            if "date" in row:
                c_date = pd.to_datetime(row["date"]).date()
            else:
                c_date = pd.to_datetime(idx).date()
            cutoff_dt = datetime.datetime.combine(c_date, datetime.time(16, 0, 0), tzinfo=settings.PSX_TIMEZONE)
        close_p = float(row["close"])

        # Eligible statements published strictly before cutoff
        eligible = [s for s in parsed_stmts if s["published_at"] <= cutoff_dt]

        if not eligible:
            # No published statements available as of this historical date
            rec = {f: 0.0 for f in fund_features}
            rec["fund_is_bank"] = is_bank
            rec["period_end_date"] = None
            rec["publication_timestamp"] = None
            rec["data_origin"] = "missing_as_of_date"
            records.append(rec)
            continue

        latest = eligible[-1]
        days_since = (cutoff_dt.date() - latest["published_at"].date()).days
        is_stale = 1.0 if days_since > 180 else 0.0

        # TTM metrics calculation (last 4 quarters)
        ttm_stmts = eligible[-4:] if len(eligible) >= 4 else eligible
        weight = 4.0 / len(ttm_stmts)

        ttm_rev = sum(s["revenue"] for s in ttm_stmts) * weight
        ttm_ni = sum(s["net_income"] for s in ttm_stmts) * weight
        ttm_eps = sum(s["eps"] for s in ttm_stmts) * weight

        # Balance sheet figures from latest statement
        eq = latest["net_equity"]
        assets = max(0.01, latest["total_assets"])
        liab = latest["total_liabilities"]
        shares = max(0.01, latest["shares_m"])
        bvps = eq / shares if shares > 0 else 1.0

        # Ratios
        pe = (close_p / ttm_eps) if ttm_eps != 0 else 0.0
        # Clip extreme PE outliers safely
        pe = float(np.clip(pe, -100.0, 150.0))

        pb = (close_p / bvps) if bvps > 0 else 0.0
        pb = float(np.clip(pb, 0.0, 50.0))

        market_cap_m = close_p * shares
        ps = (market_cap_m / ttm_rev) if ttm_rev > 0 else 0.0
        ps = float(np.clip(ps, 0.0, 50.0))

        roe = (ttm_ni / eq * 100.0) if eq > 0 else 0.0
        roe = float(np.clip(roe, -100.0, 150.0))

        roa = (ttm_ni / assets * 100.0) if assets > 0 else 0.0
        roa = float(np.clip(roa, -100.0, 100.0))

        margin = (ttm_ni / ttm_rev * 100.0) if ttm_rev > 0 else 0.0
        margin = float(np.clip(margin, -100.0, 100.0))

        # Solvency
        de = (liab / eq) if eq > 0 else 0.0
        de = float(np.clip(de, 0.0, 30.0))
        eq_ratio = (eq / assets * 100.0) if assets > 0 else 0.0

        ocf_to_ni = (latest["operating_cash_flow"] / latest["net_income"]) if latest["net_income"] != 0 else 1.0
        ocf_to_ni = float(np.clip(ocf_to_ni, -10.0, 10.0))

        # YoY Growth (compare with statement 4 quarters prior)
        yoy_rev = 0.0
        yoy_ni = 0.0
        if len(eligible) >= 5:
            prior = eligible[-5]
            if prior["revenue"] > 0:
                yoy_rev = ((latest["revenue"] - prior["revenue"]) / prior["revenue"]) * 100.0
            if prior["net_income"] > 0:
                yoy_ni = ((latest["net_income"] - prior["net_income"]) / abs(prior["net_income"])) * 100.0
        yoy_rev = float(np.clip(yoy_rev, -100.0, 300.0))
        yoy_ni = float(np.clip(yoy_ni, -100.0, 300.0))

        records.append({
            "fund_has_data": 1.0,
            "fund_is_bank": is_bank,
            "fund_pe_ratio": pe,
            "fund_pb_ratio": pb,
            "fund_ps_ratio": ps,
            "fund_roe_pct": roe,
            "fund_roa_pct": roa,
            "fund_net_margin_pct": margin,
            "fund_debt_to_equity": de,
            "fund_equity_ratio": eq_ratio,
            "fund_ocf_to_ni": ocf_to_ni,
            "fund_yoy_rev_growth": yoy_rev,
            "fund_yoy_ni_growth": yoy_ni,
            "fund_days_since_filing": float(days_since),
            "fund_is_stale": is_stale,
            "period_end_date": str(latest["period_end"]),
            "publication_timestamp": latest["published_at"].isoformat(),
            "data_origin": "verified_psx_filing"
        })

    fund_df = pd.DataFrame(records, index=out.index)
    for col in fund_df.columns:
        out[col] = fund_df[col]

    return out, fund_features


def compute_independent_fundamental_score(row: pd.Series) -> Dict[str, Any]:
    """Compute transparent 0-100 Fundamental Score for reporting (separate from ML features).
    
    Pillars:
    - Profitability (Max 30)
    - Valuation (Max 25)
    - Solvency / Health (Max 25, sector-aware)
    - Growth (Max 20)
    """
    if float(row.get("fund_has_data", 0.0)) == 0.0:
        return {
            "fundamental_score": 50.0,
            "rating": "Unrated (Awaiting Statement)",
            "subscores": {"profitability": 15.0, "valuation": 12.5, "solvency": 12.5, "growth": 10.0}
        }

    # 1. Profitability (Max 30)
    prof = 0.0
    roe = float(row.get("fund_roe_pct", 0.0))
    if roe > 25.0: prof += 12.0
    elif roe > 15.0: prof += 8.0
    elif roe > 8.0: prof += 4.0

    roa = float(row.get("fund_roa_pct", 0.0))
    if roa > 10.0: prof += 10.0
    elif roa > 5.0: prof += 6.0
    elif roa > 2.0: prof += 3.0

    margin = float(row.get("fund_net_margin_pct", 0.0))
    if margin > 20.0: prof += 8.0
    elif margin > 10.0: prof += 5.0
    elif margin > 0.0: prof += 2.0
    prof = min(30.0, prof)

    # 2. Valuation (Max 25)
    val = 0.0
    pe = float(row.get("fund_pe_ratio", 0.0))
    if 0.0 < pe <= 6.0: val += 12.0
    elif 6.0 < pe <= 12.0: val += 9.0
    elif 12.0 < pe <= 20.0: val += 5.0

    pb = float(row.get("fund_pb_ratio", 0.0))
    if 0.0 < pb <= 1.2: val += 8.0
    elif 1.2 < pb <= 2.5: val += 5.0

    ps = float(row.get("fund_ps_ratio", 0.0))
    if 0.0 < ps <= 1.5: val += 5.0
    val = min(25.0, val)

    # 3. Solvency (Max 25 - Sector-Aware)
    solv = 0.0
    is_bank = float(row.get("fund_is_bank", 0.0)) == 1.0
    if is_bank:
        eq_rat = float(row.get("fund_equity_ratio", 0.0))
        if eq_rat >= 10.0: solv += 20.0
        elif eq_rat >= 6.0: solv += 14.0
        else: solv += 8.0
    else:
        de = float(row.get("fund_debt_to_equity", 0.0))
        if de <= 0.5: solv += 20.0
        elif de <= 1.5: solv += 14.0
        elif de <= 2.5: solv += 7.0

    ocf_ni = float(row.get("fund_ocf_to_ni", 1.0))
    if ocf_ni >= 1.0: solv += 5.0
    solv = min(25.0, solv)

    # 4. Growth (Max 20)
    growth = 0.0
    yoy_rev = float(row.get("fund_yoy_rev_growth", 0.0))
    if yoy_rev > 20.0: growth += 10.0
    elif yoy_rev > 8.0: growth += 6.0

    yoy_ni = float(row.get("fund_yoy_ni_growth", 0.0))
    if yoy_ni > 20.0: growth += 10.0
    elif yoy_ni > 5.0: growth += 6.0
    growth = min(20.0, growth)

    total = round(prof + val + solv + growth, 1)
    rating = "Strong" if total >= 70.0 else ("Weak" if total <= 40.0 else "Fair")

    return {
        "fundamental_score": total,
        "rating": rating,
        "stance": rating.upper(),
        "subscores": {
            "profitability": round(prof, 1),
            "valuation": round(val, 1),
            "solvency": round(solv, 1),
            "growth": round(growth, 1)
        }
    }


class PointInTimeAligner:
    """Enterprise point-in-time financial statement alignment adapter."""

    def __init__(self):
        pass

    def align_statements(
        self,
        candles_df: pd.DataFrame,
        stmts_df: pd.DataFrame,
        symbol: str,
        sector: str = "Equities"
    ) -> Tuple[pd.DataFrame, List[str]]:
        return align_point_in_time_statements(candles_df, stmts_df, symbol, sector)

    def align_fundamentals_to_timestamp(
        self,
        symbol: str,
        as_of_timestamp: pd.Timestamp,
        current_price: float,
        df_statements: Optional[pd.DataFrame] = None,
        sector: str = "Equities"
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        # Single candle for timestamp
        single_candle = pd.DataFrame([{
            "open": current_price,
            "high": current_price,
            "low": current_price,
            "close": current_price,
            "volume": 0
        }], index=[pd.to_datetime(as_of_timestamp)])

        stmts = df_statements if df_statements is not None else pd.DataFrame()
        out_df, cols = align_point_in_time_statements(single_candle, stmts, symbol, sector)
        latest_row = out_df.iloc[-1]
        features = {c: float(latest_row.get(c, 0.0)) for c in cols}
        features["days_since_statement_filing"] = features.get("fund_days_since_filing", 0)
        score_info = compute_independent_fundamental_score(latest_row)
        score_info["stance"] = score_info.get("stance", score_info.get("rating", "FAIR")).upper()
        return features, score_info

