"""InvestOPak Market and Sector Context Module (FYP1 Final).

Computes descriptive market-relative and equal-weighted custom sector performance
strictly on or before `as_of_date` using `stock_sectors.json` and `stocks/*.csv`.
Note: These metrics are descriptive decision-support context only; they are NOT
added to the frozen 52-feature ML forecasting vectors.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .risk_engine import _clean_float, _load_price_series

_BACKEND_DIR = Path(__file__).resolve().parent
_SECTORS_PATH = _BACKEND_DIR / "data" / "stock_sectors.json"
_SECTOR_MAP_CACHE: Optional[Dict[str, str]] = None
_CLOSE_SERIES_CACHE: Dict[str, pd.Series] = {}


def _get_sector_map() -> Dict[str, str]:
    global _SECTOR_MAP_CACHE
    if _SECTOR_MAP_CACHE is None:
        if _SECTORS_PATH.exists():
            try:
                raw = json.loads(_SECTORS_PATH.read_text(encoding="utf-8"))
                _SECTOR_MAP_CACHE = {str(k).upper().strip(): str(v).strip() for k, v in raw.items()}
            except Exception:
                _SECTOR_MAP_CACHE = {}
        else:
            _SECTOR_MAP_CACHE = {}
    return _SECTOR_MAP_CACHE


def _horizon_return_pct(df: pd.DataFrame, sessions: int) -> Optional[float]:
    if df.empty or len(df) <= sessions:
        return None
    c_now = float(df["close"].iloc[-1])
    c_prev = float(df["close"].iloc[-1 - sessions])
    if c_prev <= 0:
        return None
    return _clean_float(((c_now / c_prev) - 1.0) * 100.0, 2)


def _load_close_series_cached(ticker: str, as_of_date: Optional[str]) -> pd.Series:
    t_key = ticker.upper().strip()
    if t_key not in _CLOSE_SERIES_CACHE:
        df, _ = _load_price_series(t_key, as_of_date=None)
        if df.empty:
            _CLOSE_SERIES_CACHE[t_key] = pd.Series(dtype=float)
        else:
            _CLOSE_SERIES_CACHE[t_key] = df.set_index("date")["close"].astype(float)
    s = _CLOSE_SERIES_CACHE[t_key]
    if s.empty or not as_of_date:
        return s
    cutoff = pd.Timestamp(as_of_date)
    return s[s.index <= cutoff]


def compute_sector_context(ticker: str, as_of_date: Optional[str] = None) -> Dict[str, Any]:
    """Compute KSE-100 context, sector equal-weighted momentum, correlation, beta, and peer performance."""
    t_clean = ticker.upper().strip()
    sector_map = _get_sector_map()
    sector_name = sector_map.get(t_clean) or sector_map.get("ENGRO" if t_clean == "ENGROH" else t_clean, "Unclassified")

    stock_df, _ = _load_price_series(t_clean, as_of_date=as_of_date)
    if stock_df.empty or len(stock_df) < 5:
        return {
            "status": "insufficient_data",
            "ticker": t_clean,
            "sector": sector_name,
            "analysis_date": None,
            "limitations": ["Insufficient price history for target ticker."],
        }

    actual_date = stock_df["date"].iloc[-1].strftime("%Y-%m-%d")
    kse_df, _ = _load_price_series("KSE100", as_of_date=actual_date)

    stock_ret = {f"{h}d": _horizon_return_pct(stock_df, h) for h in (5, 20, 60)}
    kse_ret = {f"{h}d": _horizon_return_pct(kse_df, h) for h in (5, 20, 60)}
    excess_vs_kse = {
        f"{h}d": _clean_float(stock_ret[f"{h}d"] - kse_ret[f"{h}d"], 2)
        if (stock_ret[f"{h}d"] is not None and kse_ret[f"{h}d"] is not None) else None
        for h in (5, 20, 60)
    }

    # 60D Pearson correlation & rolling beta vs KSE-100
    corr_60d, beta_60d = None, None
    if not kse_df.empty and len(kse_df) >= 30:
        s_r = pd.DataFrame({"date": stock_df["date"], "rs": stock_df["close"].pct_change()}).dropna()
        k_r = pd.DataFrame({"date": kse_df["date"], "rm": kse_df["close"].pct_change()}).dropna()
        aligned = pd.merge(s_r, k_r, on="date", how="inner").tail(60)
        if len(aligned) >= 30:
            corr_60d = _clean_float(aligned["rs"].corr(aligned["rm"]), 3)
            var_m = float(aligned["rm"].var(ddof=1))
            if var_m > 1e-12:
                beta_60d = _clean_float(float(aligned["rs"].cov(aligned["rm"])) / var_m, 3)

    # Compute equal-weighted custom sector performance across all sectors in stock_sectors.json
    # Strictly uses stocks with active data on or before actual_date (no forward-filling of suspended stocks)
    by_sector: Dict[str, List[str]] = {}
    for sym, sec in sector_map.items():
        by_sector.setdefault(sec, []).append(sym)

    sector_rankings: List[Dict[str, Any]] = []
    target_peers: List[Dict[str, Any]] = []
    cutoff_dt = pd.to_datetime(actual_date)

    for sec, syms in by_sector.items():
        r5_list, r20_list, r60_list = [], [], []
        active_syms = 0
        for sym in syms[:30]:  # cap per sector for fast latency
            s_close = _load_close_series_cached(sym, actual_date)
            if s_close.empty or (cutoff_dt - s_close.index[-1]).days > 14:
                continue  # skip delisted/suspended stocks >14 calendar days stale
            active_syms += 1
            r5 = _clean_float(((float(s_close.iloc[-1]) / float(s_close.iloc[-6])) - 1.0) * 100.0, 2) if len(s_close) > 5 and float(s_close.iloc[-6]) > 0 else None
            r20 = _clean_float(((float(s_close.iloc[-1]) / float(s_close.iloc[-21])) - 1.0) * 100.0, 2) if len(s_close) > 20 and float(s_close.iloc[-21]) > 0 else None
            r60 = _clean_float(((float(s_close.iloc[-1]) / float(s_close.iloc[-61])) - 1.0) * 100.0, 2) if len(s_close) > 60 and float(s_close.iloc[-61]) > 0 else None
            if r5 is not None:
                r5_list.append(r5)
            if r20 is not None:
                r20_list.append(r20)
            if r60 is not None:
                r60_list.append(r60)
            if sec == sector_name and sym != t_clean and r20 is not None:
                target_peers.append({
                    "ticker": sym,
                    "close": _clean_float(float(s_close.iloc[-1]), 2),
                    "ret_5d_pct": r5,
                    "ret_20d_pct": r20,
                })

        if active_syms > 0 and r20_list:
            ew_20d = float(np.mean(r20_list))
            breadth_20d = float(np.mean([1.0 if x > 0 else 0.0 for x in r20_list])) * 100.0
            sector_rankings.append({
                "sector": sec,
                "constituents_active": active_syms,
                "constituents_mapped": len(syms),
                "ret_5d_pct": _clean_float(np.mean(r5_list), 2) if r5_list else None,
                "ret_20d_pct": _clean_float(ew_20d, 2),
                "ret_60d_pct": _clean_float(np.mean(r60_list), 2) if r60_list else None,
                "breadth_positive_20d_pct": _clean_float(breadth_20d, 1),
            })

    sector_rankings.sort(key=lambda x: x["ret_20d_pct"] if x["ret_20d_pct"] is not None else -999.0, reverse=True)
    for idx, item in enumerate(sector_rankings, 1):
        item["rank_20d"] = idx

    target_sec_row = next((x for x in sector_rankings if x["sector"] == sector_name), None)
    sec_ret = {
        "5d": target_sec_row["ret_5d_pct"] if target_sec_row else None,
        "20d": target_sec_row["ret_20d_pct"] if target_sec_row else None,
        "60d": target_sec_row["ret_60d_pct"] if target_sec_row else None,
    }
    excess_vs_sector = {
        f"{h}d": _clean_float(stock_ret[f"{h}d"] - sec_ret[f"{h}d"], 2)
        if (stock_ret[f"{h}d"] is not None and sec_ret[f"{h}d"] is not None) else None
        for h in (5, 20, 60)
    }
    sec_rel_strength_vs_kse_20d = (
        _clean_float(sec_ret["20d"] - kse_ret["20d"], 2)
        if (sec_ret["20d"] is not None and kse_ret["20d"] is not None) else None
    )

    target_peers.sort(key=lambda x: x["ret_20d_pct"] if x["ret_20d_pct"] is not None else -999.0, reverse=True)

    return {
        "status": "ok",
        "ticker": t_clean,
        "sector": sector_name,
        "analysis_date": actual_date,
        "benchmark_type": "Custom Equal-Weighted Sector Composite (Not Official PSX Sector Index)",
        "stock_returns_pct": stock_ret,
        "kse100_returns_pct": kse_ret,
        "stock_vs_kse100_excess_pct": excess_vs_kse,
        "stock_kse100_corr_60d": corr_60d,
        "stock_kse100_beta_60d": beta_60d,
        "sector_returns_pct": sec_ret,
        "stock_vs_sector_excess_pct": excess_vs_sector,
        "sector_vs_kse100_rs_20d_pct": sec_rel_strength_vs_kse_20d,
        "sector_rank_20d": target_sec_row["rank_20d"] if target_sec_row else None,
        "total_sectors_ranked": len(sector_rankings),
        "sector_breadth_positive_20d_pct": target_sec_row["breadth_positive_20d_pct"] if target_sec_row else None,
        "sector_constituent_coverage": {
            "active": target_sec_row["constituents_active"] if target_sec_row else 0,
            "mapped": target_sec_row["constituents_mapped"] if target_sec_row else 0,
        },
        "peer_stocks": target_peers[:6],
        "sector_rankings": sector_rankings,
        "limitations": [
            "Uses static current ticker-to-sector mapping (stock_sectors.json); historical sector reclassifications are unavailable (survivorship/classification caveat).",
            "Sector averages are equal-weighted custom composites across active constituents, not official market-cap-weighted PSX sector indices.",
        ],
    }
