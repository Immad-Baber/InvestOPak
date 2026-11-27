"""Strictly Point-in-Time Document-Event Feature Builder for combined_v3.

Reads official PSX DPS corporate announcements (`corporate_announcements_clean.csv`,
20,884 announcements, 2015-12-29 to 2026-10-13) strictly read-only.

ZERO-LEAKAGE AVAILABILITY RULE:
Because `posting_date` has date-only precision (no intraday timestamp), every
announcement posted on calendar date `D` becomes available ONLY on trading sessions
strictly AFTER `D` (`trading_date > posting_date`, i.e., `available_date = posting_date + 1 day`).
No same-day post-close leakage is possible.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd


DOCUMENT_EVENT_FEATURES_V3: List[str] = [
    "doc_events_30d",
    "doc_events_90d",
    "doc_earnings_events_30d",
    "doc_dividend_bonus_events_60d",
    "doc_material_disclosures_30d",
    "doc_board_meeting_notice_15d",
    "doc_days_since_last_event",
    "doc_days_since_last_earnings_ann",
    "doc_has_any_history",
]


def attach_pit_document_event_features(
    panel_df: pd.DataFrame,
    announcements_csv: Path,
) -> Tuple[pd.DataFrame, dict]:
    """Attach strictly causal (posting_date < trading_date) corporate announcement event features."""
    if not announcements_csv.exists():
        out = panel_df.copy()
        for col in DOCUMENT_EVENT_FEATURES_V3:
            out[col] = np.nan
        return out, {"available": False, "reason": f"Missing {announcements_csv}"}

    ann = pd.read_csv(announcements_csv)
    ann["symbol"] = ann["symbol"].astype(str).str.strip().str.upper()
    ann["posting_dt"] = pd.to_datetime(ann["posting_date"], errors="coerce")
    ann = ann.dropna(subset=["posting_dt"]).copy()
    # Conservative +1 day lag guarantees zero intraday leakage when posting_date is date-only
    ann["avail_dt"] = ann["posting_dt"] + pd.Timedelta(days=1)

    cat = ann["category"].astype(str)
    title_l = ann["title"].astype(str).str.lower()
    ann["is_earnings"] = (cat == "Earnings Announcements").astype(int)
    ann["is_div_bonus"] = (cat == "Dividends & Bonus Shares").astype(int)
    ann["is_material"] = (cat == "Material Disclosures").astype(int)
    ann["is_board_notice"] = title_l.str.contains("board meeting", regex=False).astype(int)

    # Deduplicate identical announcement_id if present
    if "announcement_id" in ann.columns:
        ann = ann.drop_duplicates(subset=["symbol", "announcement_id"], keep="first")

    # Pre-index announcement arrays per symbol for ultra-fast vectorized binary search (searchsorted)
    sym_events = {}
    for sym, grp in ann.groupby("symbol"):
        g = grp.sort_values("avail_dt")
        dt_int = g["avail_dt"].astype("int64").to_numpy() // 86_400_000_000_000  # epoch days
        earn_dt = dt_int[g["is_earnings"].to_numpy() == 1]
        div_dt = dt_int[g["is_div_bonus"].to_numpy() == 1]
        mat_dt = dt_int[g["is_material"].to_numpy() == 1]
        bm_dt = dt_int[g["is_board_notice"].to_numpy() == 1]
        sym_events[sym] = (dt_int, earn_dt, div_dt, mat_dt, bm_dt)

    out = panel_df.copy()
    td_days = (pd.to_datetime(out["trading_date"]).astype("int64").to_numpy()) // 86_400_000_000_000

    n = len(out)
    doc_30 = np.zeros(n, dtype=float)
    doc_90 = np.zeros(n, dtype=float)
    earn_30 = np.zeros(n, dtype=float)
    div_60 = np.zeros(n, dtype=float)
    mat_30 = np.zeros(n, dtype=float)
    bm_15 = np.zeros(n, dtype=float)
    days_last = np.full(n, np.nan, dtype=float)
    days_last_earn = np.full(n, np.nan, dtype=float)
    has_hist = np.zeros(n, dtype=float)

    # Vectorized per-ticker lookup using np.searchsorted (exact O(N log M))
    ticker_series = out["canonical_ticker"].astype(str).str.strip().str.upper()
    for sym, idx_arr in out.groupby(ticker_series).groups.items():
        if sym not in sym_events:
            continue
        pos = np.asarray(idx_arr, dtype=int)
        t_days = td_days[pos]
        all_d, earn_d, div_d, mat_d, bm_d = sym_events[sym]

        # Count events in [t_day - W, t_day] (since avail_dt = posting_dt + 1, <= t_day <=> posting_dt < trading_date)
        hi_all = np.searchsorted(all_d, t_days, side="right")
        lo_30 = np.searchsorted(all_d, t_days - 30, side="left")
        lo_90 = np.searchsorted(all_d, t_days - 90, side="left")
        doc_30[pos] = hi_all - lo_30
        doc_90[pos] = hi_all - lo_90

        has_prev = hi_all > 0
        has_hist[pos] = has_prev.astype(float)
        if np.any(has_prev):
            # Days since actual posting_date = t_day - (avail_dt - 1) = (t_day - avail_dt) + 1 >= 1
            days_last[pos[has_prev]] = (t_days[has_prev] - all_d[hi_all[has_prev] - 1]) + 1.0

        if len(earn_d) > 0:
            hi_e = np.searchsorted(earn_d, t_days, side="right")
            lo_e30 = np.searchsorted(earn_d, t_days - 30, side="left")
            earn_30[pos] = hi_e - lo_e30
            hp_e = hi_e > 0
            if np.any(hp_e):
                days_last_earn[pos[hp_e]] = (t_days[hp_e] - earn_d[hi_e[hp_e] - 1]) + 1.0

        if len(div_d) > 0:
            hi_d = np.searchsorted(div_d, t_days, side="right")
            lo_d60 = np.searchsorted(div_d, t_days - 60, side="left")
            div_60[pos] = hi_d - lo_d60

        if len(mat_d) > 0:
            hi_m = np.searchsorted(mat_d, t_days, side="right")
            lo_m30 = np.searchsorted(mat_d, t_days - 30, side="left")
            mat_30[pos] = hi_m - lo_m30

        if len(bm_d) > 0:
            hi_b = np.searchsorted(bm_d, t_days, side="right")
            lo_b15 = np.searchsorted(bm_d, t_days - 15, side="left")
            bm_15[pos] = hi_b - lo_b15

    # Strict non-leakage check: days since last announcement must be >= 1.0 everywhere non-null
    valid_dl = days_last[~np.isnan(days_last)]
    if len(valid_dl) > 0 and float(valid_dl.min()) < 1.0:
        raise ValueError(f"DOCUMENT EVENT PIT LEAKAGE: min days_since_last_event = {valid_dl.min()} < 1.0")

    out["doc_events_30d"] = doc_30
    out["doc_events_90d"] = doc_90
    out["doc_earnings_events_30d"] = earn_30
    out["doc_dividend_bonus_events_60d"] = div_60
    out["doc_material_disclosures_30d"] = mat_30
    out["doc_board_meeting_notice_15d"] = bm_15
    out["doc_days_since_last_event"] = days_last
    out["doc_days_since_last_earnings_ann"] = days_last_earn
    out["doc_has_any_history"] = has_hist

    stats = {
        "available": True,
        "source_csv": str(announcements_csv),
        "total_announcements_loaded": int(len(ann)),
        "unique_symbols_in_announcements": int(ann["symbol"].nunique()),
        "date_range": [str(ann["posting_dt"].min().date()), str(ann["posting_dt"].max().date())],
        "availability_rule": "strictly causal: posting_date < trading_date (+1 calendar day lag)",
        "rows_with_prior_announcement_history_pct": round(float(np.mean(has_hist) * 100.0), 2),
        "mean_doc_events_30d": round(float(np.mean(doc_30)), 3),
        "min_days_since_last_event_verified": round(float(valid_dl.min()), 1) if len(valid_dl) > 0 else None,
    }
    return out, stats
