"""Temporal & point-in-time validation to guarantee zero future data leakage."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence

import pandas as pd


def verify_point_in_time_integrity(
    aggregated_articles: Sequence[Dict[str, Any]],
    as_of_timestamp: str,
) -> Dict[str, Any]:
    """Verify that NO included article has a publication timestamp after `as_of_timestamp`."""
    as_of_dt = pd.to_datetime(as_of_timestamp, utc=True)
    violations: List[Dict[str, Any]] = []
    missing_ts: List[str] = []

    for rec in aggregated_articles:
        raw_ts = rec.get("publication_timestamp")
        if not raw_ts:
            missing_ts.append(str(rec.get("article_id")))
            continue
        pub_dt = pd.to_datetime(raw_ts, errors="coerce", utc=True)
        if pd.isna(pub_dt):
            missing_ts.append(str(rec.get("article_id")))
            continue
        if pub_dt > as_of_dt:
            violations.append(
                {
                    "article_id": rec.get("article_id"),
                    "publication_timestamp": raw_ts,
                    "as_of": as_of_timestamp,
                }
            )

    return {
        "as_of": as_of_timestamp,
        "checked_count": len(aggregated_articles),
        "future_leakage_violations": len(violations),
        "missing_timestamp_count": len(missing_ts),
        "passed": len(violations) == 0 and len(missing_ts) == 0,
        "violations_sample": violations[:10],
    }


def compute_temporal_distribution(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute yearly sentiment volume and polarity drift across the processed corpus."""
    by_year: Dict[str, Counter] = defaultdict(Counter)
    missing_year = 0

    for rec in records:
        pub = rec.get("publication_date") or rec.get("publication_timestamp")
        sent = str(rec.get("sentiment") or "UNKNOWN").upper()
        if not pub or len(str(pub)) < 4:
            missing_year += 1
            continue
        yr = str(pub)[:4]
        if yr.isdigit():
            by_year[yr][sent] += 1
            by_year[yr]["TOTAL"] += 1
        else:
            missing_year += 1

    yearly_summary: Dict[str, Dict[str, Any]] = {}
    for yr in sorted(by_year.keys()):
        c = by_year[yr]
        tot = max(c["TOTAL"], 1)
        pos = c.get("POSITIVE", 0)
        neg = c.get("NEGATIVE", 0)
        neu = c.get("NEUTRAL", 0)
        yearly_summary[yr] = {
            "total": c["TOTAL"],
            "POSITIVE": pos,
            "NEGATIVE": neg,
            "NEUTRAL": neu,
            "positive_pct": round(100.0 * pos / tot, 2),
            "negative_pct": round(100.0 * neg / tot, 2),
            "neutral_pct": round(100.0 * neu / tot, 2),
            "net_tone": round((pos - neg) / tot, 4),
        }

    return {
        "years_covered": len(yearly_summary),
        "missing_year_count": missing_year,
        "by_year": yearly_summary,
    }
