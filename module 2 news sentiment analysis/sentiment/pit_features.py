"""Point-in-Time Company-Level Sentiment Feature Generator (Task 6).

Consumes reconciled, syndication-deduplicated FinBERT article outputs and builds
strictly point-in-time-safe (`publication_timestamp <= as_of_timestamp`, ZERO future news)
company-level feature tables for downstream InvestOPak modules (Screener, Prediction Engine,
RAG Evidence Retrieval, Disconfirmation Agent):

1. `company_sentiment_daily_pit.parquet` & `.csv`:
   Per `(canonical_ticker, date)` where the company has news:
   - daily_sentiment_1d, rolling_7d_sentiment, rolling_30d_sentiment
   - pos/neg/neu counts & news volume for 1d, 7d, 30d
   - sentiment_trend_7d_vs_30d
   - relevant_events_30d
   - supporting_article_ids_30d (articles aligned with dominant directional tone)
   - opposing_article_ids_30d (contradictory/risk articles preserved for Disconfirmation Agent)
   - available_from_timestamp (PKT +05:00)

2. `company_sentiment_latest_v101.parquet` & `.csv`:
   Latest point-in-time snapshot across every PSX company with linked articles.

NOTE: Sentiment measures the financial tone of news text, NOT a guaranteed stock-price prediction.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config.settings import Module2Settings, get_settings
from sentiment.aggregation import SentimentAggregator

PKT_TZ = timezone(timedelta(hours=5), name="PKT")


def build_pit_company_sentiment_features(
    processed_jsonl_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    settings: Optional[Module2Settings] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build strictly causal daily PIT company sentiment time series + latest company snapshots."""
    settings = settings or get_settings()
    src_jsonl = processed_jsonl_path or (settings.processed_data_dir / "processed_articles.jsonl")
    out_dir = output_dir or settings.processed_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Group canonical records by ticker
    by_ticker: Dict[str, List[Dict[str, Any]]] = {}
    latest_global_ts: Optional[str] = None
    total_records = 0

    with src_jsonl.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            total_records += 1
            if not r.get("is_canonical_in_cluster", True):
                continue
            ts = r.get("publication_timestamp")
            if not ts:
                continue
            if latest_global_ts is None or str(ts) > latest_global_ts:
                latest_global_ts = str(ts)
            for t in (r.get("tickers") or []):
                tu = str(t).strip().upper()
                if tu:
                    by_ticker.setdefault(tu, []).append(r)

    aggregator = SentimentAggregator(
        windows_days=(1, 7, 30),
        recency_half_life_days=settings.recency_half_life_days,
        relevance_weights=settings.relevance_weights,
    )

    daily_rows: List[Dict[str, Any]] = []
    latest_rows: List[Dict[str, Any]] = []
    pit_violations = 0

    for ticker in sorted(by_ticker.keys()):
        t_records = by_ticker[ticker]
        # Distinct publication dates for this company (each evaluated strictly as_of end-of-day PKT)
        unique_dates = sorted({str(r.get("publication_date") or r["publication_timestamp"][:10]) for r in t_records if r.get("publication_timestamp")})

        for d_str in unique_dates:
            as_of_iso = f"{d_str}T23:59:59+05:00"
            as_of_dt = pd.to_datetime(as_of_iso, utc=True)

            # Collect exact supporting & opposing canonical article IDs within [d-30d, d] strictly <= as_of
            cutoff_30 = as_of_dt - pd.Timedelta(days=30)
            agg = aggregator.aggregate_for_ticker(
                records=t_records,
                ticker=ticker,
                as_of=as_of_iso,
                include_daily_series=False,
            )
            w1 = agg.windows["1d"]
            w7 = agg.windows["7d"]
            w30 = agg.windows["30d"]

            dom_polarity = "POSITIVE" if w30.net_sentiment_score >= 0 else "NEGATIVE"
            supporting_ids: List[str] = []
            opposing_ids: List[str] = []
            events_30: Counter = Counter()

            for r in t_records:
                pub_dt = pd.to_datetime(r["publication_timestamp"], errors="coerce", utc=True)
                if pd.isna(pub_dt):
                    continue
                if pub_dt > as_of_dt:
                    continue
                if pub_dt < cutoff_30:
                    continue
                # Extract company-specific sentiment if present
                cs_sent = r.get("sentiment", "NEUTRAL")
                for cs in (r.get("company_sentiments") or []):
                    if str(cs.get("ticker", "")).upper() == ticker:
                        cs_sent = cs.get("sentiment", cs_sent)
                        break
                aid = str(r["article_id"])
                if cs_sent == dom_polarity:
                    supporting_ids.append(aid)
                elif cs_sent in ("POSITIVE", "NEGATIVE") and cs_sent != dom_polarity:
                    opposing_ids.append(aid)
                elif cs_sent == "NEGATIVE":
                    opposing_ids.append(aid)
                for ev in (r.get("event_types") or []):
                    if ev not in ("OTHER_UNKNOWN", "GENERAL_MARKET_NEWS"):
                        events_30[ev] += 1

            # Verify zero lookahead on latest_article
            if agg.latest_article and agg.latest_article.get("publication_timestamp"):
                lat_dt = pd.to_datetime(agg.latest_article["publication_timestamp"], utc=True)
                if lat_dt > as_of_dt:
                    pit_violations += 1

            daily_rows.append(
                {
                    "canonical_ticker": ticker,
                    "trading_date": d_str,
                    "available_from_timestamp": as_of_iso,
                    "daily_sentiment_1d": w1.net_sentiment_score,
                    "rolling_7d_sentiment": w7.net_sentiment_score,
                    "rolling_30d_sentiment": w30.net_sentiment_score,
                    "sentiment_trend_7d_vs_30d": agg.sentiment_trend_7d_vs_30d,
                    "pos_count_1d": w1.positive_count,
                    "neg_count_1d": w1.negative_count,
                    "neu_count_1d": w1.neutral_count,
                    "news_volume_1d": w1.unique_cluster_count,
                    "pos_count_7d": w7.positive_count,
                    "neg_count_7d": w7.negative_count,
                    "neu_count_7d": w7.neutral_count,
                    "news_volume_7d": w7.unique_cluster_count,
                    "pos_count_30d": w30.positive_count,
                    "neg_count_30d": w30.negative_count,
                    "neu_count_30d": w30.neutral_count,
                    "news_volume_30d": w30.unique_cluster_count,
                    "pos_ratio_30d": w30.positive_ratio,
                    "neg_ratio_30d": w30.negative_ratio,
                    "relevant_events_30d": "|".join(k for k, _ in events_30.most_common(6)),
                    "supporting_article_ids_30d": "|".join(supporting_ids[:10]),
                    "opposing_article_ids_30d": "|".join(opposing_ids[:10]),
                    "signal_interpretation": "FINANCIAL_NEWS_TONE_NOT_PRICE_FORECAST",
                }
            )

        # Latest point-in-time snapshot per company
        ref_as_of = latest_global_ts or datetime.now(timezone.utc).isoformat()
        agg_latest = aggregator.aggregate_for_ticker(t_records, ticker=ticker, as_of=ref_as_of, include_daily_series=False)
        w1, w7, w30 = agg_latest.windows["1d"], agg_latest.windows["7d"], agg_latest.windows["30d"]
        latest_rows.append(
            {
                "canonical_ticker": ticker,
                "as_of": agg_latest.as_of,
                "total_unique_articles": agg_latest.total_unique_clusters,
                "daily_sentiment_1d": w1.net_sentiment_score,
                "rolling_7d_sentiment": w7.net_sentiment_score,
                "rolling_30d_sentiment": w30.net_sentiment_score,
                "sentiment_trend_7d_vs_30d": agg_latest.sentiment_trend_7d_vs_30d,
                "pos_count_30d": w30.positive_count,
                "neg_count_30d": w30.negative_count,
                "neu_count_30d": w30.neutral_count,
                "news_volume_30d": w30.unique_cluster_count,
                "latest_sentiment": agg_latest.latest_article["sentiment"] if agg_latest.latest_article else None,
                "latest_article_id": agg_latest.latest_article["article_id"] if agg_latest.latest_article else None,
                "latest_timestamp": agg_latest.latest_article["publication_timestamp"] if agg_latest.latest_article else None,
                "opposing_article_ids": "|".join(ev["article_id"] for ev in agg_latest.opposing_evidence[:10]),
                "recent_events_30d": "|".join(agg_latest.aggregation_rules.get("recent_30d_event_counts", {}).keys()),
                "signal_interpretation": "FINANCIAL_NEWS_TONE_NOT_PRICE_FORECAST",
            }
        )

    daily_df = pd.DataFrame(daily_rows)
    latest_df = pd.DataFrame(latest_rows).sort_values("total_unique_articles", ascending=False).reset_index(drop=True) if latest_rows else pd.DataFrame()

    daily_pq = out_dir / "company_sentiment_daily_pit.parquet"
    daily_csv = out_dir / "company_sentiment_daily_pit.csv"
    latest_pq = out_dir / "company_sentiment_latest_v101.parquet"
    latest_csv = out_dir / "company_sentiment_latest_v101.csv"

    if not daily_df.empty:
        daily_df.to_parquet(daily_pq, index=False)
        daily_df.to_csv(daily_csv, index=False, encoding="utf-8")
    if not latest_df.empty:
        latest_df.to_parquet(latest_pq, index=False)
        latest_df.to_csv(latest_csv, index=False, encoding="utf-8")

    stats = {
        "total_processed_articles_scanned": total_records,
        "distinct_psx_companies_with_sentiment": len(by_ticker),
        "daily_pit_company_rows": len(daily_df),
        "latest_company_snapshot_rows": len(latest_df),
        "pit_lookahead_violations": pit_violations,
        "latest_global_timestamp": latest_global_ts,
        "outputs": {
            "daily_pit_parquet": str(daily_pq),
            "daily_pit_csv": str(daily_csv),
            "latest_parquet": str(latest_pq),
            "latest_csv": str(latest_csv),
        },
    }
    return daily_df, latest_df, stats
