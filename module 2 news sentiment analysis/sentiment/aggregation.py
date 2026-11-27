"""Time-aware, syndication-deduplicated company & sector sentiment aggregation.

Key guarantees:
1. Strict point-in-time (`as_of`) filtering: ONLY articles with `publication_timestamp <= as_of`
   are included. Zero future leakage!
2. Syndication deduplication: articles sharing a `syndication_cluster_id` are collapsed so
   reprinted press releases across multiple publishers NEVER count as independent confirmations.
3. Preserves opposing/disconfirmation evidence: even when overall sentiment is POSITIVE,
   recent NEGATIVE/risk articles are explicitly preserved in `opposing_evidence` for the
   future Disconfirmation Agent.
4. Supports configurable windows (latest, daily/1d, 7d, 30d), weighted net sentiment
   (recency decay x relevance weight x confidence), volume, and sentiment trend.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

PKT_TZ = timezone(timedelta(hours=5), name="PKT")

DEFAULT_RELEVANCE_WEIGHTS: Dict[str, float] = {
    "PRIMARY": 1.0,
    "SECONDARY": 0.6,
    "INCIDENTAL": 0.25,
    "SECTOR_WIDE": 0.4,
    "MARKET_WIDE": 0.2,
}


@lru_cache(maxsize=262144)
def _parse_iso_utc(text: str) -> Optional[datetime]:
    """Fast path for ISO-8601 strings (all stored timestamps are ISO). Cached: each distinct
    timestamp string is parsed once per process instead of once per article per request."""
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)  # same rule as pd.to_datetime(..., utc=True)
    return dt.astimezone(timezone.utc)


def _to_utc_dt(ts_val: Any) -> Optional[datetime]:
    if not ts_val:
        return None
    if isinstance(ts_val, str):
        fast = _parse_iso_utc(ts_val.strip())
        if fast is not None:
            return fast
    try:
        t = pd.to_datetime(ts_val, errors="coerce", utc=True)
        if pd.isna(t):
            return None
        return t.to_pydatetime()
    except Exception:
        return None


@dataclass
class WindowSentimentSummary:
    window_days: int
    article_count: int
    unique_cluster_count: int
    positive_count: int
    negative_count: int
    neutral_count: int
    uncertain_count: int
    positive_ratio: float
    negative_ratio: float
    neutral_ratio: float
    net_sentiment_score: float          # Weighted in [-1.0, +1.0]
    unweighted_net_sentiment: float     # Simple (P_pos - P_neg) mean in [-1.0, +1.0]
    average_confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CompanyAggregatedSentiment:
    ticker: str
    as_of: str
    total_eligible_articles: int
    total_unique_clusters: int
    latest_article: Optional[Dict[str, Any]]
    windows: Dict[str, WindowSentimentSummary]
    sentiment_trend_7d_vs_30d: Optional[float]
    recent_significant_events: List[Dict[str, Any]] = field(default_factory=list)
    opposing_evidence: List[Dict[str, Any]] = field(default_factory=list)
    daily_series: List[Dict[str, Any]] = field(default_factory=list)
    aggregation_rules: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["windows"] = {k: v.to_dict() for k, v in self.windows.items()}
        return d


class SentimentAggregator:
    """Point-in-time, duplicate-aware company news sentiment aggregator."""

    def __init__(
        self,
        windows_days: Sequence[int] = (1, 7, 30),
        recency_half_life_days: float = 7.0,
        relevance_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.windows_days = sorted(set(int(w) for w in windows_days))
        self.recency_half_life_days = max(0.5, float(recency_half_life_days))
        self.relevance_weights = dict(relevance_weights or DEFAULT_RELEVANCE_WEIGHTS)

    def _recency_weight(self, age_days: float) -> float:
        age = max(0.0, age_days)
        return math.exp(-math.log(2.0) * age / self.recency_half_life_days)

    @staticmethod
    def _extract_ticker_view(record: Dict[str, Any], ticker_upper: str) -> Optional[Dict[str, Any]]:
        """Extract company-specific sentiment & relevance for `ticker_upper` from an article record."""
        # Preferred: company_sentiments list with company-specific scores
        comp_sents = record.get("company_sentiments") or []
        for cs in comp_sents:
            if str(cs.get("ticker", "")).upper() == ticker_upper:
                return {
                    "sentiment": cs.get("sentiment", record.get("sentiment", "NEUTRAL")),
                    "probabilities": cs.get("probabilities", record.get("sentiment_probabilities", {})),
                    "confidence": float(cs.get("confidence", record.get("sentiment_confidence", 0.5))),
                    "relevance": cs.get("relevance", "SECONDARY"),
                    "excerpt": cs.get("context_excerpt", record.get("clean_headline", "")),
                }

        # Fallback: companies list
        companies = record.get("companies") or []
        for c in companies:
            if isinstance(c, dict) and str(c.get("ticker", "")).upper() == ticker_upper:
                return {
                    "sentiment": record.get("sentiment", "NEUTRAL"),
                    "probabilities": record.get("sentiment_probabilities", {}),
                    "confidence": float(record.get("sentiment_confidence", 0.5)),
                    "relevance": c.get("relevance", "SECONDARY"),
                    "excerpt": record.get("clean_headline", ""),
                }
            if isinstance(c, str) and c.upper() == ticker_upper:
                return {
                    "sentiment": record.get("sentiment", "NEUTRAL"),
                    "probabilities": record.get("sentiment_probabilities", {}),
                    "confidence": float(record.get("sentiment_confidence", 0.5)),
                    "relevance": "SECONDARY",
                    "excerpt": record.get("clean_headline", ""),
                }
        return None

    def aggregate_for_ticker(
        self,
        records: Sequence[Dict[str, Any]],
        ticker: str,
        as_of: Optional[str] = None,
        include_daily_series: bool = True,
    ) -> CompanyAggregatedSentiment:
        ticker_u = ticker.strip().upper()
        as_of_dt = _to_utc_dt(as_of) if as_of else datetime.now(timezone.utc)
        if as_of_dt is None:
            raise ValueError(f"Invalid as_of timestamp: {as_of}")

        # 1. Filter strictly by ticker + publication_timestamp <= as_of (NEVER allow missing or future timestamps)
        eligible: List[Dict[str, Any]] = []
        for rec in records:
            # Cheap ticker check first; only parse dates of the few articles about this company.
            tview = self._extract_ticker_view(rec, ticker_u)
            if tview is None:
                continue
            pub_dt = _to_utc_dt(rec.get("publication_timestamp"))
            if pub_dt is None or pub_dt > as_of_dt:
                continue
            eligible.append({"rec": rec, "pub_dt": pub_dt, "view": tview})

        # Sort newest first
        eligible.sort(key=lambda x: x["pub_dt"], reverse=True)

        # 2. Syndication cluster deduplication: keep 1 canonical entry per cluster (prefer canonical flag, then highest confidence)
        cluster_best: Dict[str, Dict[str, Any]] = {}
        for item in eligible:
            rec = item["rec"]
            cid = rec.get("syndication_cluster_id") or rec.get("article_id")
            if cid not in cluster_best:
                cluster_best[cid] = item
            else:
                prev = cluster_best[cid]
                prev_canon = bool(prev["rec"].get("is_canonical_in_cluster", True))
                cur_canon = bool(rec.get("is_canonical_in_cluster", True))
                if cur_canon and not prev_canon:
                    cluster_best[cid] = item

        deduped_items = sorted(cluster_best.values(), key=lambda x: x["pub_dt"], reverse=True)

        # 3. Latest article
        latest_article = None
        if deduped_items:
            top = deduped_items[0]
            r = top["rec"]
            v = top["view"]
            latest_article = {
                "article_id": r.get("article_id"),
                "publication_timestamp": r.get("publication_timestamp"),
                "source": r.get("source"),
                "headline": r.get("clean_headline") or r.get("original_headline"),
                "url": r.get("original_url") or r.get("canonical_url"),
                "sentiment": v["sentiment"],
                "probabilities": v["probabilities"],
                "relevance": v["relevance"],
                "event_types": r.get("event_types", []),
            }

        # 4. Compute configurable rolling windows (1d, 7d, 30d, ...)
        windows: Dict[str, WindowSentimentSummary] = {}
        for w_days in self.windows_days:
            cutoff = as_of_dt - timedelta(days=w_days)
            w_items = [x for x in deduped_items if x["pub_dt"] >= cutoff]
            raw_count = sum(1 for x in eligible if x["pub_dt"] >= cutoff)
            windows[f"{w_days}d"] = self._summarize_window(w_items, raw_count, w_days, as_of_dt)

        # 5. Trend: 7d weighted net sentiment minus 30d weighted net sentiment
        trend = None
        if "7d" in windows and "30d" in windows:
            if windows["7d"].unique_cluster_count > 0 and windows["30d"].unique_cluster_count > 0:
                trend = round(
                    windows["7d"].net_sentiment_score - windows["30d"].net_sentiment_score, 6
                )

        # 6. Recent significant events (within 30d, excluding OTHER_UNKNOWN / GENERAL_MARKET_NEWS)
        cutoff_30 = as_of_dt - timedelta(days=30)
        recent_events: List[Dict[str, Any]] = []
        event_counter: Counter = Counter()
        for item in deduped_items:
            if item["pub_dt"] < cutoff_30:
                continue
            r = item["rec"]
            evs = [
                e for e in (r.get("event_types") or [])
                if e not in ("OTHER_UNKNOWN", "GENERAL_MARKET_NEWS")
            ]
            for e in evs:
                event_counter[e] += 1
            if evs and len(recent_events) < 15:
                recent_events.append(
                    {
                        "article_id": r.get("article_id"),
                        "publication_timestamp": r.get("publication_timestamp"),
                        "headline": r.get("clean_headline") or r.get("original_headline"),
                        "event_types": evs,
                        "sentiment": item["view"]["sentiment"],
                        "source": r.get("source"),
                    }
                )

        # 7. Disconfirmation / opposing evidence preservation:
        # Always preserve recent NEGATIVE/risk articles (and opposing POSITIVE if overall is negative)
        overall_30 = windows.get("30d")
        overall_net = overall_30.net_sentiment_score if overall_30 else 0.0
        target_opposing = "NEGATIVE" if overall_net >= 0 else "POSITIVE"
        opposing_evidence: List[Dict[str, Any]] = []
        for item in deduped_items:
            if item["view"]["sentiment"] == target_opposing or item["view"]["sentiment"] == "NEGATIVE":
                r = item["rec"]
                opposing_evidence.append(
                    {
                        "article_id": r.get("article_id"),
                        "publication_timestamp": r.get("publication_timestamp"),
                        "source": r.get("source"),
                        "headline": r.get("clean_headline") or r.get("original_headline"),
                        "url": r.get("original_url") or r.get("canonical_url"),
                        "sentiment": item["view"]["sentiment"],
                        "confidence": item["view"]["confidence"],
                        "excerpt": item["view"]["excerpt"][:240],
                        "event_types": r.get("event_types", []),
                    }
                )
                if len(opposing_evidence) >= 10:
                    break

        # 8. Daily time series (last 30 unique dates present up to as_of)
        daily_series: List[Dict[str, Any]] = []
        if include_daily_series and deduped_items:
            by_date: Dict[str, List[Dict[str, Any]]] = {}
            for item in deduped_items:
                d_str = item["pub_dt"].astimezone(PKT_TZ).strftime("%Y-%m-%d")
                by_date.setdefault(d_str, []).append(item)
            for d_str in sorted(by_date.keys(), reverse=True)[:30]:
                day_items = by_date[d_str]
                ws = self._summarize_window(day_items, len(day_items), 1, day_items[0]["pub_dt"])
                daily_series.append(
                    {
                        "date": d_str,
                        "unique_articles": ws.unique_cluster_count,
                        "positive_count": ws.positive_count,
                        "negative_count": ws.negative_count,
                        "neutral_count": ws.neutral_count,
                        "net_sentiment_score": ws.net_sentiment_score,
                    }
                )
            daily_series.reverse()

        return CompanyAggregatedSentiment(
            ticker=ticker_u,
            as_of=as_of_dt.astimezone(PKT_TZ).isoformat(),
            total_eligible_articles=len(eligible),
            total_unique_clusters=len(deduped_items),
            latest_article=latest_article,
            windows=windows,
            sentiment_trend_7d_vs_30d=trend,
            recent_significant_events=recent_events,
            opposing_evidence=opposing_evidence,
            daily_series=daily_series,
            aggregation_rules={
                "point_in_time_enforced": True,
                "syndication_deduplicated": True,
                "recency_half_life_days": self.recency_half_life_days,
                "relevance_weights": self.relevance_weights,
                "source_credibility_weights": "uniform_1.0 (unvalidated arbitrary source weights intentionally avoided)",
                "recent_30d_event_counts": dict(event_counter),
            },
        )

    def _summarize_window(
        self,
        items: List[Dict[str, Any]],
        raw_article_count: int,
        window_days: int,
        ref_dt: datetime,
    ) -> WindowSentimentSummary:
        n = len(items)
        if n == 0:
            return WindowSentimentSummary(
                window_days=window_days,
                article_count=0,
                unique_cluster_count=0,
                positive_count=0,
                negative_count=0,
                neutral_count=0,
                uncertain_count=0,
                positive_ratio=0.0,
                negative_ratio=0.0,
                neutral_ratio=0.0,
                net_sentiment_score=0.0,
                unweighted_net_sentiment=0.0,
                average_confidence=0.0,
            )

        pos_c = neg_c = neu_c = unc_c = 0
        weighted_sum = 0.0
        weight_total = 0.0
        unweighted_sum = 0.0
        conf_sum = 0.0

        for item in items:
            v = item["view"]
            lbl = str(v["sentiment"]).upper()
            probs = v["probabilities"] or {}
            p_pos = float(probs.get("POSITIVE", 0.0))
            p_neg = float(probs.get("NEGATIVE", 0.0))
            conf = float(v["confidence"])

            if lbl == "POSITIVE":
                pos_c += 1
            elif lbl == "NEGATIVE":
                neg_c += 1
            elif lbl == "UNCERTAIN":
                unc_c += 1
            else:
                neu_c += 1

            polarity = 0.0 if lbl == "UNCERTAIN" else (p_pos - p_neg)
            age_days = max(0.0, (ref_dt - item["pub_dt"]).total_seconds() / 86400.0)
            w_rec = self._recency_weight(age_days)
            w_rel = self.relevance_weights.get(str(v["relevance"]).upper(), 0.5)
            w_conf = max(0.15, conf)
            w = w_rec * w_rel * w_conf

            weighted_sum += w * polarity
            weight_total += w
            unweighted_sum += polarity
            conf_sum += conf

        return WindowSentimentSummary(
            window_days=window_days,
            article_count=raw_article_count,
            unique_cluster_count=n,
            positive_count=pos_c,
            negative_count=neg_c,
            neutral_count=neu_c,
            uncertain_count=unc_c,
            positive_ratio=round(pos_c / n, 4),
            negative_ratio=round(neg_c / n, 4),
            neutral_ratio=round(neu_c / n, 4),
            net_sentiment_score=round(weighted_sum / max(weight_total, 1e-9), 6),
            unweighted_net_sentiment=round(unweighted_sum / n, 6),
            average_confidence=round(conf_sum / n, 4),
        )
