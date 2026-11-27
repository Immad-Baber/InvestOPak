"""Category D — Financial News Outlier & Anomaly Classification (Section 9)."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd


def detect_news_anomalies(cleaned_news: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Flag encoding artifacts, extremely long articles, large syndication clusters, and bad timestamps."""
    if cleaned_news.empty:
        return pd.DataFrame(), {"total_anomalies_flagged": 0, "by_classification": {}}

    records: List[Dict[str, Any]] = []

    # 1. Encoding artifacts
    enc_bad = cleaned_news[cleaned_news["had_encoding_artifact"] == True]
    for row in enc_bad.head(500).itertuples(index=False):
        records.append(
            {
                "article_id": row.article_id,
                "source": row.source,
                "publication_date": row.publication_date,
                "anomaly_type": "encoding_mojibake_artifact",
                "classification": "NEEDS_REVIEW",
                "rationale": "Raw text contained mojibake/replacement characters before NFKC normalization.",
            }
        )

    # 2. Extremely long articles (> 20,000 chars)
    long_df = cleaned_news[cleaned_news["char_length"] > 20000]
    for row in long_df.itertuples(index=False):
        records.append(
            {
                "article_id": row.article_id,
                "source": row.source,
                "publication_date": row.publication_date,
                "anomaly_type": "extremely_long_article",
                "classification": "VERIFIED_VALID",
                "rationale": f"Long-form article ({row.char_length:,} chars); requires chunking/truncation in transformer models.",
            }
        )

    # 3. Missing or invalid/implausible timestamps
    bad_ts = cleaned_news[cleaned_news["timestamp_precision"].isin(["MISSING", "INVALID", "IMPLAUSIBLE_YEAR"])]
    for row in bad_ts.head(500).itertuples(index=False):
        records.append(
            {
                "article_id": row.article_id,
                "source": row.source,
                "publication_date": row.publication_date,
                "anomaly_type": f"timestamp_{str(row.timestamp_precision).lower()}",
                "classification": "VERIFIED_ERROR" if row.timestamp_precision == "IMPLAUSIBLE_YEAR" else "SUSPECTED_ERROR",
                "rationale": f"Publication timestamp status={row.timestamp_precision}; excluded from strict PIT features.",
            }
        )

    # 4. High-syndication clusters (>= 3 copies)
    cluster_sizes = cleaned_news["syndication_cluster_id"].value_counts()
    big_clusters = cluster_sizes[cluster_sizes >= 3]
    for cid, cnt in big_clusters.items():
        rep = cleaned_news[cleaned_news["syndication_cluster_id"] == cid].iloc[0]
        records.append(
            {
                "article_id": rep["article_id"],
                "source": rep["source"],
                "publication_date": rep["publication_date"],
                "anomaly_type": "high_syndication_duplicate_cluster",
                "classification": "VERIFIED_VALID",
                "rationale": f"Syndication cluster {cid} has {int(cnt)} copies; deduplicated to 1 canonical story.",
            }
        )

    anom_df = pd.DataFrame(records)
    summary = {
        "total_anomalies_flagged": len(anom_df),
        "by_classification": anom_df["classification"].value_counts().to_dict() if not anom_df.empty else {},
        "by_type": anom_df["anomaly_type"].value_counts().to_dict() if not anom_df.empty else {},
    }
    return anom_df, summary
