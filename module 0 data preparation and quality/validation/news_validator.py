"""Category D — Financial News Data Quality Validator (Section 7)."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd


def validate_cleaned_news(cleaned_news: pd.DataFrame) -> Dict[str, Any]:
    if cleaned_news.empty:
        return {"passed": False, "row_count": 0, "critical_failures": ["Empty news dataset"]}

    missing_hl = int((cleaned_news["clean_headline"].fillna("").str.strip() == "").sum())
    missing_ts = int(cleaned_news["publication_timestamp"].isna().sum())
    dup_ids = int(cleaned_news["article_id"].duplicated().sum())
    remaining_html = int(cleaned_news["clean_headline"].str.contains(r"<[a-zA-Z/][^>]*>", regex=True, na=False).sum())
    synthetic_in_clean = int(cleaned_news["is_synthetic_record"].sum())
    canonical_cnt = int(cleaned_news["is_canonical_in_cluster"].sum())
    full_text_cnt = int((cleaned_news["text_coverage"] == "FULL_TEXT").sum())
    headline_only_cnt = int((cleaned_news["text_coverage"] == "HEADLINE_ONLY").sum())

    critical = []
    if missing_hl > 0:
        critical.append(f"{missing_hl} cleaned news rows missing headline")
    if synthetic_in_clean > 0:
        critical.append(f"{synthetic_in_clean} synthetic records leaked into cleaned news")

    return {
        "passed": len(critical) == 0,
        "row_count": int(len(cleaned_news)),
        "canonical_unique_clusters": canonical_cnt,
        "missing_headlines": missing_hl,
        "missing_timestamps": missing_ts,
        "duplicate_article_ids": dup_ids,
        "remaining_html_tags_in_headline": remaining_html,
        "synthetic_records_in_cleaned": synthetic_in_clean,
        "full_text_rows": full_text_cnt,
        "headline_only_rows": headline_only_cnt,
        "headline_only_pct": round(100.0 * headline_only_cnt / max(len(cleaned_news), 1), 2),
        "pit_eligible_rows": int(cleaned_news["is_pit_eligible"].sum()),
        "critical_failures": critical,
    }
