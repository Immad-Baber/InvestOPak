"""Rebuild processed/master_news_corpus.{csv,parquet} from a raw JSONL file WITHOUT re-scraping,
keeping the full article text.

WHY
---
`build_complete_mega_corpus.py` (step 5) has two data problems:
  1. it keeps only `summary[:300]` and drops the article body (`content`) completely, so even
     articles whose full text was collected reach Module 2 as headline/summary only
     (only 139 of ~40k articles were FULL_TEXT);
  2. it re-scrapes every source before it can rebuild the corpus, and overwrites
     `master_combined_raw.jsonl` while doing so.
This script runs only the normalise / sector-tag / score step on an existing raw file and adds an
`article_text` column, which Module 2's schema_mapper already reads as the article body.
The output columns are otherwise identical, so nothing downstream breaks.

USAGE (from the InvestOPak folder)
-----
    python -m scripts.news_pipeline.build_corpus_from_raw
    python -m scripts.news_pipeline.build_corpus_from_raw --raw "news data/raw/master_combined_raw.jsonl"

By default it uses `master_combined_raw_enriched.jsonl` (from refetch_real_headlines.py) when it
exists, otherwise `master_combined_raw.jsonl`. Existing outputs are backed up first.
Then copy processed/master_news_corpus.csv to
`psx all data/7_news_and_sentiment/master_news_corpus_complete.csv` and re-run Module 2.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

PIPELINE_DIR = Path(__file__).resolve().parent
NEWS_DIR = PIPELINE_DIR.parents[1] / "news data"   # InvestOPak/news data (no hard-coded Windows path)
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from sector_taxonomy import SectorEntityMatcher  # noqa: E402
from sentiment_analyzer import FinancialSentimentAnalyzer  # noqa: E402

MAX_BODY_CHARS = 8000  # FinBERT only reads ~512 tokens; keep enough for head+tail truncation


def build(raw_path: Path) -> pd.DataFrame:
    matcher = SectorEntityMatcher()
    analyzer = FinancialSentimentAnalyzer()
    processed, seen = [], set()
    for i, line in enumerate(raw_path.open("r", encoding="utf-8", errors="ignore")):
        if not line.strip():
            continue
        it = json.loads(line)
        hl = (it.get("headline") or "").strip()
        if len(hl) < 10:
            continue
        key = "".join(c for c in hl.lower() if c.isalnum())  # same de-duplication rule as before
        if key in seen:
            continue
        seen.add(key)

        summary = it.get("summary") or hl
        body = (it.get("content") or "").strip()
        if body == summary or body == hl:
            body = ""  # collectors often copy the summary into content; that is not a body
        match_res = matcher.analyze_text(f"{hl}. {summary}")
        sent_res = analyzer.analyze(body or summary, hl)
        processed.append({
            "news_id": it.get("news_id", f"news_{i}"),
            "source": it.get("source", "Unknown"),
            "published_at": it.get("published_at") or None,
            "headline": hl,
            "summary": summary[:300],
            "article_text": body[:MAX_BODY_CHARS],   # NEW: full text for Module 2 (FULL_TEXT coverage)
            "headline_source": it.get("headline_source", "unknown"),
            "url": it.get("url", ""),
            "primary_sector": match_res["primary_sector"],
            "all_sectors": ", ".join(match_res["sectors"]),
            "sector_count": len(match_res["sectors"]),
            "tickers": ", ".join(match_res["tickers"]),
            "ticker_count": len(match_res["tickers"]),
            "companies": ", ".join(match_res["companies"]),
            "is_psx_relevant": match_res["is_psx_relevant"],
            "relevance_score": match_res["relevance_score"],
            "sentiment_score": sent_res["sentiment_score"],
            "sentiment_label": sent_res["sentiment_label"],
            "sentiment_confidence": sent_res["confidence"],
            "bullish_indicators": ", ".join(sent_res["bullish_indicators"]),
            "bearish_indicators": ", ".join(sent_res["bearish_indicators"]),
        })
    df = pd.DataFrame(processed)
    # Missing dates stay missing (NaT) instead of being invented as 2020-01-01 like the old builder.
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", format="mixed")
    return df.sort_values("published_at", ascending=False, na_position="last").reset_index(drop=True)


def main(raw_path: Path | None) -> None:
    raw_dir = NEWS_DIR / "raw"
    if raw_path is None:
        enriched = raw_dir / "master_combined_raw_enriched.jsonl"
        raw_path = enriched if enriched.exists() else raw_dir / "master_combined_raw.jsonl"
    print(f"Reading {raw_path}")
    df = build(raw_path)

    out_dir = NEWS_DIR / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Some articles (e.g. 283 historical DAWN items from the gap-fill script) exist only in the
    # current processed corpus, not in any raw file. Carry them over so the rebuild loses nothing.
    current = out_dir / "master_news_corpus.parquet"
    if current.exists():
        old = pd.read_parquet(current)
        carry = old[~old["news_id"].isin(df["news_id"])].copy()
        if not carry.empty:
            carry["article_text"] = carry.get("article_text", "")
            carry["headline_source"] = "carried_over_from_previous_corpus"
            carry["published_at"] = pd.to_datetime(carry["published_at"], errors="coerce")
            df = pd.concat([df, carry[df.columns.intersection(carry.columns)]], ignore_index=True)
            df = df.sort_values("published_at", ascending=False, na_position="last").reset_index(drop=True)
            print(f"Carried over {len(carry):,} articles that are not in the raw file")
    for name in ("master_news_corpus.csv", "master_news_corpus.parquet"):
        p = out_dir / name
        backup = p.with_name(p.stem + ".pre_rebuild_backup" + p.suffix)
        if p.exists() and not backup.exists():
            shutil.copy2(p, backup)
    df.to_csv(out_dir / "master_news_corpus.csv", index=False, encoding="utf-8")
    df.to_parquet(out_dir / "master_news_corpus.parquet", index=False)

    has_body = (df["article_text"].str.len() >= 60).sum()
    print(f"Wrote {len(df):,} articles | with article body: {has_body:,} | "
          f"headlines re-fetched from article pages: {(df['headline_source'] == 'article_page').sum():,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Rebuild master_news_corpus from a raw JSONL, keeping full text")
    ap.add_argument("--raw", type=Path, default=None)
    main(ap.parse_args().raw)
