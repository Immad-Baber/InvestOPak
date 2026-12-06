"""Regenerate company-article mappings from the ORIGINAL news corpus with the corrected linker.

WHY
---
The news panel used for forecasting (data_v2/track_c_news_panel.parquet) was built from mappings
made before the entity-linking fix: it links 166 articles to SYS (Systems Limited) where the
corrected linker finds 4, because the bare word "systems" matched weather/policy stories. Every
company-news feature built from those links is therefore unreliable. This script rebuilds the
links from scratch and separates news into four scopes:

    COMPANY_SPECIFIC  a listed company is the subject (PRIMARY/SECONDARY link)
    SECTOR_WIDE       about a sector (cement prices, banking sector, circular debt) but no company
    MARKET_WIDE       about the market or macro economy (PSX/KSE-100, SBP rate, IMF, rupee)
    NON_FINANCIAL     everything else (sport, weather, crime, entertainment): no sentiment is
                      computed for these, so they can no longer dilute market sentiment

USAGE (from the module folder)
-----
    python -m entity_linking.regenerate_mappings
    python -m entity_linking.regenerate_mappings --raw "../InvestOPak/news data/raw/master_combined_raw_enriched.jsonl"

OUTPUTS (artifacts/processed_data/)
    articles_v2.parquet                one row per de-duplicated article (scope, timestamps, text)
    article_company_links_v2.parquet   one row per (article, company) link with evidence
    mapping_regeneration_report.json   counts, old-vs-new comparison per ticker
and artifacts/labels/mapping_verification_300.csv  (random pairs for manual verification).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

MODULE = Path(__file__).resolve().parents[1]
REPO = MODULE.parent
NEWS_RAW = REPO / "InvestOPak" / "news data" / "raw"
sys.path.insert(0, str(MODULE))
sys.path.insert(0, str(REPO / "InvestOPak" / "scripts" / "news_pipeline"))

from article_extraction import deduplicate, financial_relevance  # noqa: E402
from entity_linking.relevance_classifier import RelevanceClassifier  # noqa: E402

OUT = MODULE / "artifacts" / "processed_data"
LABELS = MODULE / "artifacts" / "labels"
SEED = 42


def load_raw(paths: List[Path]) -> List[Dict]:
    rows: List[Dict] = []
    for p in paths:
        for i, line in enumerate(p.open("r", encoding="utf-8", errors="ignore")):
            if line.strip():
                r = json.loads(line)
                r.setdefault("news_id", f"{p.stem}_{i}")
                rows.append(r)
    return rows


def link_articles(records: List[Dict]) -> tuple:
    rc = RelevanceClassifier()
    arts, links = [], []
    for r in records:
        hl = (r.get("headline") or "").strip()
        desc = (r.get("description") or r.get("summary") or "").strip()
        body = (r.get("content") or r.get("body") or "").strip()
        if desc == hl:
            desc = ""
        if body in (hl, desc):
            body = ""
        text = " ".join(x for x in (desc, body) if x)
        if r.get("ticker") and r.get("source") == "PSX Announcements":
            # Official filings already name the company: no text matching needed.
            companies = [{"ticker": r["ticker"], "relevance": "PRIMARY", "confidence": 1.0,
                          "match_type": "official_announcement", "matched_text": r["ticker"],
                          "evidence_span": hl[:200], "in_headline": True, "mention_count": 1,
                          "company_name": r.get("company_name", ""), "sector": ""}]
            sectors, scope = [], "COMPANY_SPECIFIC"
        else:
            res = rc.link_and_classify(hl, text)
            companies = [c.to_dict() for c in res.companies]
            sectors, scope = res.sectors, res.scope
        has_company = any(c["relevance"] in ("PRIMARY", "SECONDARY") for c in companies)
        rel = financial_relevance(hl, text, has_company=has_company)
        if not rel["is_financial"] and not has_company:
            scope = "NON_FINANCIAL"                      # never scored for sentiment
        elif scope == "OTHER":
            scope = "MARKET_WIDE" if rel["financial_score"] >= 0.75 else "NON_FINANCIAL"
        arts.append({
            "article_id": r["news_id"], "source": r.get("source", ""), "url": r.get("url", ""),
            "canonical_url": r.get("canonical_url", ""),
            "published_at": str(r.get("published_at") or ""),
            "published_at_precision": r.get("published_at_precision")
            or ("DATE" if len(str(r.get("published_at") or "")) == 10 else ""),
            "ingested_at": r.get("ingested_at") or r.get("collected_at", ""),
            "headline": hl, "description": desc, "body": body[:8000],
            "headline_source": r.get("headline_source", "url_slug_or_unknown"),
            "text_coverage": r.get("text_coverage") or ("FULL_TEXT" if len(body) >= 400 else
                                                        "DESCRIPTION" if desc else "HEADLINE_ONLY"),
            "scope": scope, "sectors_pipe": "|".join(sectors),
            "financial_score": rel["financial_score"], "is_financial": rel["is_financial"],
            "n_companies": len(companies),
            "tickers_pipe": "|".join(c["ticker"] for c in companies
                                     if c["relevance"] in ("PRIMARY", "SECONDARY")),
        })
        for c in companies:
            links.append({"article_id": r["news_id"], "ticker": c["ticker"], "relevance": c["relevance"],
                          "confidence": c["confidence"], "match_type": c["match_type"],
                          "matched_text": c["matched_text"], "evidence_span": c["evidence_span"],
                          "in_headline": c["in_headline"], "mention_count": c["mention_count"],
                          "headline": hl, "published_at": str(r.get("published_at") or ""),
                          "source": r.get("source", ""), "url": r.get("url", "")})
    return pd.DataFrame(arts), pd.DataFrame(links)


def old_counts() -> Dict[str, Dict[str, int]]:
    """Articles per ticker in the OLD artefacts, to show what changed."""
    out: Dict[str, Dict[str, int]] = {}
    panel = REPO / "independent_forecasting_v2" / "data_v2" / "track_c_news_panel.parquet"
    if not panel.exists():
        panel = REPO / "InvestOPak" / "backend" / "data" / "track_c_news_panel.parquet"
    if panel.exists():
        c = pd.read_parquet(panel, columns=["effective_ticker", "news_comp_count_1d"])
        out["track_c_panel"] = c.groupby("effective_ticker")["news_comp_count_1d"].sum().astype(int).to_dict()
    pa = OUT / "processed_articles.parquet"
    if pa.exists():
        p = pd.read_parquet(pa, columns=["tickers_pipe"])
        s = p["tickers_pipe"].dropna().str.split("|").explode().str.strip()
        out["processed_articles_v1"] = s[s != ""].value_counts().astype(int).to_dict()
    return out


def verification_sample(links: pd.DataFrame, arts: pd.DataFrame, n: int = 300) -> pd.DataFrame:
    """Simple random sample of (article, company) pairs, seed fixed, with blank columns for a human."""
    k = min(n, len(links))
    s = links.sample(k, random_state=SEED).merge(
        arts[["article_id", "description", "scope"]], on="article_id", how="left")
    s = s[["article_id", "published_at", "source", "ticker", "relevance", "match_type", "matched_text",
           "headline", "description", "evidence_span", "url", "scope"]].reset_index(drop=True)
    s.insert(0, "pair_id", [f"P{i + 1:03d}" for i in range(len(s))])
    for col in ("human_link_correct", "human_correct_ticker", "human_scope",
                "human_company_sentiment", "annotator", "notes"):
        s[col] = ""
    return s


def main(raw_paths: List[Path]) -> None:
    raw = load_raw(raw_paths)
    records = [r for r in deduplicate(raw) if not r["is_duplicate"]
               and len((r.get("headline") or "").strip()) >= 10]
    print(f"{len(raw):,} raw -> {len(records):,} unique articles")
    arts, links = link_articles(records)
    OUT.mkdir(parents=True, exist_ok=True)
    arts.to_parquet(OUT / "articles_v2.parquet", index=False)
    links.to_parquet(OUT / "article_company_links_v2.parquet", index=False)

    primary = links[links["relevance"].isin(["PRIMARY", "SECONDARY"])]
    new_counts = primary.groupby("ticker")["article_id"].nunique().sort_values(ascending=False)
    old = old_counts()
    compare = []
    for t in sorted(set(new_counts.index) | set(old.get("track_c_panel", {}))):
        compare.append({"ticker": t, "new_v2": int(new_counts.get(t, 0)),
                        "old_track_c_panel": int(old.get("track_c_panel", {}).get(t, 0)),
                        "old_processed_articles_v1": int(old.get("processed_articles_v1", {}).get(t, 0))})
    compare = sorted(compare, key=lambda x: -max(x["old_track_c_panel"], x["new_v2"]))
    report = {
        "raw_records": len(raw), "unique_articles": len(arts),
        "scope_counts": arts["scope"].value_counts().to_dict(),
        "text_coverage": arts["text_coverage"].value_counts().to_dict(),
        "timestamp_precision": arts["published_at_precision"].value_counts().to_dict(),
        "links_total": int(len(links)), "links_primary_or_secondary": int(len(primary)),
        "distinct_tickers_linked": int(primary["ticker"].nunique()),
        "match_type_counts": links["match_type"].value_counts().to_dict(),
        "per_ticker_old_vs_new_top60": compare[:60],
    }
    (OUT / "mapping_regeneration_report.json").write_text(json.dumps(report, indent=2))
    LABELS.mkdir(parents=True, exist_ok=True)
    sample = verification_sample(links, arts)
    sample.to_csv(LABELS / "mapping_verification_300.csv", index=False)
    print(json.dumps({k: v for k, v in report.items() if k != "per_ticker_old_vs_new_top60"}, indent=2))
    print("ticker  new  old_panel  old_v1")
    for row in compare[:25]:
        print(f"{row['ticker']:<8}{row['new_v2']:>5}{row['old_track_c_panel']:>10}{row['old_processed_articles_v1']:>8}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, nargs="*", default=None,
                    help="raw JSONL files (default: master_combined_raw_enriched.jsonl if present, "
                         "else master_combined_raw.jsonl)")
    a = ap.parse_args()
    paths = a.raw
    if not paths:
        enriched = NEWS_RAW / "master_combined_raw_enriched.jsonl"
        paths = [enriched if enriched.exists() else NEWS_RAW / "master_combined_raw.jsonl"]
        print("Reading", paths[0].name)
    main(paths)
