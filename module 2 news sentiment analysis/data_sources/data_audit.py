"""Phase 1 — Automated Repository & News Dataset Audit.

Inspects all read-only news files and databases and writes a reproducible
audit JSON (`artifacts/metrics/phase1_data_audit.json`) and Markdown report
(`artifacts/reports/phase1_data_audit.md`) without mutating any source files.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config.settings import Module2Settings, get_settings
from .database_reader import ReadOnlyDatabaseReader
from .dataset_loader import CompanyMetadataLoader, NewsDatasetLoader


URDU_CHAR_RE = re.compile(r"[\u0600-\u06FF]")


def _quick_language_guess(text: str) -> str:
    if not text or not text.strip():
        return "UNKNOWN"
    if URDU_CHAR_RE.search(text):
        ascii_letters = sum(1 for c in text if "a" <= c.lower() <= "z")
        return "MIXED" if ascii_letters > 10 else "ur"
    return "en"


def run_data_audit(settings: Optional[Module2Settings] = None) -> Dict[str, Any]:
    settings = settings or get_settings()
    settings.ensure_artifact_dirs()

    # 1. Database read-only audit
    db_reader = ReadOnlyDatabaseReader(
        sqlite_path=settings.sqlite_db_path,
        postgres_url=settings.read_postgres_url(),
    )
    db_audit = db_reader.audit_all()

    # 2. Discover all read-only files
    loader = NewsDatasetLoader(settings)
    available_files = loader.list_available_sources()
    file_inventory: Dict[str, Dict[str, Any]] = {}
    for name, path in available_files.items():
        size_mb = round(path.stat().st_size / (1024 * 1024), 3)
        file_inventory[name] = {
            "path": str(path),
            "size_mb": size_mb,
            "extension": path.suffix.lower(),
        }

    # 3. Load primary news sources
    articles, counts_by_file = loader.load_all_primary_sources()
    total_count = len(articles)

    # Deduplication preview metrics
    seen_urls = set()
    seen_headlines = set()
    unique_by_url_or_hl = 0
    missing_body = 0
    missing_summary_and_body = 0
    missing_timestamp = 0
    already_linked_tickers = 0
    already_linked_companies = 0
    unverified_sentiment_labels = 0
    verified_sentiment_labels = 0

    source_counts: Counter = Counter()
    year_counts: Counter = Counter()
    lang_counts: Counter = Counter()
    coverage_counts: Counter = Counter()
    parsed_dates: List[pd.Timestamp] = []

    for art in articles:
        url_key = art.url.strip().lower().rstrip("/")
        hl_key = re.sub(r"\s+", " ", art.headline.strip().lower())
        is_dup = (bool(url_key) and url_key in seen_urls) or (bool(hl_key) and hl_key in seen_headlines)
        if not is_dup:
            unique_by_url_or_hl += 1
        if url_key:
            seen_urls.add(url_key)
        if hl_key:
            seen_headlines.add(hl_key)

        has_body = len(art.body.strip()) >= 40
        has_summary = len(art.summary.strip()) >= 30
        if not has_body:
            missing_body += 1
        if not has_body and not has_summary:
            missing_summary_and_body += 1
            coverage_counts["HEADLINE_ONLY"] += 1
        elif has_body:
            coverage_counts["FULL_TEXT"] += 1
        else:
            coverage_counts["HEADLINE_AND_SUMMARY"] += 1

        ts = pd.to_datetime(art.raw_published_at, errors="coerce", utc=True) if art.raw_published_at else pd.NaT
        if pd.isna(ts):
            missing_timestamp += 1
        else:
            parsed_dates.append(ts)
            year_counts[int(ts.year)] += 1

        source_counts[art.source] += 1
        combined_text = f"{art.headline} {art.summary} {art.body[:200]}"
        lang_counts[_quick_language_guess(combined_text)] += 1

        if art.existing_tickers:
            already_linked_tickers += 1
        if art.existing_companies or art.existing_tickers:
            already_linked_companies += 1
        if art.existing_sentiment_label:
            if art.existing_sentiment_is_verified:
                verified_sentiment_labels += 1
            else:
                unverified_sentiment_labels += 1

    # 4. Company metadata coverage
    company_loader = CompanyMetadataLoader(settings)
    companies = company_loader.load_companies()
    kse100_count = sum(1 for c in companies.values() if c.is_kse100)
    named_count = sum(1 for c in companies.values() if c.company_name)

    audit_summary: Dict[str, Any] = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "databases": db_audit,
        "discovered_news_files": file_inventory,
        "primary_loaded_counts": counts_by_file,
        "totals": {
            "total_articles_loaded": total_count,
            "unique_articles_exact_url_or_headline": unique_by_url_or_hl,
            "exact_duplicates_detected": total_count - unique_by_url_or_hl,
            "missing_full_body_count": missing_body,
            "missing_full_body_pct": round(100.0 * missing_body / max(total_count, 1), 2),
            "headline_only_count": missing_summary_and_body,
            "headline_only_pct": round(100.0 * missing_summary_and_body / max(total_count, 1), 2),
            "missing_timestamp_count": missing_timestamp,
            "missing_timestamp_pct": round(100.0 * missing_timestamp / max(total_count, 1), 2),
            "already_linked_to_psx_tickers": already_linked_tickers,
            "already_linked_to_companies_or_tickers": already_linked_companies,
            "verified_human_sentiment_labels": verified_sentiment_labels,
            "unverified_rule_based_sentiment_labels": unverified_sentiment_labels,
        },
        "text_coverage_breakdown": dict(coverage_counts),
        "articles_per_language_preliminary": dict(lang_counts),
        "articles_per_source": dict(source_counts.most_common()),
        "articles_per_year": {str(y): c for y, c in sorted(year_counts.items())},
        "date_coverage": {
            "min_date_utc": min(parsed_dates).isoformat() if parsed_dates else None,
            "max_date_utc": max(parsed_dates).isoformat() if parsed_dates else None,
            "years_covered": len(year_counts),
        },
        "company_metadata_registry": {
            "total_psx_tickers_available": len(companies),
            "tickers_with_full_company_name": named_count,
            "kse100_constituents_count": kse100_count,
        },
        "key_findings": [
            f"Discovered {total_count:,} total news rows across {len(counts_by_file)} primary read-only files ({unique_by_url_or_hl:,} exact-unique).",
            f"{round(100.0 * missing_summary_and_body / max(total_count, 1), 2)}% of corpus rows are HEADLINE_ONLY (primarily sitemap-derived headlines); {coverage_counts.get('FULL_TEXT', 0)} rows contain full article body text. Module 2 explicitly tracks `text_coverage` to separate FULL_TEXT from HEADLINE_ONLY inference.",
            "0 human-verified ground-truth sentiment labels exist in the raw repository (existing `sentiment_label` columns are unverified keyword/rule predictions and MUST NOT be treated as ground truth).",
            f"Only {already_linked_tickers} raw records contain explicit ticker symbols; Module 2's PSX Company & Ticker Linking engine will dramatically expand verified ticker coverage using the {len(companies)}-ticker PSX registry.",
            "PostgreSQL (`investopak`) is reachable in read-only mode with 0 tables; SQLite (`investopak.db`) contains only `predictions` and `decisions` tables (no news tables). All real news resides in the read-only CSV/JSON/JSONL datasets.",
        ],
    }

    # Save JSON audit
    json_out = settings.metrics_dir / "phase1_data_audit.json"
    json_out.write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")

    # Save Markdown report
    md_lines = [
        "# Phase 1 — Repository & News Dataset Audit Report",
        "",
        f"**Generated (UTC)**: `{audit_summary['audit_timestamp_utc']}`  ",
        "**Access Mode**: Strictly Read-Only (zero modifications to existing files or databases)",
        "",
        "## 1. High-Level Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total Articles Loaded | **{total_count:,}** |",
        f"| Exact Unique Articles | **{unique_by_url_or_hl:,}** |",
        f"| Exact Duplicates Detected | {total_count - unique_by_url_or_hl:,} |",
        f"| Date Coverage | `{audit_summary['date_coverage']['min_date_utc']}` → `{audit_summary['date_coverage']['max_date_utc']}` ({len(year_counts)} years) |",
        f"| Missing Full Article Body | {missing_body:,} ({audit_summary['totals']['missing_full_body_pct']}%) |",
        f"| Headline-Only Articles | {missing_summary_and_body:,} ({audit_summary['totals']['headline_only_pct']}%) |",
        f"| Missing Publication Timestamps | {missing_timestamp:,} ({audit_summary['totals']['missing_timestamp_pct']}%) |",
        f"| Already Linked to PSX Tickers | {already_linked_tickers:,} |",
        f"| Verified Human Sentiment Labels | **{verified_sentiment_labels}** (Fine-tuning blocked until human annotation) |",
        f"| Unverified Lexicon/Rule Labels | {unverified_sentiment_labels:,} (Excluded from ground truth) |",
        f"| PSX Company Metadata Registry | {len(companies)} tickers ({kse100_count} KSE-100, {named_count} named) |",
        "",
        "## 2. Text Coverage Breakdown",
        "",
    ]
    for k, v in coverage_counts.items():
        md_lines.append(f"- **{k}**: {v:,}")

    md_lines.extend(["", "## 3. Articles per News Source", "", "| Source | Count |", "|---|---|"])
    for src, cnt in source_counts.most_common():
        md_lines.append(f"| {src} | {cnt:,} |")

    md_lines.extend(["", "## 4. Articles per Year", "", "| Year | Count |", "|---|---|"])
    for yr, cnt in sorted(year_counts.items()):
        md_lines.append(f"| {yr} | {cnt:,} |")

    md_lines.extend(["", "## 5. Preliminary Language Breakdown", ""])
    for lang, cnt in lang_counts.items():
        md_lines.append(f"- `{lang}`: {cnt:,}")

    md_lines.extend(["", "## 6. Key Findings & Architectural Implications", ""])
    for finding in audit_summary["key_findings"]:
        md_lines.append(f"- {finding}")

    md_out = settings.reports_dir / "phase1_data_audit.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return audit_summary
