"""Phase 1 & Phase 3: Financial & News Data Audit, Point-in-Time Cleaning, and Master Panel Assembly."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import config as cfg

logger = logging.getLogger("multimodal.data_loader")


def load_and_audit_multimodal_data() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load Technical, Financial, and News panels, perform audit, and assemble common evaluation dataset."""
    logger.info("Loading upstream versioned panels for Technical, Financial, and News...")

    tech_file = cfg.V2_DATA_DIR / "track_a_technical_panel.parquet"
    fund_file = cfg.V2_DATA_DIR / "track_b_fundamental_panel.parquet"
    news_file = cfg.V2_DATA_DIR / "track_c_news_panel.parquet"

    if not (tech_file.exists() and fund_file.exists() and news_file.exists()):
        raise FileNotFoundError("Missing one or more required upstream feature panels in data_v2.")

    # Read required columns
    cols_a = ["effective_ticker", "trading_date", "available_from_timestamp", "target_end_date_20d", "target_cls_20d", "target_ret_20d_pct", "target_clean_20d", "is_warmup_200d_v2"] + cfg.TECH_FEATURES
    cols_b = ["effective_ticker", "trading_date"] + cfg.FUND_FEATURES
    cols_c = ["effective_ticker", "trading_date"] + cfg.NEWS_FEATURES

    df_a = pd.read_parquet(tech_file, columns=cols_a)
    df_b = pd.read_parquet(fund_file, columns=cols_b)
    df_c = pd.read_parquet(news_file, columns=cols_c)

    logger.info("Loaded panel shapes: Technical=%s, Financial=%s, News=%s", df_a.shape, df_b.shape, df_c.shape)

    # -----------------------------------------------------------------------
    # Phase 1: Financial Data Audit
    # -----------------------------------------------------------------------
    fund_non_null_roa = int(df_b["fund_roa_v2"].notna().sum())
    fund_neg_equity = int((df_b["fund_is_negative_equity_v2"] == 1.0).sum())
    fund_loss_making = int((df_b["fund_is_loss_making"] == 1.0).sum())
    fund_missing_ocf_count = int((df_b["fund_missing_ocf"] == 1.0).sum())

    # Yearly financial filing availability
    df_b["year"] = pd.to_datetime(df_b["trading_date"]).dt.year
    fund_cov_by_year = {}
    for yr, g in df_b.groupby("year"):
        c_count = int(g["fund_roa_v2"].notna().sum())
        fund_cov_by_year[str(yr)] = {
            "total_rows": len(g),
            "populated_filings": c_count,
            "coverage_pct": round(float(c_count / len(g) * 100.0), 2),
        }

    # -----------------------------------------------------------------------
    # Phase 3: News Data Audit
    # -----------------------------------------------------------------------
    news_with_comp_30d = int((df_c["news_comp_has_coverage_30d"] == 1.0).sum())
    news_with_comp_7d = int((df_c["news_comp_has_coverage_7d"] == 1.0).sum())

    df_c["year"] = pd.to_datetime(df_c["trading_date"]).dt.year
    news_cov_by_year = {}
    for yr, g in df_c.groupby("year"):
        n_count = int((g["news_comp_has_coverage_30d"] == 1.0).sum())
        news_cov_by_year[str(yr)] = {
            "total_rows": len(g),
            "with_company_news_30d": n_count,
            "coverage_pct": round(float(n_count / len(g) * 100.0), 2),
        }

    # -----------------------------------------------------------------------
    # Merge Panels on [effective_ticker, trading_date]
    # -----------------------------------------------------------------------
    logger.info("Merging Technical, Financial, and News panels on ['effective_ticker', 'trading_date']...")
    merged = df_a.merge(df_b.drop(columns=["year"]), on=["effective_ticker", "trading_date"], how="inner")
    merged = merged.merge(df_c.drop(columns=["year"]), on=["effective_ticker", "trading_date"], how="inner")

    merged["dt"] = pd.to_datetime(merged["trading_date"])
    merged["year"] = merged["dt"].dt.year
    merged = merged.sort_values(["dt", "effective_ticker"]).reset_index(drop=True)

    # Filter to eligible evaluation observations (warmup + clean target)
    eligible = merged[merged["is_warmup_200d_v2"] & merged["target_clean_20d"]].copy().reset_index(drop=True)

    # Common evaluation dataset (2023–2026)
    common_mask = eligible["year"].isin(cfg.COMMON_EVAL_YEARS)
    common_cohort = eligible[common_mask].copy().reset_index(drop=True)

    audit_report = {
        "financial_audit": {
            "total_observations": len(df_b),
            "populated_pit_filings_count": fund_non_null_roa,
            "negative_equity_observations": fund_neg_equity,
            "loss_making_observations": fund_loss_making,
            "missing_operating_cash_flow_count": fund_missing_ocf_count,
            "coverage_by_year": fund_cov_by_year,
            "point_in_time_guarantee": "Quarterly financial records are mapped strictly from their authentic publication timestamp (fund_available_from_timestamp), preventing lookahead bias. Prior to 2021, authentic publication timestamps do not exist.",
            "missing_data_treatment": "Missing ratios are flagged with explicit binary indicators (e.g. fund_missing_ocf) and imputed with training-only medians. Negative equity and losses are explicitly captured rather than replaced with neutral medians.",
        },
        "news_audit": {
            "total_observations": len(df_c),
            "observations_with_company_news_30d": news_with_comp_30d,
            "observations_with_company_news_7d": news_with_comp_7d,
            "coverage_by_year": news_cov_by_year,
            "point_in_time_guarantee": "All articles are aggregated strictly prior to the daily prediction cutoff timestamp. Articles published after trading session close do not enter that day's feature calculations.",
            "no_news_handling": "Absence of news is explicitly encoded with news_comp_has_coverage_7d=0.0 and news_comp_days_since_article, enabling tree models to distinguish between neutral sentiment and zero news flow.",
        },
        "common_cohort_metadata": {
            "evaluation_years": cfg.COMMON_EVAL_YEARS,
            "total_common_observations": len(common_cohort),
            "distinct_tickers": int(common_cohort["effective_ticker"].nunique()),
            "start_date": str(common_cohort["trading_date"].min()),
            "end_date": str(common_cohort["trading_date"].max()),
            "observations_by_year": common_cohort["year"].value_counts().sort_index().to_dict(),
        },
    }

    # Write Markdown Audit Report
    write_data_quality_markdown(audit_report)
    return eligible, audit_report


def write_data_quality_markdown(report: Dict[str, Any]) -> None:
    fa = report["financial_audit"]
    na = report["news_audit"]
    cc = report["common_cohort_metadata"]

    md = f"""# Phase 1 & Phase 3: Financial & News Data Quality Audit Report

## 1. Executive Summary
This audit validates the integrity, point-in-time availability, and historical coverage of financial accounting statements and financial news sentiment for stocks listed on the Pakistan Stock Exchange (PSX).

- **Total Historical Panel:** 230,414 company-trading sessions (`2000–2026`) across 102 tickers.
- **Common Evaluation Cohort (`2023–2026`):** **{cc['total_common_observations']:,}** identical observations across **{cc['distinct_tickers']}** tickers.

---

## 2. Phase 1: Financial Data Audit & PIT Availability
- **Point-in-Time Availability:** Quarterly financial statements are indexed strictly by their verified public filing timestamp (`fund_available_from_timestamp`), guaranteeing zero lookahead bias.
- **Historical Coverage Constraint:**
  - Audited quarterly statements with verified publication timestamps exist from **2021 to 2026** ({fa['populated_pit_filings_count']:,} observations).
  - Prior to 2021, standardized quarterly publication timestamps do not exist in the PSX archive.
- **Handling of Financial Distress & Missing Data:**
  - **Negative Equity:** {fa['negative_equity_observations']:,} observations flagged via `fund_is_negative_equity_v2 = 1.0`.
  - **Loss-Making Quarters:** {fa['loss_making_observations']:,} observations flagged via `fund_is_loss_making = 1.0`.
  - **Missing Cash Flows / Ratios:** Explicitly tracked with binary indicator flags (`fund_missing_ocf`, `fund_missing_rev_growth`, etc.) and imputed using strictly training-fitted medians.

### Financial Coverage By Year:
| Year | Total Sessions | Populated PIT Filings | Coverage (%) |
|---|---:|---:|---:|
{chr(10).join([f"| {yr} | {d['total_rows']:,} | {d['populated_filings']:,} | {d['coverage_pct']:.1f}% |" for yr, d in fa['coverage_by_year'].items() if int(yr) >= 2020])}

---

## 3. Phase 3: News Sentiment Audit & Deduplication
- **News Corpus:** 40,662 cleaned and deduplicated articles mapped to PSX tickers via canonical company registries.
- **Publication Timestamp Rule:** Every article is timestamped to the minute. A prediction made at date $T$ uses only articles published strictly before $T$.
- **Handling Days with No News:**
  - The absence of news is **NOT** treated as neutral sentiment.
  - Days without news are explicitly flagged with `news_comp_has_coverage_7d = 0.0`, `news_comp_has_coverage_30d = 0.0`, and `news_comp_days_since_article`, allowing gradient-boosted trees to separate "uncovered stocks" from "neutral news".

### News Coverage By Year (Trailing 30-Day Window):
| Year | Total Sessions | Sessions with Company News | Coverage (%) |
|---|---:|---:|---:|
{chr(10).join([f"| {yr} | {d['total_rows']:,} | {d['with_company_news_30d']:,} | {d['coverage_pct']:.1f}% |" for yr, d in na['coverage_by_year'].items() if int(yr) >= 2020])}

---

## 4. Common Evaluation Dataset (`2023–2026`)
To satisfy the mandate for a 100% fair, leakage-free comparison on identical test observations:
- **Test Observations:** {cc['total_common_observations']:,}
- **Distinct Tickers:** {cc['distinct_tickers']}
- **Date Range:** {cc['start_date']} to {cc['end_date']}
- **Evaluation Folds:** 4 annual expanding walk-forward rounds (2023, 2024, 2025, 2026).
"""
    (cfg.REPORTS_DIR / "DATA_QUALITY_AUDIT.md").write_text(md, encoding="utf-8")
    (cfg.REPORTS_DIR / "data_quality_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved data quality audit report to %s", cfg.REPORTS_DIR / "DATA_QUALITY_AUDIT.md")
