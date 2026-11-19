"""Master Reproducible Pipeline for InvestOPak Module 0: Data Cleaning, Validation & Feature Preparation.

Executes Phases 1–11 in exact order:
- Captures SHA-256 manifest of all read-only source files BEFORE execution.
- Phase 1: Complete repository & database data inventory.
- Phase 2/6: Canonical PSX company & ticker reference registry.
- Phase 3: Historical PSX market data (indices + true OHLCV KSE-100 + cross-source conflict audit).
- Phase 4: Technical indicator audit + leak-free, warm-up-preserving Module 0 technical features.
- Phase 5: Fundamental statement cleaning, unit standardization, SBP misattribution quarantine, PIT classification.
- Phase 7: Independent Module 0 financial news cleaning & syndication deduplication (ZERO sentiment inference).
- Phase 8: Separate market, fundamental, and news outlier/anomaly classification reports.
- Phase 9: Clean Technical, PIT-Eligible Fundamental, and News Metadata feature extraction & validation.
- Phase 10: Cross-dataset Point-in-Time aligned feature view + referential integrity & derived-dataset lineage audit.
- Phase 11: Quality scorecards, Pass/Warn/Fail gates, Before-and-After comparisons, and source-preservation hash check.

Usage:
    python run_pipeline.py --version v1.0.0
    python run_pipeline.py --version v1.0.1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

MODULE_ROOT = Path(__file__).resolve().parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from alignment.combined_feature_view import build_aligned_pit_feature_view
from alignment.ticker_registry import PSXTickerRegistry
from cleaning.company_cleaner import clean_company_reference
from cleaning.fundamental_cleaner import clean_all_fundamentals
from cleaning.market_cleaner import build_clean_kse100_true_ohlcv, clean_market_indices, load_verified_psx_calendar
from cleaning.news_cleaner import clean_all_repository_news
from cleaning.technical_cleaner import clean_and_validate_technicals
from config.settings import get_settings
from discovery.data_inventory import build_complete_data_inventory
from discovery.provenance_tracker import (
    VersionedArtifactWriter,
    capture_source_manifest,
    verify_source_manifest_unchanged,
)
from features.feature_validator import validate_feature_table
from features.fundamental_features import FUNDAMENTAL_FEATURE_COLUMNS, extract_pit_fundamental_features
from features.news_metadata_features import extract_news_metadata_features
from features.technical_features import TECHNICAL_FEATURE_COLUMNS
from outliers.fundamental_anomalies import detect_fundamental_anomalies
from outliers.market_anomalies import detect_market_anomalies
from outliers.news_anomalies import detect_news_anomalies
from quality.quality_gates import render_before_after_markdown
from quality.quality_metrics import DatasetQualityScorecard, evaluate_dataset_quality
from validation.cross_dataset_validator import validate_cross_dataset_integrity
from validation.fundamental_validator import validate_fundamentals
from validation.market_validator import validate_market_ohlcv
from validation.news_validator import validate_cleaned_news


def run_module0_pipeline(
    dataset_version: str = "v1.0.0",
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    settings = get_settings()
    settings.ensure_artifact_dirs()

    key_paths = settings.key_source_paths()
    tracked_source_files = [p for p in key_paths.values() if p.is_file()]

    print(f"=== [Init] Capturing Pre-Run SHA-256 Manifest ({len(tracked_source_files)} read-only source files) ===")
    before_manifest = capture_source_manifest(
        tracked_source_files,
        settings.raw_manifests_dir / f"source_manifest_{dataset_version}.json",
    )

    clean_writer = VersionedArtifactWriter(settings.cleaned_dir, dataset_version, settings.transformation_version)
    quar_writer = VersionedArtifactWriter(settings.quarantined_dir, dataset_version, settings.transformation_version)
    feat_writer = VersionedArtifactWriter(settings.features_dir, dataset_version, settings.transformation_version)

    # PHASE 1: Complete Repository & Database Audit
    print("\n=== [Phase 1] Building Complete Repository Data Inventory ===")
    inventory = build_complete_data_inventory(settings)
    print(
        f"  Discovered {inventory['repository_scan_totals']['individual_data_files_discovered']} files, "
        f"{inventory['repository_scan_totals']['collection_folders_discovered']} collection dirs, "
        f"{inventory['repository_scan_totals']['deeply_profiled_datasets']} deeply profiled datasets."
    )

    # PHASE 6 (first so registry feeds all categories): Canonical PSX Company Registry
    print("\n=== [Phase 6] Standardizing Canonical PSX Company & Ticker Registry ===")
    registry = PSXTickerRegistry(settings)
    companies_df, mapping_df, company_stats = clean_company_reference(settings, registry)
    comp_sources = [p for k, p in key_paths.items() if k in ("companies_clean", "psx_companies_directory", "stock_sectors") and p.is_file()]
    clean_writer.write_dataframe(
        companies_df, "company_registry_canonical", comp_sources,
        cleaning_config={"historical_renames_included": True},
        original_row_count=company_stats["total_canonical_companies"],
        known_limitations=[f"{company_stats['companies_missing_full_name']} non-KSE100 tickers lack full legal names in source metadata."],
        allow_overwrite=allow_overwrite,
    )
    clean_writer.write_dataframe(
        mapping_df, "ticker_mapping_table", comp_sources,
        cleaning_config={"historical_effective_dates_tracked": True},
        original_row_count=len(mapping_df),
        allow_overwrite=allow_overwrite,
    )
    print(f"  Canonical companies: {company_stats['total_canonical_companies']} | Historical mappings: {company_stats['historical_ticker_mappings']}")

    # PHASE 3: Historical PSX Market Data Cleaning
    print("\n=== [Phase 3] Cleaning & Validating Historical PSX Market Data (OHLCV & Indices) ===")
    verified_calendar = load_verified_psx_calendar(settings)
    idx_clean, idx_quar, idx_stats = clean_market_indices(settings)
    mkt_clean, mkt_quar, mkt_conflicts, mkt_stats = build_clean_kse100_true_ohlcv(registry, verified_calendar, settings)
    mkt_val = validate_market_ohlcv(mkt_clean)

    mkt_sources = [p for k, p in key_paths.items() if k in ("market_indices_clean", "stock_prices_clean") and p.is_file()]
    clean_writer.write_dataframe(
        idx_clean, "market_indices_kse100_cleaned", mkt_sources,
        cleaning_config={"verified_calendar_sessions": len(verified_calendar)},
        original_row_count=idx_stats.get("original_rows", 0),
        quarantined_row_count=idx_stats.get("quarantined_rows", 0),
        duplicate_count=idx_stats.get("exact_duplicates_removed", 0),
        allow_overwrite=allow_overwrite,
    )
    clean_writer.write_dataframe(
        mkt_clean, "market_ohlcv_kse100_cleaned", mkt_sources,
        cleaning_config={"true_ohlcv_preferred": True, "corrupt_adj_preserved_raw": True},
        original_row_count=mkt_stats["original_rows"],
        quarantined_row_count=mkt_stats["quarantined_rows"] + mkt_stats["conflicting_ticker_date_rows_quarantined"],
        duplicate_count=mkt_stats["exact_duplicates_removed"],
        known_limitations=[
            "Adjusted prices are NOT fabricated; raw prices preserved where adj_factor is unverified or corrupt.",
            f"Detected {mkt_stats['cross_source_close_discrepancies_gt_2pct']} cross-source close discrepancies >2% vs close-only stock_prices_clean.csv (preserved in conflicts report).",
        ],
        allow_overwrite=allow_overwrite,
    )
    if not mkt_quar.empty:
        quar_writer.write_dataframe(mkt_quar, "market_ohlcv_quarantined", mkt_sources, {}, len(mkt_quar), allow_overwrite=allow_overwrite)
    if not mkt_conflicts.empty:
        quar_writer.write_dataframe(mkt_conflicts, "market_ohlcv_conflicts", mkt_sources, {}, len(mkt_conflicts), allow_overwrite=allow_overwrite)
    print(
        f"  KSE-100 True OHLCV: orig={mkt_stats['original_rows']:,} -> clean={mkt_stats['cleaned_rows']:,} | "
        f"quarantined={mkt_stats['quarantined_rows']:,} | dups={mkt_stats['exact_duplicates_removed']:,} | "
        f"cross-src conflicts={mkt_stats['cross_source_close_discrepancies_gt_2pct']:,}"
    )

    # PHASE 4: Technical Indicator Audit & Clean Recomputed Features
    print("\n=== [Phase 4] Auditing Existing Technical Indicators & Extracting Leak-Free Features ===")
    tech_features_df, tech_report = clean_and_validate_technicals(mkt_clean, settings)
    tech_feat_val = validate_feature_table(
        tech_features_df, TECHNICAL_FEATURE_COLUMNS, ["effective_ticker", "trading_date"], "technical_features"
    )
    feat_writer.write_dataframe(
        tech_features_df, "technical_features_cleaned", mkt_sources,
        cleaning_config={"strictly_causal": True, "warmup_nans_preserved": True},
        original_row_count=len(mkt_clean),
        known_limitations=["First 19/49/199 trading days per ticker preserve legitimate warm-up NaNs."],
        allow_overwrite=allow_overwrite,
    )
    print(
        f"  Existing dataset warm-up violations: {tech_report['existing_technical_dataset_audit'].get('warmup_nan_violations')} | "
        f"Module 0 warm-up violations: {tech_report['module0_recomputed_technical_audit'].get('warmup_nan_violations')} | "
        f"Leakage test passed: {tech_report['perturbation_future_leakage_test']['passed']}"
    )

    # PHASE 5: Fundamental Financial Statements Cleaning & PIT Extraction
    print("\n=== [Phase 5] Cleaning Fundamental Financial Statements & Enforcing PIT Availability ===")
    fund_clean, ratios_clean, fund_quar, fund_stats = clean_all_fundamentals(registry, settings)
    fund_val = validate_fundamentals(fund_clean, balance_sheet_tol=settings.fundamental_balance_sheet_tol_pct)
    pit_fund_features = extract_pit_fundamental_features(fund_clean)
    fund_feat_val = validate_feature_table(
        pit_fund_features, FUNDAMENTAL_FEATURE_COLUMNS, ["original_ticker", "period_end_date", "publication_date"], "pit_fundamental_features"
    )
    fund_sources = [p for k, p in key_paths.items() if "fundamental" in k or "financial_statements" in k]
    clean_writer.write_dataframe(
        fund_clean, "fundamentals_statements_cleaned", fund_sources,
        cleaning_config={"unit_standardized_to": "PKR_MILLIONS", "sbp_mismatch_quarantined": True},
        original_row_count=fund_stats["total_original_statement_rows"],
        quarantined_row_count=fund_stats["quarantined_statement_rows"],
        duplicate_count=fund_stats["duplicate_statement_rows_removed"],
        known_limitations=[
            f"Only {fund_stats['pit_eligible_verified_rows']}/{fund_stats['cleaned_statement_rows']} statement rows have verified publication timestamps.",
            "Remaining rows have availability_status=UNKNOWN or UNVERIFIED_ESTIMATE and are excluded from strict PIT features.",
        ],
        allow_overwrite=allow_overwrite,
    )
    if not ratios_clean.empty:
        clean_writer.write_dataframe(
            ratios_clean, "fundamentals_ratios_cleaned", fund_sources,
            cleaning_config={"pit_eligible": False},
            original_row_count=fund_stats["ratios_original_rows"],
            known_limitations=["Annual ratios lack verified publication timestamps; excluded from strict PIT ML."],
            allow_overwrite=allow_overwrite,
        )
    if not fund_quar.empty:
        quar_writer.write_dataframe(fund_quar, "fundamentals_quarantined", fund_sources, {}, len(fund_quar), allow_overwrite=allow_overwrite)
    if not pit_fund_features.empty:
        feat_writer.write_dataframe(
            pit_fund_features, "fundamental_features_pit_only", fund_sources,
            cleaning_config={"strictly_verified_publication_timestamps_only": True},
            original_row_count=fund_stats["cleaned_statement_rows"],
            allow_overwrite=allow_overwrite,
        )
    print(
        f"  Fundamentals: orig={fund_stats['total_original_statement_rows']:,} -> clean={fund_stats['cleaned_statement_rows']:,} | "
        f"quarantined={fund_stats['quarantined_statement_rows']:,} | PIT-verified={fund_stats['pit_eligible_verified_rows']:,}"
    )

    # PHASE 7: Independent News Data Quality & Metadata Features (ZERO sentiment inference!)
    print("\n=== [Phase 7] Cleaning & Deduplicating News Corpus (Zero Sentiment Inference) ===")
    news_clean, news_quar, news_dup_map, news_stats = clean_all_repository_news(settings)
    news_val = validate_cleaned_news(news_clean)
    mkt_news_meta, comp_news_meta, news_meta_stats = extract_news_metadata_features(
        news_clean,
        module2_processed_parquet=key_paths.get("module2_processed_news"),
        utc_offset=settings.utc_offset,
        market_close_pkt=settings.psx_market_close_pkt,
    )
    news_sources = [p for k, p in key_paths.items() if "news" in k and p.is_file()]
    clean_writer.write_dataframe(
        news_clean, "news_cleaned", news_sources,
        cleaning_config={"sentiment_inference_performed": False, "jaccard_threshold": settings.news_near_dup_jaccard},
        original_row_count=news_stats["original_rows"],
        quarantined_row_count=news_stats["quarantined_rows"],
        duplicate_count=news_stats["exact_duplicates"] + news_stats["near_duplicate_syndicated"],
        known_limitations=[
            f"{news_val['headline_only_pct']}% of cleaned news rows are HEADLINE_ONLY.",
            "Date-only archive records default to 00:00:00+05:00 with timestamp_precision='DATE_ONLY'.",
        ],
        allow_overwrite=allow_overwrite,
    )
    if not news_dup_map.empty:
        clean_writer.write_dataframe(news_dup_map, "news_duplicate_mapping", news_sources, {}, len(news_dup_map), allow_overwrite=allow_overwrite)
    if not news_quar.empty:
        quar_writer.write_dataframe(news_quar, "news_quarantined", news_sources, {}, len(news_quar), allow_overwrite=allow_overwrite)
    if not mkt_news_meta.empty:
        feat_writer.write_dataframe(mkt_news_meta, "news_metadata_features_market", news_sources, {"no_sentiment_generated": True}, len(mkt_news_meta), allow_overwrite=allow_overwrite)
    if not comp_news_meta.empty:
        feat_writer.write_dataframe(comp_news_meta, "news_metadata_features_company", news_sources, {"no_sentiment_generated": True}, len(comp_news_meta), allow_overwrite=allow_overwrite)
    print(
        f"  News: orig={news_stats['original_rows']:,} -> clean={news_stats['cleaned_total_rows']:,} "
        f"(canonical={news_stats['canonical_unique_clusters']:,}, dups={news_stats['exact_duplicates']+news_stats['near_duplicate_syndicated']:,}, "
        f"quarantined={news_stats['quarantined_rows']:,})"
    )

    # PHASE 8: Outlier & Anomaly Classification (Market, Fundamental, News)
    print("\n=== [Phase 8] Classifying Market, Fundamental & News Anomalies ===")
    payouts_df = pd.read_csv(key_paths["kse100_corporate_payouts"], low_memory=False) if "kse100_corporate_payouts" in key_paths else None
    mkt_anom_df, mkt_anom_summary = detect_market_anomalies(
        mkt_clean, payouts_df,
        return_flag_threshold=settings.market_daily_return_flag_pct,
        extreme_error_threshold=settings.market_extreme_return_error_pct,
        volume_spike_ratio=settings.market_volume_spike_ratio,
    )
    fund_anom_df, fund_anom_summary = detect_fundamental_anomalies(
        fund_clean, ratios_clean, balance_sheet_tol=settings.fundamental_balance_sheet_tol_pct
    )
    news_anom_df, news_anom_summary = detect_news_anomalies(news_clean)

    if not mkt_anom_df.empty:
        quar_writer.write_dataframe(mkt_anom_df, "market_anomalies_classified", mkt_sources, {}, len(mkt_anom_df), allow_overwrite=allow_overwrite)
    if not fund_anom_df.empty:
        quar_writer.write_dataframe(fund_anom_df, "fundamental_anomalies_classified", fund_sources, {}, len(fund_anom_df), allow_overwrite=allow_overwrite)
    if not news_anom_df.empty:
        quar_writer.write_dataframe(news_anom_df, "news_anomalies_classified", news_sources, {}, len(news_anom_df), allow_overwrite=allow_overwrite)
    print(
        f"  Anomalies flagged: Market={mkt_anom_summary['total_anomalies_flagged']:,} ({mkt_anom_summary['by_classification']}), "
        f"Fundamentals={fund_anom_summary['total_anomalies_flagged']:,}, News={news_anom_summary['total_anomalies_flagged']:,}"
    )

    # PHASE 10: Cross-Dataset Point-in-Time Feature Alignment & Lineage Validation
    print("\n=== [Phase 10] Building Strict Point-in-Time Aligned Feature View ===")
    aligned_df, align_stats = build_aligned_pit_feature_view(
        tech_features_df, pit_fund_features, comp_news_meta, mkt_news_meta
    )
    cross_val = validate_cross_dataset_integrity(registry, mkt_clean, fund_clean, news_clean, aligned_df, settings)
    feat_writer.write_dataframe(
        aligned_df, "aligned_pit_feature_view", mkt_sources + fund_sources + news_sources,
        cleaning_config={"strict_pit_rule": "available_from_timestamp <= prediction_timestamp"},
        original_row_count=len(mkt_clean),
        known_limitations=[
            f"Only {align_stats['rows_with_verified_pit_fundamental']:,}/{align_stats['aligned_rows']:,} market-day rows have verified-publication-date fundamentals attached (unverified SBP/historical reports excluded to prevent leakage).",
        ],
        allow_overwrite=allow_overwrite,
    )
    print(
        f"  Aligned PIT rows={align_stats['aligned_rows']:,} | PIT leakage passed={align_stats['pit_leakage_audit']['passed']} | "
        f"Verified PIT fundamental coverage={align_stats['rows_with_verified_pit_fundamental']:,} rows"
    )

    # PHASE 11: Quality Scorecards, Quality Gates & Before-and-After Comparison Tables
    print("\n=== [Phase 11] Computing Quality Scorecards & Verifying Original Source Preservation ===")
    scorecards: List[DatasetQualityScorecard] = [
        evaluate_dataset_quality(
            dataset_name="market_ohlcv_kse100_cleaned",
            completeness=1.0 - float(mkt_clean[["open", "high", "low", "close", "volume"]].isna().mean().mean()),
            validity=1.0 if mkt_val["passed"] else 0.0,
            uniqueness=1.0 if mkt_val["duplicate_ticker_date_keys"] == 0 else 0.0,
            consistency=1.0 - (mkt_stats["non_calendar_day_rows"] / max(len(mkt_clean), 1)),
            timeliness=1.0,
            referential_integrity=1.0 if len(cross_val["referential_integrity"]["market_unmapped_tickers"]) == 0 else 0.5,
            pit_eligibility=1.0,
            critical_failures=mkt_val["critical_failures"],
            warnings=(
                [f"{mkt_stats['cross_source_close_discrepancies_gt_2pct']} cross-source close discrepancies >2% vs stock_prices_clean.csv logged in conflicts table."]
                if mkt_stats["cross_source_close_discrepancies_gt_2pct"] > 0 else []
            ),
        ),
        evaluate_dataset_quality(
            dataset_name="technical_features_cleaned",
            completeness=1.0 - tech_feat_val["mean_missing_pct"] / 100.0,
            validity=1.0 if tech_report["module0_recomputed_technical_audit"]["passed"] else 0.0,
            uniqueness=1.0 if tech_feat_val["duplicate_key_rows"] == 0 else 0.0,
            consistency=1.0 if tech_report["perturbation_future_leakage_test"]["passed"] else 0.0,
            timeliness=1.0,
            referential_integrity=1.0,
            pit_eligibility=1.0 if tech_report["perturbation_future_leakage_test"]["passed"] else 0.0,
            critical_failures=(
                [] if tech_report["perturbation_future_leakage_test"]["passed"] else ["Future leakage detected in technical features"]
            ) + tech_report["module0_recomputed_technical_audit"]["issues"],
            warnings=[
                f"Existing source `psx_technical_indicators_dataset.csv` had warm-up violations {tech_report['existing_technical_dataset_audit'].get('warmup_nan_violations')}; remediated in Module 0 recomputed table."
            ],
        ),
        evaluate_dataset_quality(
            dataset_name="fundamentals_statements_cleaned",
            completeness=1.0 - float(fund_clean[["revenue_pkr_millions", "net_income_pkr_millions", "total_assets_pkr_millions"]].isna().mean().mean()) if not fund_clean.empty else 0.0,
            validity=1.0 if fund_val["passed"] else 0.0,
            uniqueness=1.0,
            consistency=1.0 - (fund_val["balance_sheet_identity_mismatches_gt_2pct"] / max(fund_val["balance_sheet_complete_rows"], 1)),
            timeliness=0.95,
            referential_integrity=1.0 if len(cross_val["referential_integrity"]["fundamentals_unmapped_tickers"]) == 0 else 0.5,
            pit_eligibility=fund_stats["pit_eligible_verified_rows"] / max(fund_stats["cleaned_statement_rows"], 1),
            critical_failures=fund_val["critical_failures"],
            warnings=[
                f"Only {fund_stats['pit_eligible_verified_rows']}/{fund_stats['cleaned_statement_rows']} statement rows have verified publication timestamps; unverified rows excluded from strict PIT features.",
                f"Quarantined {fund_stats['quarantined_statement_rows']} erroneous rows (SBP entity mismatches & empty shells).",
            ],
        ),
        evaluate_dataset_quality(
            dataset_name="news_cleaned",
            completeness=1.0 - float(news_clean[["clean_headline", "publication_timestamp", "source"]].isna().mean().mean()),
            validity=1.0 if news_val["passed"] else 0.0,
            uniqueness=news_stats["canonical_unique_clusters"] / max(news_stats["cleaned_total_rows"], 1),
            consistency=1.0,
            timeliness=1.0,
            referential_integrity=1.0,
            pit_eligibility=news_stats["pit_eligible_rows"] / max(news_stats["cleaned_total_rows"], 1),
            critical_failures=news_val["critical_failures"],
            warnings=[f"{news_val['headline_only_pct']}% of articles are HEADLINE_ONLY (body text unavailable in scraped sitemap archives)."],
        ),
        evaluate_dataset_quality(
            dataset_name="aligned_pit_feature_view",
            completeness=1.0 - float(aligned_df[["close", "rsi_14", "macd_line"]].isna().mean().mean()) if not aligned_df.empty else 0.0,
            validity=1.0 if align_stats["pit_leakage_audit"]["passed"] else 0.0,
            uniqueness=1.0,
            consistency=1.0 if cross_val["referential_integrity"]["referential_integrity_passed"] else 0.5,
            timeliness=1.0,
            referential_integrity=1.0 if cross_val["referential_integrity"]["referential_integrity_passed"] else 0.5,
            pit_eligibility=1.0 if align_stats["pit_leakage_audit"]["passed"] else 0.0,
            critical_failures=[] if align_stats["pit_leakage_audit"]["passed"] else ["PIT leakage violation in aligned view"],
            warnings=[
                f"Verified PIT fundamental features cover {align_stats['rows_with_verified_pit_fundamental']:,}/{align_stats['aligned_rows']:,} market-day rows until additional official filing dates are verified."
            ],
        ),
    ]

    comparisons = [
        {
            "title": "Category A — Historical PSX Market OHLCV (KSE-100 True OHLCV)",
            "rows": [
                {"metric": "Total rows", "before": f"{mkt_stats['original_rows']:,}", "after": f"{mkt_stats['cleaned_rows']:,}", "disposition": "Standardized & validated"},
                {"metric": "Exact duplicate rows", "before": f"{mkt_stats['exact_duplicates_removed']:,}", "after": "0", "disposition": "Deduplicated (1 canonical kept)"},
                {"metric": "Invalid OHLCV / filename-symbol rows", "before": f"{mkt_stats['quarantined_rows']:,}", "after": "0", "disposition": "Quarantined with source & reason"},
                {"metric": "Conflicting ticker-date rows", "before": f"{mkt_stats['conflicting_ticker_date_rows_quarantined']:,}", "after": "0", "disposition": "Quarantined to conflicts table"},
                {"metric": "Flagged market anomalies", "before": f"{mkt_anom_summary['total_anomalies_flagged']:,}", "after": f"{mkt_anom_summary['by_classification']}", "disposition": "Classified, NOT blindly deleted"},
                {"metric": "Point-in-time eligible rows", "before": "Timezone-naive", "after": f"{mkt_stats['cleaned_rows']:,}", "disposition": "Tagged POST_CLOSE (+05:00)"},
            ],
        },
        {
            "title": "Category B — Technical Indicators",
            "rows": [
                {"metric": "Warm-up NaN violations (SMA20/50/200)", "before": str(tech_report["existing_technical_dataset_audit"].get("warmup_nan_violations")), "after": str(tech_report["module0_recomputed_technical_audit"].get("warmup_nan_violations")), "disposition": "Corrected in Module 0 recomputed table"},
                {"metric": "Infinite values", "before": str(tech_report["existing_technical_dataset_audit"].get("infinite_values")), "after": str(tech_report["module0_recomputed_technical_audit"].get("infinite_values")), "disposition": "Verified zero infinities"},
                {"metric": "Future-price leakage test", "before": "Unverified", "after": f"PASSED={tech_report['perturbation_future_leakage_test']['passed']}", "disposition": "Perturbation-verified strictly causal"},
            ],
        },
        {
            "title": "Category C — Fundamental Financial Statements",
            "rows": [
                {"metric": "Total statement rows", "before": f"{fund_stats['total_original_statement_rows']:,}", "after": f"{fund_stats['cleaned_statement_rows']:,}", "disposition": "Standardized to PKR_MILLIONS"},
                {"metric": "Duplicate statement rows", "before": f"{fund_stats['duplicate_statement_rows_removed']:,}", "after": "0", "disposition": "Deduplicated keeping verified provenance"},
                {"metric": "Invalid / SBP-misattributed / empty shells", "before": f"{fund_stats['quarantined_statement_rows']:,}", "after": "0", "disposition": "Quarantined (e.g. ABL vs S.G. Allied Businesses)"},
                {"metric": "Point-in-time eligible (verified pub date)", "before": "Mixed / unseparated", "after": f"{fund_stats['pit_eligible_verified_rows']:,}", "disposition": "Isolated into strict PIT feature table"},
            ],
        },
        {
            "title": "Category D — Financial News Corpus",
            "rows": [
                {"metric": "Total raw news rows", "before": f"{news_stats['original_rows']:,}", "after": f"{news_stats['cleaned_total_rows']:,}", "disposition": "Cleaned preserving financial tokens"},
                {"metric": "Invalid / boilerplate / empty rows", "before": f"{news_stats['quarantined_rows']:,}", "after": "0", "disposition": "Quarantined"},
                {"metric": "Exact + near-duplicate syndicated rows", "before": f"{news_stats['exact_duplicates'] + news_stats['near_duplicate_syndicated']:,}", "after": f"{news_stats['canonical_unique_clusters']:,} canonical clusters", "disposition": "Mapped in news_duplicate_mapping.parquet"},
                {"metric": "Point-in-time eligible rows", "before": "Mixed / naive dates", "after": f"{news_stats['pit_eligible_rows']:,}", "disposition": "Normalized to PKT (+05:00)"},
            ],
        },
    ]

    before_after_md = render_before_after_markdown(
        comparisons, scorecards, settings.reports_dir / "before_and_after_comparison.md"
    )

    # Verify original read-only sources are 100% bit-for-bit unchanged
    source_check = verify_source_manifest_unchanged(before_manifest)

    full_summary: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_version,
        "elapsed_seconds": round(time.time() - t0, 2),
        "source_preservation_verification": source_check,
        "inventory_totals": inventory["repository_scan_totals"],
        "company_registry_stats": company_stats,
        "market_indices_stats": idx_stats,
        "market_ohlcv_stats": mkt_stats,
        "market_validation": mkt_val,
        "market_anomalies": mkt_anom_summary,
        "technical_report": tech_report,
        "technical_feature_validation": tech_feat_val,
        "fundamental_stats": fund_stats,
        "fundamental_validation": fund_val,
        "fundamental_feature_validation": fund_feat_val,
        "fundamental_anomalies": fund_anom_summary,
        "news_stats": news_stats,
        "news_validation": news_val,
        "news_anomalies": news_anom_summary,
        "news_metadata_features_stats": news_meta_stats,
        "alignment_stats": align_stats,
        "cross_dataset_validation": cross_val,
        "quality_scorecards": [sc.to_dict() for sc in scorecards],
        "before_after_report_path": str(before_after_md),
    }

    summary_json = settings.metrics_dir / "module0_quality_summary.json"
    summary_json.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

    print(f"\n=== Module 0 Completed in {full_summary['elapsed_seconds']}s ===")
    print(f"  All Original Sources Bit-for-Bit Unchanged: {source_check['all_sources_preserved']} ({source_check['checked_files']} files verified)")
    print(f"  Quality Summary JSON : {summary_json}")
    print(f"  Before/After Report  : {before_after_md}")
    return full_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="InvestOPak Module 0 — Complete Data Cleaning, Validation & Feature Preparation")
    parser.add_argument("--version", default="v1.0.0", help="Immutable output dataset version (e.g., v1.0.0)")
    parser.add_argument("--allow-overwrite", action="store_true", help="Explicitly allow overwriting an existing version directory")
    args = parser.parse_args()
    run_module0_pipeline(dataset_version=args.version, allow_overwrite=args.allow_overwrite)


if __name__ == "__main__":
    main()
