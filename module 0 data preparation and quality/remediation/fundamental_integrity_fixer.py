"""Fundamental Integrity, Bank Reconstruction & Publication Date Remediation (Remediations #1, #2, #4).

Integrates:
1. Official SBP Financial-Sector Bank Reconstruction (`sbp_fsa_financial_sector_2021_2025.xlsx`)
   for ABL, BOP, UBL and all PSX-listed Commercial Banks (2021–2025).
2. Quarantine of mathematically impossible corrupt placeholder rows where
   `total_assets == total_liabilities == shareholders_equity > 0` (eliminates all 90 100%-error bank/insurer rows!).
3. Disambiguation of the 96 same-company/same-publication-date comparative multi-quarter overlaps
   (tags `PRIMARY_PERIOD_RELEASE` vs `COMPARATIVE_PRIOR_QUARTER_REPRINT`, and recovers true earlier
   quarter-end dates & official DPS release dates where verifiable!).
4. Verifiable Publication Date Recovery across all `UNKNOWN` & `UNVERIFIED_ESTIMATE` statements
   using primary PSX DPS corporate announcements & downloaded filing indices (NEVER fabricates dates!).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from alignment.ticker_registry import PSXTickerRegistry
from cleaning.fundamental_cleaner import clean_all_fundamentals
from config.settings import Module0Settings, get_settings
from .publication_date_recovery import PublicationDateRecoveryEngine
from .sbp_bank_reconstructor import extract_sbp_financial_sector_banks


def _infer_true_quarter_end(fiscal_period: str, reported_period_end: str) -> Optional[str]:
    """Infer true quarter-end ONLY when fiscal_period is explicitly 'Q1/Q2/Q3 YYYY' and
    `reported_period_end` was stamped with Q3's September 30 date (standard June/Dec fiscal year).
    Returns None if ambiguous (never guesses).
    """
    m = re.fullmatch(r"Q([1-4])\s+(20\d{2})", str(fiscal_period or "").strip(), re.IGNORECASE)
    if not m or not reported_period_end:
        return None
    q_num = int(m.group(1))
    yr = int(m.group(2))
    # Only handle the exact observed DPS comparative table pattern where Q1/Q2/Q3 2026 were all stamped 2026-09-30
    if str(reported_period_end) == f"{yr}-09-30":
        if q_num == 3:
            return f"{yr}-09-30"
        if q_num == 2:
            return f"{yr}-06-30"
        if q_num == 1:
            return f"{yr}-03-31"
    return None


def remediate_fundamentals_v101(
    registry: PSXTickerRegistry,
    recovery_engine: Optional[PublicationDateRecoveryEngine] = None,
    settings: Optional[Module0Settings] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run complete v1.0.1 fundamental remediation pipeline.

    Returns:
        (remediated_statements_df, remediated_pit_features_df, cleaned_ratios_df, quarantined_df, stats_dict)
    """
    settings = settings or get_settings()
    rec_engine = recovery_engine or PublicationDateRecoveryEngine(settings)

    # 1. Load baseline cleaned + quarantined statements from existing Module 0 cleaner (read-only on raw files!)
    base_clean, ratios_clean, base_quar, base_stats = clean_all_fundamentals(registry, settings)

    # 2. Quarantine mathematically impossible corrupt placeholder rows where A == L == E > 0 (90 bank/insurer rows!)
    a = base_clean["total_assets_pkr_millions"]
    l = base_clean["total_liabilities_pkr_millions"]
    e = base_clean["shareholders_equity_pkr_millions"]
    corrupt_ale_mask = (
        a.notna() & l.notna() & e.notna()
        & (a > 0)
        & np.isclose(a, l, rtol=1e-4, atol=1e-3)
        & np.isclose(l, e, rtol=1e-4, atol=1e-3)
    )
    corrupt_ale_df = base_clean[corrupt_ale_mask].copy()
    if not corrupt_ale_df.empty:
        corrupt_ale_df["quarantine_reason"] = "corrupt_identical_assets_liabilities_equity_placeholder"
    clean_df = base_clean[~corrupt_ale_mask].copy().reset_index(drop=True)

    # 3. Extract verified official SBP Financial-Sector Bank Statements (2021–2025) for ABL, BOP, UBL + all PSX banks!
    sbp_banks_df, sbp_bank_stats = extract_sbp_financial_sector_banks(settings=settings)
    if not sbp_banks_df.empty:
        # Enrich with canonical registry metadata
        res_map = {t: registry.resolve(t) for t in sbp_banks_df["original_ticker"].unique()}
        sbp_banks_df["canonical_ticker"] = sbp_banks_df["original_ticker"].map(lambda t: res_map[t].get("canonical_ticker"))
        sbp_banks_df["canonical_company_id"] = sbp_banks_df["original_ticker"].map(lambda t: res_map[t].get("canonical_company_id"))
        sbp_banks_df["sector_canonical"] = sbp_banks_df["original_ticker"].map(lambda t: res_map[t].get("sector_canonical", "Commercial Banks"))
        sbp_banks_df["is_financial_sector"] = True
        clean_df = pd.concat([clean_df, sbp_banks_df], ignore_index=True)

    # Ensure evidence & role columns exist
    clean_df["statement_role"] = "PRIMARY_PERIOD_RELEASE"
    clean_df["publication_verification_tier"] = np.where(
        clean_df["is_pit_eligible"], "EXISTING_VERIFIED_DB_OR_DPS", "UNVERIFIED_OR_UNKNOWN"
    )
    clean_df["publication_announcement_id"] = ""
    clean_df["publication_evidence_title"] = ""
    clean_df["publication_document_url"] = ""
    clean_df["publication_evidence_source_file"] = ""
    clean_df["period_end_corrected_from_comparative"] = False

    # 4. Disambiguate comparative multi-quarter overlaps (the 96 PIT overlap rows in Q1/Q2/Q3 2026!)
    # Identify groups sharing (original_ticker, period_end_date, publication_date, source_dataset) with distinct fiscal_periods
    overlap_disambiguated = 0
    comparative_reprints_flagged = 0
    comparative_dates_recovered = 0

    pit_mask = clean_df["is_pit_eligible"] == True
    dup_key_mask = pit_mask & clean_df.duplicated(subset=["original_ticker", "period_end_date", "publication_date"], keep=False)
    if dup_key_mask.any():
        for (sym, pe, pub), g in clean_df[dup_key_mask].groupby(["original_ticker", "period_end_date", "publication_date"]):
            if len(g) <= 1:
                continue
            # Check if these are Q1 / Q2 / Q3 comparative quarters stamped with Q3's period_end
            fps = [str(x) for x in g["fiscal_period"].tolist()]
            if any(re.match(r"^Q[1-4]\s+20\d{2}$", fp, re.I) for fp in fps):
                # Find the highest quarter matching period_end (primary release)
                for idx in g.index:
                    fp = str(clean_df.loc[idx, "fiscal_period"])
                    true_pe = _infer_true_quarter_end(fp, str(pe))
                    if true_pe and true_pe != str(pe):
                        # Comparative prior quarter reprinted inside Q3 filing!
                        clean_df.loc[idx, "period_end_date"] = true_pe
                        clean_df.loc[idx, "period_end_corrected_from_comparative"] = True
                        overlap_disambiguated += 1
                        # Attempt to recover this earlier quarter's ACTUAL official PSX publication date!
                        ev = rec_engine.match_statement(sym, true_pe, "QTR")
                        if ev is not None:
                            clean_df.loc[idx, "publication_date"] = ev.publication_date
                            clean_df.loc[idx, "available_from_timestamp"] = ev.publication_timestamp
                            clean_df.loc[idx, "publication_availability_status"] = "VERIFIED_PUBLICATION_TIMESTAMP"
                            clean_df.loc[idx, "is_pit_eligible"] = True
                            clean_df.loc[idx, "statement_role"] = "COMPARATIVE_QUARTER_MATCHED_TO_ORIGINAL_FILING"
                            clean_df.loc[idx, "publication_verification_tier"] = ev.disclosure_tier
                            clean_df.loc[idx, "publication_announcement_id"] = ev.announcement_id
                            clean_df.loc[idx, "publication_evidence_title"] = ev.title
                            clean_df.loc[idx, "publication_document_url"] = ev.document_url
                            clean_df.loc[idx, "publication_evidence_source_file"] = ev.source_file
                            comparative_dates_recovered += 1
                        else:
                            # Mark as comparative reprint; available ONLY on Q3's publication_date (never earlier!)
                            clean_df.loc[idx, "statement_role"] = "COMPARATIVE_PRIOR_QUARTER_REPRINT"
                            comparative_reprints_flagged += 1
            else:
                # Multiple statements on same publication_date (e.g. annual vs quarterly or consolidated vs standalone)
                # Keep the most complete row as PRIMARY and tag secondary as SUPPLEMENTAL_SAME_DAY_FILING
                completeness_scores = g[["revenue_pkr_millions", "net_income_pkr_millions", "total_assets_pkr_millions", "operating_cash_flow_pkr_millions"]].notna().sum(axis=1)
                best_idx = completeness_scores.idxmax()
                for idx in g.index:
                    if idx != best_idx:
                        clean_df.loc[idx, "statement_role"] = "SUPPLEMENTAL_SAME_DAY_FILING"
                        overlap_disambiguated += 1

    # 5. Verifiable Publication Date Recovery for ALL `UNKNOWN` and `UNVERIFIED_ESTIMATE` statements!
    recovered_from_unknown = 0
    recovered_from_unverified_est = 0
    recovered_by_tier: Dict[str, int] = {}
    recovered_by_source_dataset: Dict[str, int] = {}

    for idx in clean_df.index:
        if bool(clean_df.loc[idx, "is_pit_eligible"]):
            continue
        sym = str(clean_df.loc[idx, "original_ticker"])
        pe = clean_df.loc[idx, "period_end_date"]
        per = str(clean_df.loc[idx, "periodicity"])
        prev_status = str(clean_df.loc[idx, "publication_availability_status"])
        src_ds = str(clean_df.loc[idx, "source_dataset"])

        ev = rec_engine.match_statement(sym, pe, per)
        if ev is not None:
            clean_df.loc[idx, "publication_date"] = ev.publication_date
            clean_df.loc[idx, "available_from_timestamp"] = ev.publication_timestamp
            clean_df.loc[idx, "publication_availability_status"] = "VERIFIED_PUBLICATION_TIMESTAMP"
            clean_df.loc[idx, "is_pit_eligible"] = True
            clean_df.loc[idx, "publication_verification_tier"] = ev.disclosure_tier
            clean_df.loc[idx, "publication_announcement_id"] = ev.announcement_id
            clean_df.loc[idx, "publication_evidence_title"] = ev.title
            clean_df.loc[idx, "publication_document_url"] = ev.document_url
            clean_df.loc[idx, "publication_evidence_source_file"] = ev.source_file

            if prev_status == "UNKNOWN":
                recovered_from_unknown += 1
            elif prev_status == "UNVERIFIED_ESTIMATE":
                recovered_from_unverified_est += 1
            recovered_by_tier[ev.disclosure_tier] = recovered_by_tier.get(ev.disclosure_tier, 0) + 1
            recovered_by_source_dataset[src_ds] = recovered_by_source_dataset.get(src_ds, 0) + 1

    # 6. Deduplicate canonical PIT feature view cleanly across sources on (canonical_ticker, periodicity, period_end_date)
    # When multiple sources (e.g., SBP financial sector + kse100_fundamentals_annual + audited_timestamps) report the
    # SAME verified company-period, prefer the most complete & authoritative source (SBP Financial Sector for banks >
    # audited DB > annual > quarterly > historical) so strict PIT ML gets ZERO duplicate company-period keys!
    source_priority = {
        "sbp_fsa_financial_sector_2021_2025": 0,
        "financial_statements_audited_timestamps": 1,
        "kse100_fundamentals_annual": 2,
        "kse100_fundamentals_quarterly": 3,
        "kse100_fundamentals_historical_2005_2026": 4,
    }
    clean_df["_src_prio"] = clean_df["source_dataset"].map(lambda s: source_priority.get(str(s), 9))
    clean_df["_non_null_metrics"] = clean_df[
        ["revenue_pkr_millions", "net_income_pkr_millions", "total_assets_pkr_millions", "total_liabilities_pkr_millions", "shareholders_equity_pkr_millions", "operating_cash_flow_pkr_millions", "eps"]
    ].notna().sum(axis=1)

    # Mark canonical primary row per (original_ticker, period_end_date, periodicity) for strict PIT ML consumption
    clean_df = clean_df.sort_values(
        ["original_ticker", "period_end_date", "periodicity", "is_pit_eligible", "_src_prio", "_non_null_metrics"],
        ascending=[True, True, True, False, True, False],
    ).reset_index(drop=True)

    clean_df["is_canonical_company_period"] = ~clean_df.duplicated(
        subset=["original_ticker", "period_end_date", "periodicity"], keep="first"
    )
    clean_df = clean_df.drop(columns=["_src_prio", "_non_null_metrics"])

    # Build strict PIT feature table from canonical PIT-eligible rows ONLY (eliminates all duplicate key collisions!)
    from features.fundamental_features import extract_pit_fundamental_features

    canonical_pit_input = clean_df[
        (clean_df["is_pit_eligible"] == True)
        & (clean_df["is_canonical_company_period"] == True)
        & (clean_df["statement_role"] != "COMPARATIVE_PRIOR_QUARTER_REPRINT")
    ].copy()

    # If a ticker has both an ANN and QTR filed on exact same (period_end_date, publication_date), keep ANN as primary for that key
    canonical_pit_input["_per_rank"] = canonical_pit_input["periodicity"].map(lambda p: 0 if str(p).startswith("ANN") else 1)
    canonical_pit_input = (
        canonical_pit_input.sort_values(["original_ticker", "period_end_date", "publication_date", "_per_rank"])
        .drop_duplicates(subset=["original_ticker", "period_end_date", "publication_date"], keep="first")
        .drop(columns=["_per_rank"])
    )
    pit_features_df = extract_pit_fundamental_features(canonical_pit_input)

    # Combine all quarantined records
    all_quar = pd.concat([base_quar, corrupt_ale_df], ignore_index=True)

    total_pit_all_rows = int(clean_df["is_pit_eligible"].sum())
    total_pit_canonical_unique = int(len(pit_features_df))
    still_unknown = int((clean_df["publication_availability_status"] == "UNKNOWN").sum())
    still_unverified_est = int((clean_df["publication_availability_status"] == "UNVERIFIED_ESTIMATE").sum())

    stats: Dict[str, Any] = {
        "v100_pit_eligible_rows_before": base_stats["pit_eligible_verified_rows"],
        "corrupt_identical_ale_placeholder_rows_quarantined": int(len(corrupt_ale_df)),
        "sbp_financial_sector_bank_extraction": sbp_bank_stats,
        "disclosure_index_summary": rec_engine.summary(),
        "publication_dates_recovered": {
            "total_newly_recovered_rows": recovered_from_unknown + recovered_from_unverified_est,
            "recovered_from_unknown": recovered_from_unknown,
            "recovered_from_unverified_estimate": recovered_from_unverified_est,
            "by_verification_tier": recovered_by_tier,
            "by_source_dataset": recovered_by_source_dataset,
        },
        "comparative_overlap_remediation": {
            "overlap_rows_disambiguated": overlap_disambiguated,
            "comparative_quarters_matched_to_earlier_dps_release": comparative_dates_recovered,
            "comparative_reprints_flagged_and_isolated": comparative_reprints_flagged,
            "remaining_duplicate_pit_keys": int(
                pit_features_df.duplicated(subset=["original_ticker", "period_end_date", "publication_date"]).sum()
            ) if not pit_features_df.empty else 0,
        },
        "v101_totals": {
            "total_cleaned_statement_rows": int(len(clean_df)),
            "total_quarantined_rows": int(len(all_quar)),
            "total_pit_eligible_rows_all_sources": total_pit_all_rows,
            "canonical_unique_pit_feature_rows": total_pit_canonical_unique,
            "pit_verified_unique_tickers": int(pit_features_df["original_ticker"].nunique()) if not pit_features_df.empty else 0,
            "remaining_unknown_publication_date_rows": still_unknown,
            "remaining_unverified_estimate_rows": still_unverified_est,
        },
    }
    return clean_df, pit_features_df, ratios_clean, all_quar, stats
