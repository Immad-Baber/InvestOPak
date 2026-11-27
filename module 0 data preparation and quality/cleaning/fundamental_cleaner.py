"""Category C — Fundamental Financial Statements Cleaning & Standardization (Section 6).

Enforces:
- SBP entity-misattribution quarantine (e.g., Commercial Bank `ABL` mis-mapped to `S.G. Allied Businesses`).
- Empty financial shell row quarantine.
- Explicit monetary unit provenance (`PKR_THOUSANDS` vs `PKR_MILLIONS`) with standardized
  `*_pkr_millions` columns alongside raw preserved values.
- Strict Point-in-Time (PIT) publication availability classification:
  ONLY reports with verified publication timestamps are marked `is_pit_eligible=True`;
  unverified estimates and period-end-only records are preserved with `is_pit_eligible=False`
  and NEVER have publication dates fabricated.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from alignment.ticker_registry import PSXTickerRegistry
from config.settings import Module0Settings, get_settings

MONETARY_COLS = (
    "revenue",
    "gross_profit",
    "operating_profit",
    "profit_before_tax",
    "net_income",
    "total_assets",
    "total_liabilities",
    "shareholders_equity",
    "total_debt",
    "operating_cash_flow",
    "free_cash_flow",
)


def _normalize_single_fundamental_source(
    df: pd.DataFrame,
    source_dataset: str,
    default_unit: str,
    registry: PSXTickerRegistry,
    settings: Module0Settings,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize one fundamental dataset into the canonical Module 0 schema."""
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    work = df.copy()
    low = {str(c).lower(): str(c) for c in work.columns}

    def _num(candidates: Tuple[str, ...]) -> pd.Series:
        for c in candidates:
            if c in low:
                return pd.to_numeric(work[low[c]], errors="coerce")
        return pd.Series(np.nan, index=work.index, dtype=float)

    def _str(candidates: Tuple[str, ...], default: str = "") -> pd.Series:
        for c in candidates:
            if c in low:
                return work[low[c]].fillna("").astype(str).str.strip()
        return pd.Series(default, index=work.index, dtype=object)

    out = pd.DataFrame(index=work.index)
    out["original_ticker"] = _str(("symbol", "ticker")).str.upper()
    out["sbp_organization"] = _str(("sbp_organization", "company_name"))
    out["source_dataset"] = source_dataset
    out["source_provider"] = _str(("source",), default=source_dataset)

    # Periodicity & fiscal period
    raw_per = _str(("periodicity", "statement_type"), default="UNKNOWN").str.upper()
    out["periodicity"] = raw_per.replace({"ANNUAL": "ANN", "QUARTERLY": "QTR", "INCOME": "QTR_OR_INTERIM"})
    out["fiscal_year"] = pd.to_numeric(_str(("fiscal_year",)), errors="coerce")
    out["fiscal_period"] = _str(("fiscal_period", "fiscal_quarter"))
    out["period_end_date"] = pd.to_datetime(_str(("period_end_date", "period_end")), errors="coerce").dt.strftime("%Y-%m-%d")

    # Fill fiscal_year from period_end_date where missing
    missing_fy = out["fiscal_year"].isna() & out["period_end_date"].notna()
    out.loc[missing_fy, "fiscal_year"] = pd.to_datetime(out.loc[missing_fy, "period_end_date"]).dt.year

    # Publication timestamp & strict PIT verification
    pub_raw = _str(("publication_date", "published_at", "filing_date"))
    out["raw_publication_date"] = pub_raw.replace("", np.nan)
    pub_dt = pd.to_datetime(out["raw_publication_date"], errors="coerce")
    out["publication_date"] = pub_dt.dt.strftime("%Y-%m-%d")

    is_ver_col = _str(("is_verified",)).str.lower()
    cert_col = _str(("timestamp_certainty",)).str.lower()

    has_verified_flag = is_ver_col.isin({"true", "1", "yes"})
    has_estimate_flag = cert_col.str.contains("estimate|unverified", na=False) | is_ver_col.isin({"false", "0", "no"})

    # Check publication_date >= period_end_date (cannot publish before period ends!)
    pe_dt = pd.to_datetime(out["period_end_date"], errors="coerce")
    valid_chronology = pub_dt.notna() & pe_dt.notna() & (pub_dt >= pe_dt)

    status = np.where(
        has_verified_flag & valid_chronology,
        "VERIFIED_PUBLICATION_TIMESTAMP",
        np.where(
            pub_dt.notna() & has_estimate_flag,
            "UNVERIFIED_ESTIMATE",
            np.where(pub_dt.notna() & (~valid_chronology), "INVALID_PUBLICATION_BEFORE_PERIOD_END", "UNKNOWN"),
        ),
    )
    out["publication_availability_status"] = status
    out["is_pit_eligible"] = out["publication_availability_status"] == "VERIFIED_PUBLICATION_TIMESTAMP"
    out["available_from_timestamp"] = np.where(
        out["is_pit_eligible"],
        out["publication_date"] + f"T{settings.psx_market_close_pkt}{settings.utc_offset}",
        None,
    )

    # Raw monetary fields
    out["revenue_raw"] = _num(("revenue_sales", "revenue"))
    out["gross_profit_raw"] = _num(("gross_profit",))
    out["operating_profit_raw"] = _num(("operating_profit",))
    out["profit_before_tax_raw"] = _num(("profit_before_tax",))
    out["net_income_raw"] = _num(("net_profit_after_tax", "net_income"))
    out["eps"] = _num(("eps_basic", "eps", "eps_diluted"))
    out["total_assets_raw"] = _num(("total_assets",))
    # Compute total_liabilities if missing from non_current + current liabilities
    tl_direct = _num(("total_liabilities",))
    ncl = _num(("non_current_liabilities",))
    cl = _num(("current_liabilities",))
    tl_sum = ncl.fillna(0.0) + cl.fillna(0.0)
    out["total_liabilities_raw"] = tl_direct.where(tl_direct.notna(), tl_sum.where(ncl.notna() | cl.notna(), np.nan))
    out["shareholders_equity_raw"] = _num(("shareholders_equity", "equity"))
    td_direct = _num(("total_debt",))
    std_d = _num(("short_term_debt",))
    ltd_d = _num(("long_term_debt",))
    td_sum = std_d.fillna(0.0) + ltd_d.fillna(0.0)
    out["total_debt_raw"] = td_direct.where(td_direct.notna(), td_sum.where(std_d.notna() | ltd_d.notna(), np.nan))
    out["operating_cash_flow_raw"] = _num(("operating_cash_flow",))
    out["free_cash_flow_raw"] = _num(("free_cash_flow",))

    # Monetary unit assignment (explicitly source-specific; never guessed silently)
    if source_dataset == "financial_statements_audited_timestamps":
        out["reported_unit"] = np.where(
            out["source_provider"].str.lower().str.contains("postgresql", na=False),
            "PKR_MILLIONS",
            "PKR_THOUSANDS",
        )
    else:
        out["reported_unit"] = default_unit

    scale_to_millions = np.where(out["reported_unit"] == "PKR_THOUSANDS", 1.0 / 1000.0, 1.0)
    for col in MONETARY_COLS:
        out[f"{col}_pkr_millions"] = out[f"{col}_raw"] * scale_to_millions

    # Ratios (preserve as reported if available)
    out["roa_pct_reported"] = _num(("roa_pct", "return_on_assets_pct"))
    out["roe_pct_reported"] = _num(("roe_pct", "return_on_equity_pct"))
    out["net_profit_margin_pct_reported"] = _num(("net_profit_margin_pct",))
    out["current_ratio_reported"] = _num(("current_ratio",))
    out["debt_to_equity_reported"] = _num(("debt_to_equity_ratio", "debt_to_equity_pct"))

    # Ticker resolution & SBP entity mismatch check
    res_cache = {t: registry.resolve(t) for t in out["original_ticker"].unique()}
    out["canonical_ticker"] = out["original_ticker"].map(lambda t: res_cache[t].get("canonical_ticker"))
    out["canonical_company_id"] = out["original_ticker"].map(lambda t: res_cache[t].get("canonical_company_id"))
    out["sector_canonical"] = out["original_ticker"].map(lambda t: res_cache[t].get("sector_canonical", "UNKNOWN"))
    out["is_financial_sector"] = out["original_ticker"].map(lambda t: bool(res_cache[t].get("is_financial_sector", False)))

    # Quarantine checks
    q_mask = pd.Series(False, index=out.index)
    q_reason = pd.Series("", index=out.index)

    def _quar(cond: pd.Series, reason: str) -> None:
        nonlocal q_mask, q_reason
        m = cond.fillna(False) & (~q_mask)
        q_mask = q_mask | m
        q_reason = q_reason.where(~m, reason)

    # 1. SBP entity mismatch check (e.g., ABL paired with S.G. Allied Businesses!)
    mismatch_flags = []
    mismatch_msgs = []
    for sym, sbp_org in zip(out["original_ticker"], out["sbp_organization"]):
        bad, msg = registry.check_sbp_entity_mismatch(sym, sbp_org)
        mismatch_flags.append(bad)
        mismatch_msgs.append(msg or "")
    mismatch_s = pd.Series(mismatch_flags, index=out.index)
    if mismatch_s.any():
        q_mask = q_mask | mismatch_s
        q_reason = q_reason.where(~mismatch_s, pd.Series(mismatch_msgs, index=out.index))

    # 2. Empty financial shell rows (all core metrics NaN)
    core_num_cols = [f"{c}_raw" for c in ("revenue", "net_income", "total_assets", "shareholders_equity", "operating_cash_flow")] + ["eps"]
    all_missing = out[core_num_cols].isna().all(axis=1)
    _quar(all_missing, "all_financial_metrics_missing_empty_shell")

    # 3. Missing ticker or missing fiscal period & period_end_date
    _quar(out["original_ticker"].isin(["", "NAN", "NONE"]), "missing_ticker")
    _quar(out["period_end_date"].isna() & out["fiscal_year"].isna(), "missing_fiscal_period_and_date")

    # 4. Physically impossible negative total assets
    _quar(out["total_assets_raw"].notna() & (out["total_assets_raw"] < 0), "negative_total_assets")

    quarantined = out[q_mask].copy()
    quarantined["quarantine_reason"] = q_reason[q_mask]

    valid = out[~q_mask].copy()
    return valid, quarantined


def clean_all_fundamentals(
    registry: PSXTickerRegistry,
    settings: Optional[Module0Settings] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Clean, standardize, deduplicate, and PIT-classify all repository fundamental datasets.

    Returns: (cleaned_statements_df, cleaned_ratios_df, quarantined_df, stats_dict)
    """
    settings = settings or get_settings()
    paths = settings.key_source_paths()

    source_specs = [
        ("financial_statements_audited", "financial_statements_audited_timestamps", "PKR_THOUSANDS"),
        ("kse100_fundamentals_annual", "kse100_fundamentals_annual", "PKR_MILLIONS"),
        ("kse100_fundamentals_quarterly", "kse100_fundamentals_quarterly", "PKR_THOUSANDS"),
        ("kse100_fundamentals_historical", "kse100_fundamentals_historical_2005_2026", "PKR_THOUSANDS"),
    ]

    valid_parts: List[pd.DataFrame] = []
    quar_parts: List[pd.DataFrame] = []
    orig_counts: Dict[str, int] = {}

    for key, ds_name, unit in source_specs:
        p = paths.get(key)
        if not p or not p.exists():
            continue
        raw_df = pd.read_csv(p, low_memory=False)
        orig_counts[ds_name] = len(raw_df)
        v_df, q_df = _normalize_single_fundamental_source(raw_df, ds_name, unit, registry, settings)
        valid_parts.append(v_df)
        quar_parts.append(q_df)

    all_valid = pd.concat(valid_parts, ignore_index=True) if valid_parts else pd.DataFrame()
    all_quar = pd.concat(quar_parts, ignore_index=True) if quar_parts else pd.DataFrame()

    # Exact deduplication within each source dataset on (ticker, periodicity, period_end_date, source_dataset)
    dup_removed = 0
    if not all_valid.empty:
        # Sort verified PIT rows first so dedup retains verified provenance
        all_valid = all_valid.sort_values(
            ["is_pit_eligible", "original_ticker", "period_end_date", "source_dataset"],
            ascending=[False, True, True, True],
        )
        dedup_keys = ["original_ticker", "periodicity", "period_end_date", "fiscal_period", "source_dataset"]
        dup_removed = int(all_valid.duplicated(subset=dedup_keys).sum())
        all_valid = all_valid.drop_duplicates(subset=dedup_keys, keep="first").reset_index(drop=True)

    # Clean ratios table (`kse100_financial_ratios.csv`) separately (clearly marked PIT availability=UNKNOWN)
    ratios_clean = pd.DataFrame()
    ratios_orig = 0
    rp = paths.get("kse100_financial_ratios")
    if rp and rp.exists():
        rdf = pd.read_csv(rp, low_memory=False)
        ratios_orig = len(rdf)
        ratios_clean = rdf.copy()
        ratios_clean["original_ticker"] = ratios_clean["symbol"].astype(str).str.strip().str.upper()
        ratios_clean["canonical_ticker"] = ratios_clean["original_ticker"].map(
            lambda t: registry.resolve(t).get("canonical_ticker")
        )
        ratios_clean["is_financial_sector"] = ratios_clean["original_ticker"].map(
            lambda t: bool(registry.resolve(t).get("is_financial_sector", False))
        )
        ratios_clean["publication_availability_status"] = "UNKNOWN"
        ratios_clean["is_pit_eligible"] = False
        ratios_clean = ratios_clean.drop_duplicates(subset=["original_ticker", "fiscal_year"], keep="first").reset_index(drop=True)

    pit_eligible_cnt = int(all_valid["is_pit_eligible"].sum()) if not all_valid.empty else 0
    avail_breakdown = all_valid["publication_availability_status"].value_counts().to_dict() if not all_valid.empty else {}
    q_breakdown = all_quar["quarantine_reason"].value_counts().head(15).to_dict() if not all_quar.empty else {}

    stats = {
        "source_original_counts": orig_counts,
        "total_original_statement_rows": sum(orig_counts.values()),
        "cleaned_statement_rows": len(all_valid),
        "quarantined_statement_rows": len(all_quar),
        "duplicate_statement_rows_removed": dup_removed,
        "pit_eligible_verified_rows": pit_eligible_cnt,
        "publication_availability_breakdown": avail_breakdown,
        "quarantine_reasons_top": q_breakdown,
        "ratios_original_rows": ratios_orig,
        "ratios_cleaned_rows": len(ratios_clean),
        "unique_tickers_statements": int(all_valid["original_ticker"].nunique()) if not all_valid.empty else 0,
    }
    return all_valid, ratios_clean, all_quar, stats
