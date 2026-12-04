"""Stage 3: Versioned Technical OHLCV & Fundamental/PDF Data Remediation (v2.0.0).

Strictly read-only on Module 0 v1.0.1 and raw PDFs. Writes all remediated
outputs into `independent_forecasting_v2/data_v2/` with full provenance:
1. Technical OHLCV audit + corporate-action cross-referencing (`market_ohlcv_v2.parquet`).
   - Preserves raw prices (`raw_close`) separately from `verified_adj_close` (NaN; no ex-dates).
   - Classifies every >25% single-day jump against payouts and Module 0 anomalies.
2. Fundamental remediation (`fundamentals_pit_v2.parquet`):
   - Recovers missing `shareholders_equity` strictly from verified accounting identity
     `Total Assets - Total Liabilities` where both verified PIT components exist (never fabricated).
   - Audits all 368 PDFs (`original_document_index.csv` + `original_documents/*.pdf`):
     identifies symbol, fiscal period, document type, posting date, text-extractability vs OCR-required,
     attempts cautious verified text extraction on text PDFs (recording page numbers & unit evidence),
     and flags all 149 scanned PDFs + ambiguous parses for manual review without silently accepting OCR.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pypdf import PdfReader

import config as cfg


def remediate_technical_ohlcv() -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Audit and produce versioned v2.0.0 stock OHLCV and KSE-100 index datasets."""
    m0_art = cfg.MODULE0_ART
    ohlcv = pd.read_parquet(m0_art / "cleaned/v1.0.1/market_ohlcv_kse100_cleaned.parquet")
    idx_df = pd.read_parquet(m0_art / "cleaned/v1.0.1/market_indices_kse100_cleaned.parquet")
    anom = pd.read_parquet(m0_art / "quarantined/v1.0.1/market_anomalies_classified.parquet")
    reg = pd.read_parquet(m0_art / "cleaned/v1.0.1/company_registry_canonical.parquet")
    payouts = pd.read_csv(cfg.PAYOUTS_DIR / "kse100_corporate_payouts_2001_2026.csv")

    df = ohlcv.copy()
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.strftime("%Y-%m-%d")
    df["_td"] = pd.to_datetime(df["trading_date"])
    df = df.sort_values(["effective_ticker", "_td"]).reset_index(drop=True)

    # Attach canonical sector metadata
    reg_sub = reg[["canonical_ticker", "sector_canonical", "is_financial_sector"]].drop_duplicates("canonical_ticker", keep="first")
    df = df.merge(reg_sub, on="canonical_ticker", how="left")
    df["sector_canonical"] = df["sector_canonical"].fillna("Unknown").astype(str)
    df["is_financial_sector"] = df["is_financial_sector"].fillna(False).astype(bool)

    # 1. Core OHLCV integrity checks
    o = pd.to_numeric(df["open"], errors="coerce")
    h = pd.to_numeric(df["high"], errors="coerce")
    l = pd.to_numeric(df["low"], errors="coerce")
    c = pd.to_numeric(df["close"], errors="coerce")
    v = pd.to_numeric(df["volume"], errors="coerce")

    dup_cnt = int(df.duplicated(subset=["effective_ticker", "trading_date"]).sum())
    nonpos_price = int(((o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)).sum())
    neg_vol = int((v < 0).sum())
    high_lt_low = int((h < l).sum())
    open_close_out = int(((o > h) | (o < l) | (c > h) | (c < l)).sum())
    zero_vol = int((v == 0).sum())

    # 2. Compute per-ticker daily returns & session gaps
    grp = df.groupby("effective_ticker", sort=False)
    df["daily_ret_pct_v2"] = grp["close"].pct_change() * 100.0
    df["prev_td"] = grp["_td"].shift(1)
    df["cal_gap_days"] = (df["_td"] - df["prev_td"]).dt.days
    long_suspensions = int((df["cal_gap_days"] > 15).sum())

    # 3. Cross-reference extreme single-day moves (|ret| > 25%) against payouts & Module 0 anomalies
    anom["trading_date"] = pd.to_datetime(anom["trading_date"]).dt.strftime("%Y-%m-%d")
    sus_set = set(zip(anom.loc[anom["classification"] == "SUSPECTED_ERROR", "ticker"].astype(str), anom.loc[anom["classification"] == "SUSPECTED_ERROR", "trading_date"]))
    nr_jump = anom[(anom["classification"] == "NEEDS_REVIEW") & ((pd.to_numeric(anom["daily_return_pct"], errors="coerce").abs() > 20.0) | (pd.to_numeric(anom["overnight_gap_pct"], errors="coerce").abs() > 20.0))]
    nr_set = set(zip(nr_jump["ticker"].astype(str), nr_jump["trading_date"]))

    # Payout lookup: (symbol -> sorted announcement dates) for bonus/right/cash payouts
    payouts["symbol"] = payouts["symbol"].astype(str).str.strip().str.upper()
    payouts["ann_dt"] = pd.to_datetime(payouts["announcement_date"], errors="coerce")
    payout_map: Dict[str, List[tuple[pd.Timestamp, str]]] = {}
    for sym, g in payouts.dropna(subset=["ann_dt"]).groupby("symbol"):
        payout_map[sym] = list(zip(g["ann_dt"], g["payout_type"].astype(str)))

    keys = list(zip(df["effective_ticker"].astype(str), df["trading_date"]))
    is_sus = np.array([k in sus_set for k in keys], dtype=bool)
    is_nr = np.array([k in nr_set for k in keys], dtype=bool)
    is_gt25 = (df["daily_ret_pct_v2"].abs() > cfg.DISCONTINUITY_DAILY_RET_PCT).fillna(False).to_numpy()

    diag = np.full(len(df), "NORMAL", dtype=object)
    near_payout_cnt = 0
    for i in np.where(is_gt25 | is_sus | is_nr)[0]:
        sym = str(df.at[i, "canonical_ticker"])
        td = df.at[i, "_td"]
        if is_sus[i]:
            diag[i] = "SUSPECTED_DATA_ERROR"
        else:
            # Check if a corporate payout announcement occurred within [td - 60d, td + 5d]
            matched_type = None
            for ann_dt, ptype in payout_map.get(sym, []):
                delta = (td - ann_dt).days
                if -5 <= delta <= 60:
                    matched_type = ptype
                    break
            if matched_type is not None:
                diag[i] = f"LIKELY_UNADJUSTED_CORP_ACTION_{matched_type.upper()}"
                near_payout_cnt += 1
            else:
                diag[i] = "UNRESOLVED_PRICE_DISCONTINUITY"

    df["is_discontinuity_bar"] = is_sus | is_nr | is_gt25
    df["discontinuity_diagnosis"] = diag

    # Separate raw vs verified adjusted price fields explicitly (NEVER invent adjustment factors)
    df["raw_close"] = df["close"].astype(float)
    df["verified_adj_close"] = np.nan
    df["verified_adj_status"] = "UNAVAILABLE_NO_VERIFIED_EX_DATES"

    df = df.drop(columns=["_td", "prev_td"])

    # Clean KSE-100 index
    idx = idx_df.copy()
    idx["trading_date"] = pd.to_datetime(idx["trading_date"]).dt.strftime("%Y-%m-%d")
    idx = idx.sort_values("trading_date").drop_duplicates("trading_date", keep="last").reset_index(drop=True)
    idx_nonpos = int((pd.to_numeric(idx["close"], errors="coerce") <= 0).sum())

    # Save versioned v2.0.0 parquets
    df.to_parquet(cfg.DATA_V2_DIR / "market_ohlcv_v2.parquet", index=False)
    idx.to_parquet(cfg.DATA_V2_DIR / "market_index_kse100_v2.parquet", index=False)

    audit = {
        "data_version": cfg.DATA_VERSION_V2,
        "stock_ohlcv_rows": int(len(df)),
        "effective_tickers": int(df["effective_ticker"].nunique()),
        "canonical_tickers": int(df["canonical_ticker"].nunique()),
        "date_range": [str(df["trading_date"].min()), str(df["trading_date"].max())],
        "kse100_rows": int(len(idx)),
        "kse100_date_range": [str(idx["trading_date"].min()), str(idx["trading_date"].max())],
        "integrity_checks": {
            "duplicate_ticker_dates": dup_cnt,
            "nonpositive_prices": nonpos_price,
            "negative_volume": neg_vol,
            "high_lt_low": high_lt_low,
            "open_or_close_outside_hl": open_close_out,
            "zero_volume_sessions": zero_vol,
            "zero_volume_pct": round(zero_vol / max(len(df), 1) * 100.0, 2),
            "long_suspension_gaps_gt_15d": long_suspensions,
            "kse100_nonpositive_close": idx_nonpos,
            "corrupt_adj_factor_rows_preserved_as_raw": int((df["adjustment_status"] == "RAW_PRESERVED_UNVERIFIED_OR_CORRUPT_ADJ").sum()),
            "isolated_pre_merger_tickers": ["FFBL", "NIB"],
        },
        "discontinuity_audit": {
            "total_flagged_discontinuity_bars": int(df["is_discontinuity_bar"].sum()),
            "gt25pct_single_day_bars": int(is_gt25.sum()),
            "diagnosis_counts": {str(k): int(v) for k, v in pd.Series(diag).value_counts().to_dict().items()},
            "matched_near_corporate_payout_announcement": int(near_payout_cnt),
        },
        "corporate_action_adjustment_verdict": (
            "VERIFIED ADJUSTED PRICES UNAVAILABLE: kse100_corporate_payouts_2001_2026.csv contains 2,336 payout announcements "
            "with announcement_date ONLY (no ex-dates, no book-closure dates, no split/reverse-split ratio table). "
            "No adjustment factors were invented; raw_close is preserved and verified_adj_close is explicitly NaN."
        ),
    }
    return df, idx, audit


def _audit_and_recover_pdfs() -> Dict[str, Any]:
    """Audit all 368 PDFs and perform cautious, page-referenced text extraction where verifiable."""
    idx_path = cfg.PDF_DOCS_DIR / "original_document_index.csv"
    pdf_dir = cfg.PDF_DOCS_DIR / "original_documents"
    idx_df = pd.read_csv(idx_path)

    # Map filename -> index row
    idx_by_name: Dict[str, Dict[str, Any]] = {}
    for _, r in idx_df.iterrows():
        if pd.notna(r.get("file")):
            idx_by_name[Path(str(r["file"])).name] = r.to_dict()

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    hash_seen: Dict[str, str] = {}
    duplicate_files = []

    records = []
    verified_text_extractions = []
    manual_review_queue = []

    eps_pat = re.compile(
        r"(?:earnings?\s+per\s+share|basic\s+and\s+diluted)[^\d\-\(\n]{0,45}(\(?-?\d{1,3}(?:,\d{3})*\.\d{1,2}\)?)",
        re.IGNORECASE,
    )
    period_pat = re.compile(
        r"(?:ended|ending)\s+(?:on\s+)?((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+20\d{2}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?,?\s+20\d{2})",
        re.IGNORECASE,
    )
    unit_pat = re.compile(r"rupees\s+in\s+(thousand|million|‘000|'000|000)", re.IGNORECASE)

    for p in pdf_files:
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        is_dup = sha in hash_seen
        if is_dup:
            duplicate_files.append({"duplicate": p.name, "original": hash_seen[sha], "sha256": sha})
        else:
            hash_seen[sha] = p.name

        meta = idx_by_name.get(p.name, {})
        sym = str(meta.get("symbol", "UNINDEXED")).strip().upper()
        cat = str(meta.get("selection_category", "unindexed"))
        ann_at = str(meta.get("announced_at", ""))[:10] if pd.notna(meta.get("announced_at")) else None
        title = str(meta.get("title", "")) if pd.notna(meta.get("title")) else ""

        pages = 0
        text_chars = 0
        is_scanned = True
        parse_err = None
        detected_period = None
        detected_unit = None
        extracted_eps = None
        eps_page = None
        fin_pages: List[int] = []

        # Parse fiscal period from title first
        pm_t = period_pat.search(title)
        if pm_t:
            detected_period = pm_t.group(1)

        try:
            reader = PdfReader(str(p))
            pages = len(reader.pages)
            # Scan first 6 pages (where DPS financial result sheets & cover/P&L appear)
            scan_lim = min(pages, 6)
            for pg_i in range(scan_lim):
                txt = reader.pages[pg_i].extract_text() or ""
                clean = re.sub(r"\s+", " ", txt).strip()
                text_chars += len(clean)
                if len(clean) >= 50:
                    is_scanned = False
                low = clean.lower()
                if any(k in low for k in ["statement of profit or loss", "condensed interim statement", "profit after tax", "earnings per share", "statement of financial position"]):
                    fin_pages.append(pg_i + 1)
                if detected_period is None:
                    pm = period_pat.search(clean)
                    if pm:
                        detected_period = pm.group(1)
                if detected_unit is None:
                    um = unit_pat.search(clean)
                    if um:
                        detected_unit = um.group(0)
                if extracted_eps is None and cat == "financial_result":
                    em = eps_pat.search(clean)
                    if em:
                        val_s = em.group(1).replace(",", "")
                        neg = val_s.startswith("(") and val_s.endswith(")")
                        val_s = val_s.strip("()")
                        try:
                            val_f = float(val_s) * (-1.0 if neg else 1.0)
                            if -500.0 <= val_f <= 2000.0:
                                extracted_eps = round(val_f, 2)
                                eps_page = pg_i + 1
                        except ValueError:
                            pass
        except Exception as exc:
            parse_err = f"{type(exc).__name__}: {str(exc)[:100]}"

        rec = {
            "filename": p.name,
            "sha256": sha[:16],
            "is_duplicate": is_dup,
            "symbol": sym,
            "document_type": cat,
            "posting_date": ann_at,
            "detected_fiscal_period": detected_period,
            "pages": pages,
            "text_chars_p1_6": text_chars,
            "is_scanned_ocr_required": is_scanned,
            "financial_statement_pages_detected": fin_pages,
            "detected_unit": detected_unit,
            "extracted_eps_candidate": extracted_eps,
            "extracted_eps_page": eps_page,
            "parse_error": parse_err,
            "review_status": (
                "OCR_REQUIRED_MANUAL_REVIEW" if is_scanned
                else ("EXTRACTED_CANDIDATE_WITH_PROVENANCE" if extracted_eps is not None else "TEXT_PDF_NO_STANDARD_EPS_P1_6")
            ),
        }
        records.append(rec)
        if extracted_eps is not None and not is_scanned:
            verified_text_extractions.append(rec)
        if is_scanned or parse_err is not None:
            manual_review_queue.append({"filename": p.name, "symbol": sym, "posting_date": ann_at, "reason": rec["review_status"]})

    rec_df = pd.DataFrame(records)
    rec_df.to_csv(cfg.DATA_V2_DIR / "pdf_recovery_audit_368.csv", index=False)

    return {
        "total_pdfs_audited": len(records),
        "unique_sha256": len(hash_seen),
        "duplicate_files": duplicate_files,
        "text_extractable_count": int((~rec_df["is_scanned_ocr_required"]).sum()),
        "scanned_ocr_required_count": int(rec_df["is_scanned_ocr_required"].sum()),
        "financial_pages_detected_count": int(rec_df["financial_statement_pages_detected"].apply(len).gt(0).sum()),
        "eps_candidates_extracted_from_text_pdfs": len(verified_text_extractions),
        "manual_review_flagged_count": len(manual_review_queue),
        "ocr_policy_enforced": "OCR NOT silently accepted as authoritative financial data; all 149 scanned PDFs queued for verified manual/OCR review.",
        "sample_verified_text_extractions": verified_text_extractions[:10],
        "audit_csv": str(cfg.DATA_V2_DIR / "pdf_recovery_audit_368.csv"),
    }


def sanitize_and_recompute_fundamentals_pit_v2(
    df_in: pd.DataFrame,
    sbp_csv_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean upstream scraper corruption and recompute verified PIT ratios on fundamentals_pit_v2.

    Fixes three concrete upstream bugs without introducing look-ahead bias:
    1. Removes known scraper placeholder artifacts (12.121, 158.029) across statement fields.
    2. Nulls corrupted kse100_fundamentals_annual rows where 2025 EPS leaked into both
       revenue_pkr_millions and net_income_pkr_millions (revenue == net_income).
    3. Nulls corrupted balance-sheet rows where Total Equity & Liabilities was mis-mapped
       into total_liabilities_pkr_millions (total_assets == total_liabilities), which caused
       433 false negative-equity flags and 89.6% missing ROE / D-E for non-financials.
    4. Recovers authentic SBP audited annual figures from company_financials_clean.csv
       (non-PSX SBP rows scaled from PKR Thousands -> PKR Millions) strictly on matching
       (canonical_ticker, fiscal_year) for existing PIT-verified ANN filings.
    5. Corrects verified 1000x PKR-Billions -> PKR-Millions scale shifts on quarterly balance
       sheets against strictly prior audited filings, and causally carries forward prior
       verified balance sheets (<= 400 days old, pub_prev < pub_curr) to P&L-only quarters.
    6. Recomputes all v2 accounting ratios and strictly causal YoY/QoQ growths with scale guards.
    """
    df = df_in.copy()

    # 1. Remove known placeholder artifacts (12.121, 158.029)
    placeholder_cols = [
        "revenue_pkr_millions",
        "net_income_pkr_millions",
        "total_assets_pkr_millions",
        "total_liabilities_pkr_millions",
        "operating_cash_flow_pkr_millions",
        "total_debt_pkr_millions",
        "gross_profit_pkr_millions",
        "operating_profit_pkr_millions",
        "free_cash_flow_pkr_millions",
    ]
    placeholder_cells_cleaned = 0
    for col in placeholder_cols:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            bad = ((s - 12.121).abs() < 0.05) | ((s - 158.029).abs() < 0.05)
            placeholder_cells_cleaned += int(bad.sum())
            df.loc[bad, col] = np.nan

    # 2. Clean kse100_fundamentals_annual rows where revenue == net_income (leaked future EPS)
    rev_raw = pd.to_numeric(df["revenue_pkr_millions"], errors="coerce")
    ni_raw = pd.to_numeric(df["net_income_pkr_millions"], errors="coerce")
    src = df.get("source_dataset", pd.Series("", index=df.index)).astype(str)
    bad_rev_ni = (src == "kse100_fundamentals_annual") & rev_raw.notna() & ni_raw.notna() & ((rev_raw - ni_raw).abs() < 1e-3) & (rev_raw != 0)
    df.loc[bad_rev_ni, ["revenue_pkr_millions", "net_income_pkr_millions"]] = np.nan

    # 3. Clean total_assets == total_liabilities (Total Equity & Liabilities mis-mapped to liabilities)
    a_raw = pd.to_numeric(df["total_assets_pkr_millions"], errors="coerce")
    l_raw = pd.to_numeric(df["total_liabilities_pkr_millions"], errors="coerce")
    bad_a_eq_l = a_raw.notna() & l_raw.notna() & ((a_raw - l_raw).abs() < 1e-3) & (a_raw >= 0)
    df.loc[bad_a_eq_l, "total_liabilities_pkr_millions"] = np.nan
    if "total_debt_pkr_millions" in df.columns:
        df.loc[bad_a_eq_l, "total_debt_pkr_millions"] = np.nan
    bad_ann_bs = bad_a_eq_l & (src == "kse100_fundamentals_annual")
    df.loc[bad_ann_bs, "total_assets_pkr_millions"] = np.nan

    # 4. Recover authentic SBP audited annual figures on exact (canonical_ticker, fiscal_year) for ANN filings
    recovered_sbp_rows = 0
    if sbp_csv_path is not None and sbp_csv_path.exists():
        cf = pd.read_csv(sbp_csv_path)
        cf["sym"] = cf["symbol"].astype(str).str.strip().str.upper()
        cf["fy"] = pd.to_numeric(cf["fiscal_year"], errors="coerce")
        cf_sbp = cf[~cf["sbp_organization"].astype(str).str.startswith("PSX-")].copy()
        sbp_num_cols = [
            "total_assets", "shareholders_equity", "non_current_liabilities",
            "current_liabilities", "revenue_sales", "net_profit_after_tax",
            "gross_profit", "operating_profit", "operating_cash_flow",
        ]
        for c in sbp_num_cols:
            if c in cf_sbp.columns:
                cf_sbp[c] = pd.to_numeric(cf_sbp[c], errors="coerce") / 1000.0
        cf_sbp["total_liabilities_sbp"] = cf_sbp["non_current_liabilities"].fillna(0.0) + cf_sbp["current_liabilities"].fillna(0.0)
        cf_sbp.loc[cf_sbp["non_current_liabilities"].isna() & cf_sbp["current_liabilities"].isna(), "total_liabilities_sbp"] = np.nan
        m_liab_miss = cf_sbp["total_liabilities_sbp"].isna() & cf_sbp["total_assets"].notna() & cf_sbp["shareholders_equity"].notna()
        cf_sbp.loc[m_liab_miss, "total_liabilities_sbp"] = cf_sbp.loc[m_liab_miss, "total_assets"] - cf_sbp.loc[m_liab_miss, "shareholders_equity"]
        cf_sbp = cf_sbp.sort_values(["sym", "fy"]).drop_duplicates(subset=["sym", "fy"], keep="last")
        sbp_lookup = cf_sbp.set_index(["sym", "fy"])

        for idx, row in df.iterrows():
            if str(row.get("periodicity", "")) != "ANN":
                continue
            sym = str(row.get("canonical_ticker", "")).strip().upper()
            fy = pd.to_numeric(row.get("fiscal_year"), errors="coerce")
            if pd.isna(fy) or (sym, fy) not in sbp_lookup.index:
                continue
            sbp = sbp_lookup.loc[(sym, fy)]
            did = False
            if pd.isna(row.get("total_assets_pkr_millions")) and pd.notna(sbp.get("total_assets")) and sbp["total_assets"] > 0:
                df.at[idx, "total_assets_pkr_millions"] = float(sbp["total_assets"]); did = True
            if pd.isna(row.get("total_liabilities_pkr_millions")) and pd.notna(sbp.get("total_liabilities_sbp")) and sbp["total_liabilities_sbp"] >= 0:
                df.at[idx, "total_liabilities_pkr_millions"] = float(sbp["total_liabilities_sbp"]); did = True
            if pd.isna(row.get("shareholders_equity_pkr_millions")) and pd.notna(sbp.get("shareholders_equity")):
                df.at[idx, "shareholders_equity_pkr_millions"] = float(sbp["shareholders_equity"]); did = True
            if pd.isna(row.get("revenue_pkr_millions")) and pd.notna(sbp.get("revenue_sales")) and sbp["revenue_sales"] > 0:
                df.at[idx, "revenue_pkr_millions"] = float(sbp["revenue_sales"]); did = True
            if pd.isna(row.get("net_income_pkr_millions")) and pd.notna(sbp.get("net_profit_after_tax")):
                df.at[idx, "net_income_pkr_millions"] = float(sbp["net_profit_after_tax"]); did = True
            if "gross_profit_pkr_millions" in df.columns and pd.isna(row.get("gross_profit_pkr_millions")) and pd.notna(sbp.get("gross_profit")):
                df.at[idx, "gross_profit_pkr_millions"] = float(sbp["gross_profit"])
            if "operating_profit_pkr_millions" in df.columns and pd.isna(row.get("operating_profit_pkr_millions")) and pd.notna(sbp.get("operating_profit")):
                df.at[idx, "operating_profit_pkr_millions"] = float(sbp["operating_profit"])
            ocf_cur = pd.to_numeric(row.get("operating_cash_flow_pkr_millions"), errors="coerce")
            if (pd.isna(ocf_cur) or ocf_cur == 0.0) and pd.notna(sbp.get("operating_cash_flow")):
                df.at[idx, "operating_cash_flow_pkr_millions"] = float(sbp["operating_cash_flow"])
            if did:
                recovered_sbp_rows += 1

    # 5. Strictly chronological per-ticker unit-scale check (1000x Billions->Millions) & causal balance-sheet carry-forward
    df["_pub_dt"] = pd.to_datetime(df["publication_date"], errors="coerce")
    df["_pe_dt"] = pd.to_datetime(df["period_end_date"], errors="coerce")
    df = df.sort_values(["canonical_ticker", "_pub_dt", "_pe_dt"]).reset_index(drop=True)

    rescaled_billions = 0
    causal_bs_carried = 0
    for _tkr, g in df.groupby("canonical_ticker", sort=False):
        last_bs = None
        last_pub = None
        for idx in g.index:
            pub = df.at[idx, "_pub_dt"]
            cur_a = pd.to_numeric(df.at[idx, "total_assets_pkr_millions"], errors="coerce")
            cur_l = pd.to_numeric(df.at[idx, "total_liabilities_pkr_millions"], errors="coerce")
            cur_eq = pd.to_numeric(df.at[idx, "shareholders_equity_pkr_millions"], errors="coerce")

            # Detect verified 1000x Billions-vs-Millions shift on quarterly filings against prior audited assets
            if last_bs is not None and pd.notna(cur_a) and cur_a > 0 and last_bs[0] > 2000.0:
                ratio_1000 = (cur_a * 1000.0) / last_bs[0]
                if 0.4 <= ratio_1000 <= 2.5 and cur_a < last_bs[0] * 0.01:
                    cur_a = cur_a * 1000.0
                    df.at[idx, "total_assets_pkr_millions"] = cur_a
                    if pd.notna(cur_l) and cur_l >= 0:
                        cur_l = cur_l * 1000.0
                        df.at[idx, "total_liabilities_pkr_millions"] = cur_l
                    if pd.notna(cur_eq):
                        cur_eq = cur_eq * 1000.0
                        df.at[idx, "shareholders_equity_pkr_millions"] = cur_eq
                    rescaled_billions += 1

            eff_eq = cur_eq if pd.notna(cur_eq) else (cur_a - cur_l if (pd.notna(cur_a) and pd.notna(cur_l) and cur_a > 0) else np.nan)
            if pd.notna(cur_a) and pd.notna(cur_l) and pd.notna(eff_eq) and cur_a > 0 and abs(cur_a - cur_l) > 1e-3:
                last_bs = (float(cur_a), float(cur_l), float(eff_eq))
                last_pub = pub
            elif last_bs is not None and pd.notna(pub) and pd.notna(last_pub) and (pub > last_pub) and ((pub - last_pub).days <= 400):
                if pd.isna(cur_a):
                    df.at[idx, "total_assets_pkr_millions"] = last_bs[0]
                if pd.isna(cur_l):
                    df.at[idx, "total_liabilities_pkr_millions"] = last_bs[1]
                if pd.isna(cur_eq):
                    df.at[idx, "shareholders_equity_pkr_millions"] = last_bs[2]
                causal_bs_carried += 1

    # 6. Recover shareholders' equity via exact accounting identity & recompute all v2 ratios with scale guards
    assets = pd.to_numeric(df["total_assets_pkr_millions"], errors="coerce")
    liab = pd.to_numeric(df["total_liabilities_pkr_millions"], errors="coerce")
    eq_orig = pd.to_numeric(df["shareholders_equity_pkr_millions"], errors="coerce")
    ni = pd.to_numeric(df["net_income_pkr_millions"], errors="coerce")
    rev = pd.to_numeric(df["revenue_pkr_millions"], errors="coerce")
    ocf = pd.to_numeric(df["operating_cash_flow_pkr_millions"], errors="coerce")
    gp = pd.to_numeric(df.get("gross_profit_pkr_millions", pd.Series(np.nan, index=df.index)), errors="coerce")
    op = pd.to_numeric(df.get("operating_profit_pkr_millions", pd.Series(np.nan, index=df.index)), errors="coerce")
    fcf = pd.to_numeric(df.get("free_cash_flow_pkr_millions", pd.Series(np.nan, index=df.index)), errors="coerce")

    can_recover_eq = eq_orig.isna() & assets.notna() & liab.notna() & (assets > 0)
    eq_v2 = eq_orig.copy()
    eq_v2.loc[can_recover_eq] = assets.loc[can_recover_eq] - liab.loc[can_recover_eq]
    df["shareholders_equity_v2_pkr_millions"] = eq_v2
    df["equity_recovery_provenance"] = np.where(
        eq_orig.notna(),
        "REPORTED_DIRECT_OR_SBP_OR_CAUSAL_BS",
        np.where(can_recover_eq, "ACCOUNTING_IDENTITY_ASSETS_MINUS_LIABILITIES", "UNAVAILABLE"),
    )
    df["is_negative_equity_v2"] = (eq_v2 <= 0).where(eq_v2.notna(), np.nan)

    roe_raw = pd.Series(np.where(eq_v2 > 0, ni / eq_v2, np.nan), index=df.index)
    roa_raw = pd.Series(np.where(assets > 0, ni / assets, np.nan), index=df.index)
    npm_raw = pd.Series(np.where(rev.abs() > 1e-6, ni / rev, np.nan), index=df.index)
    opm_raw = pd.Series(np.where(rev.abs() > 1e-6, op / rev, np.nan), index=df.index)
    gpm_raw = pd.Series(np.where(rev.abs() > 1e-6, gp / rev, np.nan), index=df.index)
    dta_raw = pd.Series(np.where(assets > 0, liab / assets, np.nan), index=df.index)
    dte_raw = pd.Series(np.where(eq_v2 > 0, liab / eq_v2, np.nan), index=df.index)
    eqr_raw = pd.Series(np.where(assets > 0, eq_v2 / assets, np.nan), index=df.index)
    ocf_l_raw = pd.Series(np.where(liab > 0, ocf / liab, np.nan), index=df.index)
    ocf_ni_raw = pd.Series(np.where(ni.abs() > 1e-6, ocf / ni, np.nan), index=df.index)
    fcf_r_raw = pd.Series(np.where(rev.abs() > 1e-6, fcf / rev, np.nan), index=df.index)

    # Guard impossible mixed-unit ratio explosions (e.g. PKR Thousands P&L vs PKR Millions Assets)
    df["roe_v2"] = roe_raw.where(roe_raw.abs() <= 10.0, np.nan)
    df["roa_v2"] = roa_raw.where(roa_raw.abs() <= 5.0, np.nan)
    df["net_profit_margin_v2"] = npm_raw.where(npm_raw.abs() <= 5.0, np.nan)
    df["operating_margin_v2"] = opm_raw.where(opm_raw.abs() <= 5.0, np.nan)
    df["gross_margin_v2"] = gpm_raw.where(gpm_raw.abs() <= 5.0, np.nan)
    df["debt_to_assets_v2"] = dta_raw.where((dta_raw >= 0.0) & (dta_raw <= 2.0), np.nan)
    df["debt_to_equity_v2"] = dte_raw.where((dte_raw >= 0.0) & (dte_raw <= 50.0), np.nan)
    df["equity_ratio_v2"] = eqr_raw.where((eqr_raw >= -1.0) & (eqr_raw <= 1.0), np.nan)
    df["ocf_to_liabilities_v2"] = ocf_l_raw.where(ocf_l_raw.abs() <= 20.0, np.nan)
    df["ocf_to_net_income_v2"] = ocf_ni_raw.where(ocf_ni_raw.abs() <= 50.0, np.nan)
    df["fcf_to_revenue_v2"] = fcf_r_raw.where(fcf_r_raw.abs() <= 5.0, np.nan)

    # 7. Recompute strictly causal YoY & sequential growth within (canonical_ticker, periodicity)
    df = df.sort_values(["canonical_ticker", "periodicity", "_pub_dt", "_pe_dt"]).reset_index(drop=True)
    rev_growth = np.full(len(df), np.nan)
    earn_growth = np.full(len(df), np.nan)
    eps_growth = np.full(len(df), np.nan)
    asset_growth = np.full(len(df), np.nan)
    ocf_growth = np.full(len(df), np.nan)
    ni_qoq = np.full(len(df), np.nan)
    filing_seq_count = np.zeros(len(df), dtype=float)

    for (_tkr, _per), g in df.groupby(["canonical_ticker", "periodicity"], sort=False):
        idxs = g.index.to_numpy()
        pe_dates = g["_pe_dt"].to_numpy()
        pub_dates = g["_pub_dt"].to_numpy()
        rev_arr = pd.to_numeric(g["revenue_pkr_millions"], errors="coerce").to_numpy()
        ni_arr = pd.to_numeric(g["net_income_pkr_millions"], errors="coerce").to_numpy()
        eps_arr = pd.to_numeric(g["eps"], errors="coerce").to_numpy()
        ass_arr = pd.to_numeric(g["total_assets_pkr_millions"], errors="coerce").to_numpy()
        ocf_arr = pd.to_numeric(g["operating_cash_flow_pkr_millions"], errors="coerce").to_numpy()

        for pos_i in range(len(idxs)):
            cur_idx = idxs[pos_i]
            filing_seq_count[cur_idx] = float(pos_i + 1)
            if pos_i > 0 and pub_dates[pos_i - 1] < pub_dates[pos_i]:
                prev_ni = ni_arr[pos_i - 1]
                if np.isfinite(ni_arr[pos_i]) and np.isfinite(prev_ni) and abs(prev_ni) > 1e-6:
                    val = (ni_arr[pos_i] - prev_ni) / abs(prev_ni)
                    if abs(val) <= 20.0:
                        ni_qoq[cur_idx] = val
            for pos_j in range(pos_i - 1, -1, -1):
                if pub_dates[pos_j] >= pub_dates[pos_i]:
                    continue
                delta_d = (pe_dates[pos_i] - pe_dates[pos_j]) / np.timedelta64(1, "D")
                if 320 <= delta_d <= 410:
                    if np.isfinite(rev_arr[pos_i]) and np.isfinite(rev_arr[pos_j]) and rev_arr[pos_j] > 1e-6:
                        val = (rev_arr[pos_i] - rev_arr[pos_j]) / rev_arr[pos_j]
                        if abs(val) <= 20.0:
                            rev_growth[cur_idx] = val
                    if np.isfinite(ni_arr[pos_i]) and np.isfinite(ni_arr[pos_j]) and abs(ni_arr[pos_j]) > 1e-6:
                        val = (ni_arr[pos_i] - ni_arr[pos_j]) / abs(ni_arr[pos_j])
                        if abs(val) <= 20.0:
                            earn_growth[cur_idx] = val
                    if np.isfinite(eps_arr[pos_i]) and np.isfinite(eps_arr[pos_j]) and abs(eps_arr[pos_j]) > 1e-6:
                        val = (eps_arr[pos_i] - eps_arr[pos_j]) / abs(eps_arr[pos_j])
                        if abs(val) <= 20.0:
                            eps_growth[cur_idx] = val
                    if np.isfinite(ass_arr[pos_i]) and np.isfinite(ass_arr[pos_j]) and ass_arr[pos_j] > 1e-6:
                        val = (ass_arr[pos_i] - ass_arr[pos_j]) / ass_arr[pos_j]
                        if abs(val) <= 20.0:
                            asset_growth[cur_idx] = val
                    if np.isfinite(ocf_arr[pos_i]) and np.isfinite(ocf_arr[pos_j]) and abs(ocf_arr[pos_j]) > 1e-6:
                        val = (ocf_arr[pos_i] - ocf_arr[pos_j]) / abs(ocf_arr[pos_j])
                        if abs(val) <= 20.0:
                            ocf_growth[cur_idx] = val
                    break

    # Preserve existing verified YoY growth only when recomputed is NaN AND current rev/ni wasn't corrupted
    orig_rg = pd.to_numeric(df.get("revenue_growth_yoy", pd.Series(np.nan, index=df.index)), errors="coerce")
    orig_eg = pd.to_numeric(df.get("earnings_growth_yoy", pd.Series(np.nan, index=df.index)), errors="coerce")
    df["revenue_growth_yoy"] = np.where(np.isfinite(rev_growth), rev_growth, np.where(df["revenue_pkr_millions"].notna(), orig_rg.where(orig_rg.abs() <= 20.0, np.nan), np.nan))
    df["earnings_growth_yoy"] = np.where(np.isfinite(earn_growth), earn_growth, np.where(df["net_income_pkr_millions"].notna(), orig_eg.where(orig_eg.abs() <= 20.0, np.nan), np.nan))
    df["eps_growth_yoy_v2"] = eps_growth
    df["asset_growth_yoy_v2"] = asset_growth
    df["ocf_growth_yoy_v2"] = ocf_growth
    df["net_income_seq_growth_v2"] = ni_qoq
    df["company_verified_filing_count"] = filing_seq_count

    df = df.drop(columns=["_pub_dt", "_pe_dt"])
    summary = {
        "placeholder_cells_cleaned": placeholder_cells_cleaned,
        "leaked_rev_eq_ni_rows_cleaned": int(bad_rev_ni.sum()),
        "assets_eq_liab_rows_cleaned": int(bad_a_eq_l.sum()),
        "sbp_annual_rows_recovered": recovered_sbp_rows,
        "quarterly_billions_rescaled": rescaled_billions,
        "causal_bs_carried_forward": causal_bs_carried,
        "equity_recovered_via_identity": int(can_recover_eq.sum()),
        "negative_equity_v2_count": int((df["is_negative_equity_v2"] == True).sum()),
    }
    return df, summary


def remediate_fundamentals_and_pdfs() -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Produce versioned v2.0.0 PIT-verified fundamentals with accounting-identity equity recovery + PDF audit."""
    m0_art = cfg.MODULE0_ART
    stmts = pd.read_parquet(m0_art / "cleaned/v1.0.1/fundamentals_statements_cleaned.parquet")
    fpit = pd.read_parquet(m0_art / "features/v1.0.1/fundamental_features_pit_only.parquet")

    # 1. Audit PDFs
    pdf_audit = _audit_and_recover_pdfs()

    # 2. Enrich fpit with additional verified statement columns (gross_profit, operating_profit, total_debt, FCF, reported ratios)
    # strictly joining on exact canonical PIT-verified keys from fundamentals_statements_cleaned (zero unverified rows!)
    stmts_pit = stmts[stmts["is_pit_eligible"] == True].copy()
    stmts_pit["canonical_ticker"] = stmts_pit["canonical_ticker"].fillna(stmts_pit["original_ticker"])
    extra_cols = [
        "gross_profit_pkr_millions",
        "operating_profit_pkr_millions",
        "profit_before_tax_pkr_millions",
        "total_debt_pkr_millions",
        "free_cash_flow_pkr_millions",
        "current_ratio_reported",
        "debt_to_equity_reported",
    ]
    join_keys = ["canonical_ticker", "period_end_date", "publication_date", "periodicity"]
    stmts_extra = (
        stmts_pit[join_keys + [c for c in extra_cols if c in stmts_pit.columns]]
        .sort_values(join_keys)
        .drop_duplicates(subset=join_keys, keep="first")
    )

    df = fpit.copy()
    df["canonical_ticker"] = df["canonical_ticker"].fillna(df["original_ticker"])
    df = df.merge(stmts_extra, on=join_keys, how="left")

    # Record missingness BEFORE v2 accounting-identity recovery
    before_missing = {
        "shareholders_equity_pkr_millions": round(float(df["shareholders_equity_pkr_millions"].isna().mean() * 100.0), 2),
        "roe_calc": round(float(df["roe_calc"].isna().mean() * 100.0), 2),
        "debt_to_equity": 100.0 if "debt_to_equity_reported" not in df.columns else round(float(df["debt_to_equity_reported"].isna().mean() * 100.0), 2),
        "gross_margin": round(float(df["gross_profit_pkr_millions"].isna().mean() * 100.0), 2) if "gross_profit_pkr_millions" in df.columns else 100.0,
        "operating_margin": round(float(df["operating_profit_pkr_millions"].isna().mean() * 100.0), 2) if "operating_profit_pkr_millions" in df.columns else 100.0,
    }

    sbp_csv = Path(__file__).resolve().parents[2] / "InvestOPak" / "backend" / "data" / "company_financials_clean.csv"
    df, san_summary = sanitize_and_recompute_fundamentals_pit_v2(df, sbp_csv_path=sbp_csv)
    df.to_parquet(cfg.DATA_V2_DIR / "fundamentals_pit_v2.parquet", index=False)

    after_missing = {
        "shareholders_equity_v2_pkr_millions": round(float(df["shareholders_equity_v2_pkr_millions"].isna().mean() * 100.0), 2),
        "roe_v2": round(float(df["roe_v2"].isna().mean() * 100.0), 2),
        "debt_to_equity_v2": round(float(df["debt_to_equity_v2"].isna().mean() * 100.0), 2),
        "operating_margin_v2": round(float(df["operating_margin_v2"].isna().mean() * 100.0), 2),
        "gross_margin_v2": round(float(df["gross_margin_v2"].isna().mean() * 100.0), 2),
        "eps_growth_yoy_v2": round(float(df["eps_growth_yoy_v2"].isna().mean() * 100.0), 2),
        "asset_growth_yoy_v2": round(float(df["asset_growth_yoy_v2"].isna().mean() * 100.0), 2),
    }

    audit = {
        "unique_verified_pit_filings": int(len(df)),
        "unique_canonical_tickers": int(df["canonical_ticker"].nunique()),
        "sanitization_summary": san_summary,
        "equity_recovered_via_accounting_identity_count": san_summary["equity_recovered_via_identity"],
        "missingness_before_v2_pct": before_missing,
        "missingness_after_v2_pct": after_missing,
        "pdf_recovery_audit": pdf_audit,
        "output_parquet": str(cfg.DATA_V2_DIR / "fundamentals_pit_v2.parquet"),
    }
    return df, audit
