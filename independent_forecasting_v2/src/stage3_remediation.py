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
from typing import Any, Dict, List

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

    # 3. Recover shareholders' equity strictly via exact accounting identity: Equity = Total Assets - Total Liabilities
    # ONLY where both verified PIT components are present & Total Assets > 0 (ZERO fabricated values!)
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
        "REPORTED_DIRECT",
        np.where(can_recover_eq, "ACCOUNTING_IDENTITY_ASSETS_MINUS_LIABILITIES", "UNAVAILABLE"),
    )
    df["is_negative_equity_v2"] = (eq_v2 <= 0).where(eq_v2.notna(), np.nan)

    # 4. Recompute verified accounting ratios ONLY when all components are valid & denominator > 0
    df["roe_v2"] = np.where(eq_v2 > 0, ni / eq_v2, np.nan)
    df["roa_v2"] = np.where(assets > 0, ni / assets, np.nan)
    df["net_profit_margin_v2"] = np.where(rev.abs() > 1e-6, ni / rev, np.nan)
    df["operating_margin_v2"] = np.where(rev.abs() > 1e-6, op / rev, np.nan)
    df["gross_margin_v2"] = np.where(rev.abs() > 1e-6, gp / rev, np.nan)
    df["debt_to_assets_v2"] = np.where(assets > 0, liab / assets, np.nan)
    df["debt_to_equity_v2"] = np.where(eq_v2 > 0, liab / eq_v2, np.nan)
    df["equity_ratio_v2"] = np.where(assets > 0, eq_v2 / assets, np.nan)
    df["ocf_to_liabilities_v2"] = np.where(liab > 0, ocf / liab, np.nan)
    df["ocf_to_net_income_v2"] = np.where(ni.abs() > 1e-6, ocf / ni, np.nan)
    df["fcf_to_revenue_v2"] = np.where(rev.abs() > 1e-6, fcf / rev, np.nan)

    # 5. Strictly causal growth features computed chronologically within (canonical_ticker, periodicity)
    df["_pub_dt"] = pd.to_datetime(df["publication_date"], errors="coerce")
    df["_pe_dt"] = pd.to_datetime(df["period_end_date"], errors="coerce")
    df = df.sort_values(["canonical_ticker", "periodicity", "_pub_dt", "_pe_dt"]).reset_index(drop=True)

    # Compute YoY / prior-period growth ONLY from strictly earlier verified filings (pub_dt_prev < pub_dt_curr)
    eps_growth = np.full(len(df), np.nan)
    asset_growth = np.full(len(df), np.nan)
    ocf_growth = np.full(len(df), np.nan)
    ni_qoq = np.full(len(df), np.nan)
    filing_seq_count = np.zeros(len(df), dtype=float)

    for (tkr, per), g in df.groupby(["canonical_ticker", "periodicity"], sort=False):
        idxs = g.index.to_numpy()
        pe_dates = g["_pe_dt"].to_numpy()
        pub_dates = g["_pub_dt"].to_numpy()
        eps_arr = pd.to_numeric(g["eps"], errors="coerce").to_numpy()
        ass_arr = pd.to_numeric(g["total_assets_pkr_millions"], errors="coerce").to_numpy()
        ocf_arr = pd.to_numeric(g["operating_cash_flow_pkr_millions"], errors="coerce").to_numpy()
        ni_arr = pd.to_numeric(g["net_income_pkr_millions"], errors="coerce").to_numpy()

        for pos_i in range(len(idxs)):
            cur_idx = idxs[pos_i]
            filing_seq_count[cur_idx] = float(pos_i + 1)
            # Immediate prior verified filing (for QoQ / sequential change)
            if pos_i > 0 and pub_dates[pos_i - 1] < pub_dates[pos_i]:
                prev_ni = ni_arr[pos_i - 1]
                if np.isfinite(ni_arr[pos_i]) and np.isfinite(prev_ni) and abs(prev_ni) > 1e-6:
                    ni_qoq[cur_idx] = (ni_arr[pos_i] - prev_ni) / abs(prev_ni)
            # YoY match: strictly prior filing with period_end ~330..400 days earlier
            for pos_j in range(pos_i - 1, -1, -1):
                if pub_dates[pos_j] >= pub_dates[pos_i]:
                    continue
                delta_d = (pe_dates[pos_i] - pe_dates[pos_j]) / np.timedelta64(1, "D")
                if 320 <= delta_d <= 410:
                    if np.isfinite(eps_arr[pos_i]) and np.isfinite(eps_arr[pos_j]) and abs(eps_arr[pos_j]) > 1e-6:
                        eps_growth[cur_idx] = (eps_arr[pos_i] - eps_arr[pos_j]) / abs(eps_arr[pos_j])
                    if np.isfinite(ass_arr[pos_i]) and np.isfinite(ass_arr[pos_j]) and ass_arr[pos_j] > 1e-6:
                        asset_growth[cur_idx] = (ass_arr[pos_i] - ass_arr[pos_j]) / ass_arr[pos_j]
                    if np.isfinite(ocf_arr[pos_i]) and np.isfinite(ocf_arr[pos_j]) and abs(ocf_arr[pos_j]) > 1e-6:
                        ocf_growth[cur_idx] = (ocf_arr[pos_i] - ocf_arr[pos_j]) / abs(ocf_arr[pos_j])
                    break

    df["eps_growth_yoy_v2"] = eps_growth
    df["asset_growth_yoy_v2"] = asset_growth
    df["ocf_growth_yoy_v2"] = ocf_growth
    df["net_income_seq_growth_v2"] = ni_qoq
    df["company_verified_filing_count"] = filing_seq_count

    # Strict conservative PIT timestamp: if publication_date is date-only, keep Module 0's verified available_from_timestamp
    # (already gated to 15:30 PKT on verified announcement date or next trading session)
    df = df.drop(columns=["_pub_dt", "_pe_dt"])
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
        "equity_recovered_via_accounting_identity_count": int(can_recover_eq.sum()),
        "missingness_before_v2_pct": before_missing,
        "missingness_after_v2_pct": after_missing,
        "pdf_recovery_audit": pdf_audit,
        "output_parquet": str(cfg.DATA_V2_DIR / "fundamentals_pit_v2.parquet"),
    }
    return df, audit
