"""Official SBP Financial-Sector Bank Statement Extractor (Remediation #2).

Parses `3_fundamentals_and_financials/sbp_fsa_financial_sector_2021_2025.xlsx` (Sheet '1')
using pure Python stdlib (`zipfile` + `xml.etree.ElementTree`, zero extra dependencies!)
to reconstruct verified audited financials for ABL, BOP, UBL, and ALL PSX-listed Commercial Banks
covering fiscal years 2021–2025.

Unit verification (SBP Financial Sector Analysis):
All monetary items in SBP Financial Statements Analysis of Financial Sector are in
PKR Thousands (e.g., ABL 2024 Total Assets ≈ 2,821,702,465 PKR Thousands = Rs 2.82 Trillion = 2,821,702.465 PKR Millions).
"""

from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import Module0Settings, get_settings

# Exact official mapping from SBP Financial Sector Bank Name -> Canonical PSX Ticker
SBP_BANK_TO_TICKER: Dict[str, str] = {
    "ALLIED BANK LTD.": "ABL",
    "THE BANK OF PUNJAB": "BOP",
    "UNITED BANK LTD.": "UBL",
    "ASKARI BANK LTD.": "AKBL",
    "BANK AL-HABIB LTD.": "BAHL",
    "BANK ALFALAH LTD.": "BAFL",
    "BANKISLAMI PAKISTAN LTD.": "BIPL",
    "BANK MAKRAMAH LIMITED": "BML",
    "FAYSAL BANK LTD.": "FABL",
    "HABIB BANK LTD.": "HBL",
    "HABIB METROPOLITAN BANK LTD.": "HMB",
    "JS BANK LTD.": "JSBL",
    "MCB BANK LTD.": "MCB",
    "MEEZAN BANK LTD.": "MEBL",
    "NATIONAL BANK OF PAKISTAN": "NBP",
    "SAMBA BANK LTD.": "SBL",
    "SILKBANK LIMITED": "SILK",
    "SONERI BANK LTD.": "SNBL",
    "STANDARD CHARTERED BANK (PAKISTAN) LTD.": "SCBPL",
    "THE BANK OF KHYBER": "BOK",
}


def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s or s.lower() in ("nan", "none", "-", "n/a", ""):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def extract_sbp_financial_sector_banks(
    xlsx_path: Optional[Path] = None,
    settings: Optional[Module0Settings] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Extract official audited 2021–2025 statements for all listed PSX commercial banks from SBP Excel."""
    settings = settings or get_settings()
    path = xlsx_path or (settings.psx_all_data_dir / "3_fundamentals_and_financials" / "sbp_fsa_financial_sector_2021_2025.xlsx")
    if not path.exists():
        return pd.DataFrame(), {"error": f"SBP financial sector Excel not found: {path}", "rows_extracted": 0}

    ns = {
        "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    }

    raw_rows: List[Dict[str, str]] = []
    with zipfile.ZipFile(path, "r") as z:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sroot = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sroot.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))

        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}

        sheet1_target = None
        for s in wb.findall(".//m:sheet", ns):
            if s.attrib.get("name") == "1":
                rid = s.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
                t = "xl/" + rid_to_target[rid].lstrip("/")
                sheet1_target = t[3:] if t.startswith("xl/xl/") else t
                break

        if not sheet1_target or sheet1_target not in z.namelist():
            return pd.DataFrame(), {"error": "Sheet '1' (Banks) not found in SBP workbook", "rows_extracted": 0}

        sh_root = ET.fromstring(z.read(sheet1_target))
        for row_el in sh_root.findall(".//m:sheetData/m:row", ns):
            rv: Dict[str, str] = {}
            for c in row_el.findall("m:c", ns):
                col_l = re.sub(r"\d+", "", c.attrib.get("r", ""))
                ctype = c.attrib.get("t", "")
                v_el = c.find("m:v", ns)
                if v_el is not None:
                    raw_v = v_el.text or ""
                    rv[col_l] = shared[int(raw_v)] if (ctype == "s" and raw_v.isdigit()) else raw_v
            if rv:
                raw_rows.append(rv)

    # Locate header row containing 'Bank Name' and year columns (2021..2025)
    header_idx = None
    year_cols: Dict[str, int] = {}
    for idx, r in enumerate(raw_rows[:15]):
        if str(r.get("C", "")).strip().lower() == "bank name":
            header_idx = idx
            for col_l, val in r.items():
                if re.fullmatch(r"20\d{2}", str(val).strip()):
                    year_cols[col_l] = int(str(val).strip())
            break

    if header_idx is None or not year_cols:
        return pd.DataFrame(), {"error": "Could not locate header/year columns in Sheet '1'", "rows_extracted": 0}

    # Accumulate (ticker, year) -> metrics dict
    bank_year_data: Dict[Tuple[str, int], Dict[str, Any]] = {}
    matched_banks: set[str] = set()

    for r in raw_rows[header_idx + 1 :]:
        bank_raw = str(r.get("C", "")).strip()
        item_raw = str(r.get("D", "")).strip()
        if not bank_raw or not item_raw:
            continue
        ticker = SBP_BANK_TO_TICKER.get(bank_raw.upper())
        if not ticker:
            continue
        matched_banks.add(ticker)

        item_low = item_raw.lower()
        for col_l, yr in year_cols.items():
            val = _to_float(r.get(col_l))
            if val is None:
                continue
            slot = bank_year_data.setdefault(
                (ticker, yr),
                {
                    "original_ticker": ticker,
                    "sbp_organization": bank_raw,
                    "source_dataset": "sbp_fsa_financial_sector_2021_2025",
                    "source_provider": "State Bank of Pakistan (FSA Financial Sector Sheet 1)",
                    "periodicity": "ANN",
                    "fiscal_year": yr,
                    "fiscal_period": str(yr),
                    "period_end_date": f"{yr}-12-31",  # All Pakistani commercial banks have Dec 31 fiscal year-end
                    "reported_unit": "PKR_THOUSANDS",
                },
            )
            if item_low.startswith("a. total equity"):
                slot["shareholders_equity_raw"] = val
            elif item_low.startswith("b. total liabilities"):
                slot["total_liabilities_raw"] = val
            elif item_low.startswith("c. total assets"):
                slot["total_assets_raw"] = val
            elif "1. markup/interest earned" in item_low:
                slot["_markup_earned_raw"] = val
            elif "6. non-markup/interest income" in item_low:
                slot["_non_markup_income_raw"] = val
            elif "3. net markup/interest income" in item_low and "after provisions" not in item_low:
                slot["_net_markup_income_raw"] = val
            elif "9. profit/(loss) before taxation" in item_low:
                slot["profit_before_tax_raw"] = val
            elif "10. profit/(loss) after taxation" in item_low:
                slot["net_income_raw"] = val
            elif "cash generated from operating activities" in item_low and "to profit" not in item_low:
                slot["operating_cash_flow_raw"] = val
            elif "earning per share" in item_low:
                slot["eps"] = val
            elif "return on equity (roe)" in item_low:
                slot["roe_pct_reported"] = val
            elif "return on assets (roa)" in item_low:
                slot["roa_pct_reported"] = val
            elif "2. borrowings from financial institutions" in item_low:
                slot["total_debt_raw"] = val

    out_rows: List[Dict[str, Any]] = []
    for (ticker, yr), d in sorted(bank_year_data.items()):
        # Total banking revenue = Markup/interest earned + Non-markup income (standard SBP banking convention)
        m_e = d.pop("_markup_earned_raw", None)
        nm_i = d.pop("_non_markup_income_raw", None)
        net_m = d.pop("_net_markup_income_raw", None)
        if m_e is not None:
            d["revenue_raw"] = m_e + (nm_i or 0.0)
        elif net_m is not None:
            d["revenue_raw"] = net_m + (nm_i or 0.0)
        else:
            d["revenue_raw"] = np.nan

        # Skip empty bank-year rows (e.g., if 2025 column is blank for a bank not yet published in SBP book)
        if all(pd.isna(d.get(k)) for k in ("total_assets_raw", "net_income_raw", "shareholders_equity_raw")):
            continue

        for col in (
            "revenue", "gross_profit", "operating_profit", "profit_before_tax", "net_income",
            "total_assets", "total_liabilities", "shareholders_equity", "total_debt",
            "operating_cash_flow", "free_cash_flow",
        ):
            raw_v = d.get(f"{col}_raw", np.nan)
            d[f"{col}_raw"] = raw_v
            d[f"{col}_pkr_millions"] = (float(raw_v) / 1000.0) if pd.notna(raw_v) else np.nan

        # Publication date is initially UNKNOWN until matched to official PSX DPS announcements!
        d["raw_publication_date"] = None
        d["publication_date"] = None
        d["publication_availability_status"] = "UNKNOWN"
        d["is_pit_eligible"] = False
        d["available_from_timestamp"] = None
        out_rows.append(d)

    out_df = pd.DataFrame(out_rows)

    # Verify accounting identity A == L + E on extracted SBP bank rows
    bs_ok = 0
    bs_total = 0
    if not out_df.empty:
        mask = out_df["total_assets_pkr_millions"].notna() & out_df["total_liabilities_pkr_millions"].notna() & out_df["shareholders_equity_pkr_millions"].notna()
        bs_total = int(mask.sum())
        if bs_total > 0:
            err = (out_df.loc[mask, "total_assets_pkr_millions"] - (out_df.loc[mask, "total_liabilities_pkr_millions"] + out_df.loc[mask, "shareholders_equity_pkr_millions"])).abs() / out_df.loc[mask, "total_assets_pkr_millions"].abs()
            bs_ok = int((err <= 0.02).sum())

    stats = {
        "source_file": str(path),
        "years_in_workbook": sorted(year_cols.values()),
        "psx_banks_extracted": sorted(matched_banks),
        "bank_count": len(matched_banks),
        "rows_extracted": len(out_df),
        "abl_bop_ubl_rows_extracted": int(out_df["original_ticker"].isin(["ABL", "BOP", "UBL"]).sum()) if not out_df.empty else 0,
        "accounting_identity_verified_rows": f"{bs_ok}/{bs_total}",
    }
    return out_df, stats
