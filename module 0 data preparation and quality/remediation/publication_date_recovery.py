"""Verifiable Publication Date Recovery Engine for Fundamental Statements (Remediation #1).

Recovers actual official PSX publication dates/timestamps for financial statements
by matching `(symbol, period_end_date, periodicity)` against primary official exchange
disclosures already present in the repository:
- `5_corporate_announcements/corporate_announcements_clean.csv` (20,884 PSX DPS announcements, 2015–2026)
- `5_corporate_announcements/sarmaaya_announcements.csv.gz` (21,525 PSX announcements, 2016–2026)
- `5_corporate_announcements/investify_announcements.csv.gz` (3,909 disclosures with exact minute-level UTC timestamps)
- `6_audited_filing_documents/original_document_index.csv` (411 verified downloaded DPS PDFs)

STRICT INTEGRITY RULES:
- NEVER fabricates publication dates.
- NEVER treats statutory deadlines (e.g., +120d / +45d) as actual publication dates.
- Requires explicit period-end date parsed directly from the official announcement title
  AND chronological consistency (`posting_date >= period_end_date` and `<= period_end_date + 210 days`).
- Preserves full traceable evidence (announcement_id, title, source file, document URL, precision).
"""

from __future__ import annotations

import calendar
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config.settings import Module0Settings, get_settings

PKT_TZ = timezone(timedelta(hours=5), name="PKT")

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

# Patterns for explicit period-end dates inside PSX DPS announcement titles
# Pattern 1: "June 30, 2026" or "September 30 2025"
PAT_MDY = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d{2})\b",
    re.IGNORECASE,
)
# Pattern 2: "30 June 2026" or "31st December, 2024" or "30-06-2025" / "30.06.2025"
PAT_DMY = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?[\s\-/\.]+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?,?[\s\-/\.]+(20\d{2})\b",
    re.IGNORECASE,
)
# Pattern 3: ISO "2026-06-30"
PAT_ISO = re.compile(r"\b(20\d{2})[-/](\d{2})[-/](\d{2})\b")
# Pattern 4: Numeric DD-MM-YYYY or DD/MM/YYYY (common in Pakistan: 30-06-2025, 31/12/2024)
PAT_NUM_DMY = re.compile(r"\b(\d{2})[-/\.](\d{2})[-/\.](20\d{2})\b")
# Pattern 5: "FY 2025" / "FY25" / "FY-2024" ONLY when explicitly coupled with "June 30" or "Year Ended"
PAT_MONTH_YEAR_ONLY = re.compile(
    r"\bended\s+(?:on\s+)?(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*,?\s*(20\d{2})\b",
    re.IGNORECASE,
)

# Announcement must actually be a financial results / financial statement disclosure (NOT board meeting notice beforehand!)
FINANCIAL_RESULT_RE = re.compile(
    r"\b(?:financial\s+results?|condensed\s+interim\s+financial|un-?audited\s+financial\s+statements?|"
    r"audited\s+financial\s+statements?|placement\s+of\s+(?:quarterly|annual|half-?yearly|financial)\s+(?:report|accounts|statements?)|"
    r"transmission\s+of\s+(?:quarterly|annual|half-?yearly|interim)\s+(?:report|accounts|financial\s+statements?)|"
    r"dispatch\s+of\s+(?:annual|quarterly)\s+report)\b",
    re.IGNORECASE,
)

# Exclude pre-release scheduling notices ("Board Meeting to consider...", "Notice of AGM", "Closed Period")
EXCLUDE_NON_RELEASE_RE = re.compile(
    r"\b(?:board\s+meeting\s+to\s+consider|notice\s+of\s+board\s+meeting|closed\s+period|"
    r"postponement\s+of\s+board|re-?scheduling\s+of\s+board|notice\s+of\s+(?:annual|extraordinary)\s+general\s+meeting|"
    r"notice\s+of\s+agm|corrigendum\s+to\s+notice\s+of|intimation\s+of\s+exemption)\b",
    re.IGNORECASE,
)

ANNUAL_CUE_RE = re.compile(r"\b(?:annual\s+(?:report|accounts|financial|audited)|year\s+ended|full\s+year|12\s+months?\s+ended)\b", re.IGNORECASE)
QUARTERLY_CUE_RE = re.compile(
    r"\b(?:quarter(?:ly)?|1st\s+quarter|2nd\s+quarter|3rd\s+quarter|first\s+quarter|second\s+quarter|third\s+quarter|"
    r"three\s+months?|six\s+months?|nine\s+months?|half[\s-]?year(?:ly)?|interim\s+(?:report|accounts|financial))\b",
    re.IGNORECASE,
)


def parse_period_end_from_title(title: str) -> Tuple[Optional[str], str]:
    """Extract (period_end_yyyy_mm_dd, periodicity_hint) strictly from an official announcement title."""
    if not title or not isinstance(title, str):
        return None, "UNKNOWN"

    t = title.strip()
    is_ann = bool(ANNUAL_CUE_RE.search(t))
    is_qtr = bool(QUARTERLY_CUE_RE.search(t))
    if is_qtr and not is_ann:
        per = "QTR"
    elif is_ann and not is_qtr:
        per = "ANN"
    elif is_qtr and is_ann:
        # e.g., "Quarterly Report for the period ended..." vs "Annual Report"
        per = "QTR" if "quarter" in t.lower() or "half" in t.lower() or "nine months" in t.lower() else "ANN"
    else:
        per = "UNKNOWN"

    # Try explicit date patterns
    m = PAT_ISO.search(t)
    if m:
        yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= dy <= 31:
            return f"{yr:04d}-{mo:02d}-{dy:02d}", per

    m = PAT_MDY.search(t)
    if m:
        mo = MONTH_MAP.get(m.group(1).lower().rstrip("."))
        dy, yr = int(m.group(2)), int(m.group(3))
        if mo and 1 <= dy <= 31:
            return f"{yr:04d}-{mo:02d}-{dy:02d}", per

    m = PAT_DMY.search(t)
    if m:
        dy = int(m.group(1))
        mo = MONTH_MAP.get(m.group(2).lower().rstrip("."))
        yr = int(m.group(3))
        if mo and 1 <= dy <= 31:
            return f"{yr:04d}-{mo:02d}-{dy:02d}", per

    m = PAT_NUM_DMY.search(t)
    if m:
        dy, mo, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= dy <= 31:
            return f"{yr:04d}-{mo:02d}-{dy:02d}", per

    m = PAT_MONTH_YEAR_ONLY.search(t)
    if m:
        mo = MONTH_MAP.get(m.group(1).lower().rstrip("."))
        yr = int(m.group(2))
        if mo:
            last_day = calendar.monthrange(yr, mo)[1]
            return f"{yr:04d}-{mo:02d}-{last_day:02d}", per

    return None, per


@dataclass
class FilingEvidenceRecord:
    symbol: str
    period_end_date: str
    periodicity_hint: str
    publication_date: str
    publication_timestamp: str
    timestamp_precision: str          # "DATETIME_VERIFIED" | "DATE_VERIFIED"
    disclosure_tier: str              # "FINANCIAL_RESULTS_RELEASE" (priority 1) | "REPORT_TRANSMISSION" (priority 2)
    announcement_id: str
    title: str
    document_url: str
    source_file: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PublicationDateRecoveryEngine:
    """Indexes official PSX DPS financial disclosures and matches them strictly to statements."""

    def __init__(self, settings: Optional[Module0Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.index: Dict[Tuple[str, str], List[FilingEvidenceRecord]] = {}
        self.source_stats: Dict[str, int] = {}
        self._build_disclosure_index()

    def _register_record(
        self,
        symbol: str,
        title: str,
        raw_pub_ts: Any,
        ann_id: str,
        doc_url: str,
        source_file: str,
    ) -> None:
        sym = str(symbol or "").strip().upper()
        ttl = str(title or "").strip()
        if not sym or not ttl:
            return
        if EXCLUDE_NON_RELEASE_RE.search(ttl):
            return
        if not FINANCIAL_RESULT_RE.search(ttl):
            return

        period_end, per_hint = parse_period_end_from_title(ttl)
        if not period_end:
            return

        # Parse posting date/timestamp cleanly
        if raw_pub_ts is None or (isinstance(raw_pub_ts, float) and pd.isna(raw_pub_ts)):
            return
        raw_s = str(raw_pub_ts).strip()
        if not raw_s or raw_s.lower() in ("nan", "none"):
            return

        ts_parsed = pd.to_datetime(raw_s, errors="coerce", utc=True)
        if pd.isna(ts_parsed):
            return
        dt_pkt = ts_parsed.to_pydatetime().astimezone(PKT_TZ)
        pub_date_str = dt_pkt.strftime("%Y-%m-%d")

        # Chronological sanity: cannot publish before period end, and must be within 210 days after period end
        pe_dt = pd.to_datetime(period_end, errors="coerce")
        if pd.isna(pe_dt):
            return
        lag_days = (pd.Timestamp(pub_date_str) - pe_dt).days
        if lag_days < 0 or lag_days > 210:
            return

        # Distinguish minute-level official DPS timestamp vs date-only posting date
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw_s):
            ts_prec = "DATE_VERIFIED"
            # Conservative end-of-trading-day availability (15:30:00+05:00) so no intraday lookahead occurs
            pub_iso = f"{pub_date_str}T{self.settings.psx_market_close_pkt}{self.settings.utc_offset}"
        else:
            ts_prec = "DATETIME_VERIFIED"
            pub_iso = dt_pkt.isoformat()

        is_direct_results = bool(re.search(r"\bfinancial\s+results?\b", ttl, re.IGNORECASE))
        tier = "FINANCIAL_RESULTS_RELEASE" if is_direct_results else "REPORT_TRANSMISSION"

        rec = FilingEvidenceRecord(
            symbol=sym,
            period_end_date=period_end,
            periodicity_hint=per_hint,
            publication_date=pub_date_str,
            publication_timestamp=pub_iso,
            timestamp_precision=ts_prec,
            disclosure_tier=tier,
            announcement_id=str(ann_id or ""),
            title=ttl[:250],
            document_url=str(doc_url or ""),
            source_file=source_file,
        )
        self.index.setdefault((sym, period_end), []).append(rec)

    def _build_disclosure_index(self) -> None:
        pad = self.settings.psx_all_data_dir

        # 1. original_document_index.csv (411 verified downloaded DPS PDFs with exact timestamps)
        p1 = pad / "6_audited_filing_documents" / "original_document_index.csv"
        if p1.exists():
            df = pd.read_csv(p1, low_memory=False)
            cnt_before = sum(len(v) for v in self.index.values())
            for r in df.to_dict(orient="records"):
                self._register_record(
                    r.get("symbol"), r.get("title"), r.get("announced_at"),
                    r.get("announcement_id"), r.get("pdf_url"), p1.name,
                )
            self.source_stats[p1.name] = sum(len(v) for v in self.index.values()) - cnt_before

        # 2. investify_announcements.csv.gz (3,909 official DPS filings with exact UTC timestamps)
        p2 = pad / "5_corporate_announcements" / "investify_announcements.csv.gz"
        if p2.exists():
            df = pd.read_csv(p2, usecols=["symbol", "externalId", "announcedAt", "title", "pdfUrl"], low_memory=False)
            cnt_before = sum(len(v) for v in self.index.values())
            for r in df.to_dict(orient="records"):
                self._register_record(
                    r.get("symbol"), r.get("title"), r.get("announcedAt"),
                    r.get("externalId"), r.get("pdfUrl"), p2.name,
                )
            self.source_stats[p2.name] = sum(len(v) for v in self.index.values()) - cnt_before

        # 3. corporate_announcements_clean.csv (20,884 PSX DPS announcements, 2015–2026)
        p3 = pad / "5_corporate_announcements" / "corporate_announcements_clean.csv"
        if p3.exists():
            df = pd.read_csv(p3, low_memory=False)
            cnt_before = sum(len(v) for v in self.index.values())
            for r in df.to_dict(orient="records"):
                self._register_record(
                    r.get("symbol"), r.get("title"), r.get("posting_date"),
                    r.get("announcement_id"), r.get("document_url"), p3.name,
                )
            self.source_stats[p3.name] = sum(len(v) for v in self.index.values()) - cnt_before

        # 4. sarmaaya_announcements.csv.gz (21,525 PSX announcements, 2016–2026)
        p4 = pad / "5_corporate_announcements" / "sarmaaya_announcements.csv.gz"
        if p4.exists():
            df = pd.read_csv(p4, usecols=["symbol", "sysAnnouncementId", "announcementTitle", "postingDate", "attachments"], low_memory=False)
            cnt_before = sum(len(v) for v in self.index.values())
            for r in df.to_dict(orient="records"):
                self._register_record(
                    r.get("symbol"), r.get("announcementTitle"), r.get("postingDate"),
                    r.get("sysAnnouncementId"), r.get("attachments"), p4.name,
                )
            self.source_stats[p4.name] = sum(len(v) for v in self.index.values()) - cnt_before

        # Sort each bucket: FINANCIAL_RESULTS_RELEASE before REPORT_TRANSMISSION, DATETIME before DATE, earliest date first
        tier_rank = {"FINANCIAL_RESULTS_RELEASE": 0, "REPORT_TRANSMISSION": 1}
        prec_rank = {"DATETIME_VERIFIED": 0, "DATE_VERIFIED": 1}
        for key in self.index:
            self.index[key].sort(
                key=lambda x: (tier_rank.get(x.disclosure_tier, 9), x.publication_date, prec_rank.get(x.timestamp_precision, 9))
            )

    def match_statement(
        self,
        symbol: str,
        period_end_date: Optional[str],
        periodicity: str,
    ) -> Optional[FilingEvidenceRecord]:
        """Find the best verified official PSX filing match for `(symbol, period_end_date, periodicity)`."""
        if not symbol or not period_end_date or str(period_end_date).lower() in ("nan", "none", ""):
            return None

        sym = str(symbol).strip().upper()
        pe_dt = pd.to_datetime(period_end_date, errors="coerce")
        if pd.isna(pe_dt):
            return None

        per_u = str(periodicity or "").upper()
        want_ann = per_u.startswith("ANN")
        want_qtr = per_u.startswith("QTR")

        # Check exact period_end_date first, then +/- 2 days (for Feb 28/29 or month-end rounding)
        candidates: List[FilingEvidenceRecord] = []
        for delta in (0, -1, 1, -2, 2):
            probe = (pe_dt + pd.Timedelta(days=delta)).strftime("%Y-%m-%d")
            hits = self.index.get((sym, probe))
            if hits:
                candidates.extend(hits)
                if delta == 0:
                    break

        if not candidates:
            return None

        # Filter by matching periodicity when both sides are known
        filtered = []
        for c in candidates:
            if want_ann and c.periodicity_hint == "QTR":
                continue
            if want_qtr and c.periodicity_hint == "ANN":
                continue
            filtered.append(c)

        if not filtered:
            return None

        # Prefer FINANCIAL_RESULTS_RELEASE over REPORT_TRANSMISSION, and earliest public release date
        tier_rank = {"FINANCIAL_RESULTS_RELEASE": 0, "REPORT_TRANSMISSION": 1}
        prec_rank = {"DATETIME_VERIFIED": 0, "DATE_VERIFIED": 1}
        filtered.sort(
            key=lambda x: (tier_rank.get(x.disclosure_tier, 9), x.publication_date, prec_rank.get(x.timestamp_precision, 9))
        )
        return filtered[0]

    def summary(self) -> Dict[str, Any]:
        unique_syms = len({k[0] for k in self.index})
        total_indexed = sum(len(v) for v in self.index.values())
        return {
            "indexed_source_counts": self.source_stats,
            "total_verified_disclosure_entries": total_indexed,
            "unique_symbol_period_end_keys": len(self.index),
            "unique_symbols_in_disclosure_index": unique_syms,
        }
