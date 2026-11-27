"""Canonical PSX Company & Ticker Registry (Section 8).

Provides historically aware ticker mapping, canonical company IDs, standardized
sectors, financial-vs-nonfinancial sector classification, and entity-mismatch guards
(such as catching SBP non-financial records mis-mapped to Commercial Bank tickers).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config.settings import Module0Settings, get_settings

# Verified PSX historical ticker renames & mergers with approximate effective dates
# Format: old_ticker -> (canonical_ticker, change_type, effective_from, effective_to, mapping_source, notes)
HISTORICAL_TICKER_CHANGES: Dict[str, Tuple[str, str, Optional[str], Optional[str], str, str]] = {
    "SHEL": ("WAFI", "RENAMED", "2024-11-01", None, "PSX_OFFICIAL_RENAME", "Shell Pakistan Limited renamed to Wafi Energy Pakistan Limited"),
    "FFBL": ("FFC", "MERGED", "2024-12-31", None, "PSX_OFFICIAL_MERGER", "Fauji Fertilizer Bin Qasim merged into Fauji Fertilizer Company"),
    "BYCO": ("CNERGY", "RENAMED", "2022-01-01", None, "PSX_OFFICIAL_RENAME", "Byco Petroleum Pakistan renamed to Cnergyico PK Limited"),
    "KESC": ("KEL", "RENAMED", "2014-01-20", None, "PSX_OFFICIAL_RENAME", "Karachi Electric Supply Company renamed to K-Electric Limited"),
    "ICI": ("LCI", "RENAMED", "2022-12-28", None, "PSX_OFFICIAL_RENAME", "ICI Pakistan Limited renamed to Lucky Core Industries Limited"),
    "EFOODS": ("FCEPL", "RENAMED", "2019-07-01", None, "PSX_OFFICIAL_RENAME", "Engro Foods Limited renamed to FrieslandCampina Engro Pakistan Limited"),
    "MPCL": ("MARI", "RENAMED", "2012-11-01", None, "PSX_OFFICIAL_RENAME", "Mari Petroleum Company Limited (now Mari Energies Limited)"),
    "NIB": ("MCB", "MERGED", "2017-07-07", None, "PSX_OFFICIAL_MERGER", "NIB Bank merged into MCB Bank Limited"),
    "KASBB": ("BIPL", "MERGED", "2015-05-07", None, "PSX_OFFICIAL_MERGER", "KASB Bank amalgamated with BankIslami Pakistan Limited"),
    "HASCOL": ("HASCOL", "ACTIVE_RESTRUCTURED", None, None, "PSX_DIRECTORY", "Active ticker; underwent debt restructuring"),
}

FINANCIAL_SECTORS = frozenset(
    {
        "COMMERCIAL BANKS",
        "BANKS",
        "INSURANCE",
        "INV. BANKS / INV. COS. / SECURITIES COS.",
        "INVESTMENT BANKS",
        "MODARABAS",
        "LEASING COMPANIES",
        "CLOSE - END MUTUAL FUND",
        "EXCHANGE TRADED FUNDS",
        "REAL ESTATE INVESTMENT TRUST",
    }
)

# Standardized sector name normalization map
SECTOR_CANONICAL_MAP: Dict[str, str] = {
    "COMMERCIAL BANKS": "Commercial Banks",
    "BANKS": "Commercial Banks",
    "CEMENT": "Cement",
    "OIL & GAS EXPLORATION COMPANIES": "Oil & Gas Exploration Companies",
    "OIL & GAS MARKETING COMPANIES": "Oil & Gas Marketing Companies",
    "REFINERY": "Refinery",
    "FERTILIZER": "Fertilizer",
    "POWER GENERATION & DISTRIBUTION": "Power Generation & Distribution",
    "TECHNOLOGY & COMMUNICATION": "Technology & Communication",
    "PHARMACEUTICALS": "Pharmaceuticals",
    "AUTOMOBILE ASSEMBLER": "Automobile Assembler",
    "AUTOMOBILE PARTS & ACCESSORIES": "Automobile Parts & Accessories",
    "CHEMICAL": "Chemical",
    "TEXTILE COMPOSITE": "Textile Composite",
    "TEXTILE SPINNING": "Textile Spinning",
    "TEXTILE WEAVING": "Textile Weaving",
    "ENGINEERING": "Engineering",
    "FOOD & PERSONAL CARE PRODUCTS": "Food & Personal Care Products",
    "INSURANCE": "Insurance",
    "TRANSPORT": "Transport",
    "PAPER & BOARD": "Paper & Board",
    "GLASS & CERAMICS": "Glass & Ceramics",
    "CABLE & ELECTRICAL GOODS": "Cable & Electrical Goods",
    "SUGAR & ALLIED INDUSTRIES": "Sugar & Allied Industries",
    "TOBACCO": "Tobacco",
    "LEATHER & TANNERIES": "Leather & Tanneries",
    "PROPERTY": "Property",
    "REAL ESTATE INVESTMENT TRUST": "Real Estate Investment Trust",
    "INV. BANKS / INV. COS. / SECURITIES COS.": "Investment Banks & Securities",
    "MISCELLANEOUS": "Miscellaneous",
}


def normalize_sector(raw_sector: Optional[str]) -> str:
    if not raw_sector or str(raw_sector).strip().lower() in ("", "nan", "none", "unknown"):
        return "UNKNOWN"
    s = re.sub(r"\s+", " ", str(raw_sector).strip())
    return SECTOR_CANONICAL_MAP.get(s.upper(), s)


def is_financial_sector(sector: Optional[str]) -> bool:
    if not sector:
        return False
    up = str(sector).strip().upper()
    return up in FINANCIAL_SECTORS or any(k in up for k in ("BANK", "INSURANCE", "MODARABA", "LEASING", "MUTUAL FUND", "SECURITIES"))


@dataclass
class CompanyRegistryEntry:
    canonical_company_id: str
    canonical_ticker: str
    company_name: str
    sector_canonical: str
    is_financial_sector: bool
    isin: str = ""
    is_kse100: bool = False
    is_shariah: bool = False
    is_active: bool = True
    mapping_source: str = "PSX_METADATA"
    verification_status: str = "VERIFIED"
    historical_tickers: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PSXTickerRegistry:
    """Single source of truth for PSX company identifiers, historical ticker mappings & entity checks."""

    def __init__(self, settings: Optional[Module0Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.companies: Dict[str, CompanyRegistryEntry] = {}
        self.mapping_rows: List[Dict[str, Any]] = []
        self._load_from_readonly_metadata()

    def _load_from_readonly_metadata(self) -> None:
        paths = self.settings.key_source_paths()

        # 1. companies_clean.csv & psx_companies_directory.csv (authoritative KSE-100 metadata)
        for key in ("companies_clean", "psx_companies_directory"):
            p = paths.get(key)
            if not p or not p.exists():
                continue
            df = pd.read_csv(p, low_memory=False)
            for row in df.to_dict(orient="records"):
                sym = str(row.get("symbol", "")).strip().upper()
                if not sym:
                    continue
                cname = str(row.get("company_name") or row.get("name") or "").strip()
                raw_sec = str(row.get("sector") or row.get("sectorName") or "").strip()
                sec = normalize_sector(raw_sec)
                isin = str(row.get("isin") or "").strip()
                cid = f"PSX:{isin}" if isin and isin.lower() != "nan" else f"PSX:{sym}"
                is_kse = bool(row.get("is_kse100", key == "psx_companies_directory"))
                is_shariah = bool(row.get("is_shariah", row.get("isShariah", False)))
                is_active = bool(row.get("is_active", True))

                if sym not in self.companies:
                    self.companies[sym] = CompanyRegistryEntry(
                        canonical_company_id=cid,
                        canonical_ticker=sym,
                        company_name=cname,
                        sector_canonical=sec,
                        is_financial_sector=is_financial_sector(raw_sec),
                        isin=isin if isin.lower() != "nan" else "",
                        is_kse100=is_kse,
                        is_shariah=is_shariah,
                        is_active=is_active,
                        mapping_source=key,
                        verification_status="VERIFIED_PSX_DIRECTORY",
                    )

        # 2. Sarmaya company profiles (adds verified names for extra tickers)
        prof_dir = paths.get("sarmaya_company_profiles_dir")
        if prof_dir and prof_dir.is_dir():
            for pfile in prof_dir.glob("*_profile.json"):
                try:
                    data = json.loads(pfile.read_text(encoding="utf-8", errors="ignore"))
                    sym = str(data.get("symbol") or pfile.stem.replace("_profile", "")).strip().upper()
                    cname = str(data.get("company_name") or data.get("name") or "").strip()
                    sec = normalize_sector(data.get("sector"))
                    if sym and sym not in self.companies:
                        self.companies[sym] = CompanyRegistryEntry(
                            canonical_company_id=f"PSX:{sym}",
                            canonical_ticker=sym,
                            company_name=cname,
                            sector_canonical=sec,
                            is_financial_sector=is_financial_sector(sec),
                            mapping_source="sarmaya_company_profiles",
                            verification_status="VERIFIED_SARMAYA_PROFILE",
                        )
                    elif sym and cname and not self.companies[sym].company_name:
                        self.companies[sym].company_name = cname
                except Exception:
                    continue

        # 3. stock_sectors.json (full 508-ticker PSX sector map)
        sec_path = paths.get("stock_sectors")
        if sec_path and sec_path.exists():
            try:
                sec_map = json.loads(sec_path.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(sec_map, dict):
                    for sym, raw_sec in sec_map.items():
                        sym_u = str(sym).strip().upper()
                        sec = normalize_sector(raw_sec)
                        if sym_u and sym_u not in self.companies:
                            self.companies[sym_u] = CompanyRegistryEntry(
                                canonical_company_id=f"PSX:{sym_u}",
                                canonical_ticker=sym_u,
                                company_name="",
                                sector_canonical=sec,
                                is_financial_sector=is_financial_sector(raw_sec),
                                mapping_source="stock_sectors_json",
                                verification_status="SECTOR_MAPPED_NAME_MISSING",
                            )
            except Exception:
                pass

        # 4. Build explicit mapping table including historical ticker renames/mergers
        self.mapping_rows = []
        for sym, entry in sorted(self.companies.items()):
            self.mapping_rows.append(
                {
                    "original_company_id": entry.isin or sym,
                    "canonical_company_id": entry.canonical_company_id,
                    "original_ticker": sym,
                    "canonical_ticker": sym,
                    "company_name": entry.company_name,
                    "sector_canonical": entry.sector_canonical,
                    "is_financial_sector": entry.is_financial_sector,
                    "change_type": "ACTIVE_IDENTITY",
                    "effective_from": None,
                    "effective_to": None,
                    "mapping_source": entry.mapping_source,
                    "verification_status": entry.verification_status,
                }
            )

        for old_t, (canon_t, ctype, eff_from, eff_to, msrc, notes) in HISTORICAL_TICKER_CHANGES.items():
            if old_t == canon_t:
                continue
            target = self.companies.get(canon_t)
            if target and old_t not in target.historical_tickers:
                target.historical_tickers.append(old_t)
            self.mapping_rows.append(
                {
                    "original_company_id": f"HIST:{old_t}",
                    "canonical_company_id": target.canonical_company_id if target else f"PSX:{canon_t}",
                    "original_ticker": old_t,
                    "canonical_ticker": canon_t,
                    "company_name": target.company_name if target else notes,
                    "sector_canonical": target.sector_canonical if target else "UNKNOWN",
                    "is_financial_sector": target.is_financial_sector if target else False,
                    "change_type": ctype,
                    "effective_from": eff_from,
                    "effective_to": eff_to,
                    "mapping_source": msrc,
                    "verification_status": "VERIFIED_HISTORICAL_CHANGE",
                }
            )

    def resolve(
        self,
        raw_ticker: str,
        as_of_date: Optional[str] = None,
        preserve_pre_change_ticker: bool = False,
    ) -> Dict[str, Any]:
        """Resolve a ticker symbol with historical awareness.

        If `preserve_pre_change_ticker=True` and `as_of_date < effective_from`, keeps the
        historical symbol as the point-in-time trading ticker while still exposing `canonical_ticker`.
        """
        t = str(raw_ticker or "").strip().upper()
        if not t or t in ("NAN", "NONE"):
            return {"original_ticker": t, "canonical_ticker": None, "canonical_company_id": None, "status": "EMPTY_TICKER"}

        # Reject obvious mis-ingested filename symbols (e.g. PSX_2025_FULL_DATA)
        if t.startswith("PSX_") and "FULL_DATA" in t:
            return {"original_ticker": t, "canonical_ticker": None, "canonical_company_id": None, "status": "INVALID_FILENAME_SYMBOL"}

        if t in HISTORICAL_TICKER_CHANGES and HISTORICAL_TICKER_CHANGES[t][0] != t:
            canon_t, ctype, eff_from, _, msrc, _ = HISTORICAL_TICKER_CHANGES[t]
            entry = self.companies.get(canon_t)
            pit_ticker = t if (preserve_pre_change_ticker and as_of_date and eff_from and str(as_of_date)[:10] < eff_from) else canon_t
            return {
                "original_ticker": t,
                "canonical_ticker": canon_t,
                "point_in_time_ticker": pit_ticker,
                "canonical_company_id": entry.canonical_company_id if entry else f"PSX:{canon_t}",
                "sector_canonical": entry.sector_canonical if entry else "UNKNOWN",
                "is_financial_sector": entry.is_financial_sector if entry else False,
                "change_type": ctype,
                "effective_from": eff_from,
                "status": "MAPPED_HISTORICAL",
                "mapping_source": msrc,
            }

        entry = self.companies.get(t)
        if entry:
            return {
                "original_ticker": t,
                "canonical_ticker": entry.canonical_ticker,
                "point_in_time_ticker": entry.canonical_ticker,
                "canonical_company_id": entry.canonical_company_id,
                "sector_canonical": entry.sector_canonical,
                "is_financial_sector": entry.is_financial_sector,
                "change_type": "ACTIVE_IDENTITY",
                "effective_from": None,
                "status": "VERIFIED",
                "mapping_source": entry.mapping_source,
            }

        return {
            "original_ticker": t,
            "canonical_ticker": None,
            "point_in_time_ticker": None,
            "canonical_company_id": None,
            "sector_canonical": "UNKNOWN",
            "is_financial_sector": False,
            "status": "UNKNOWN_TICKER",
        }

    def check_sbp_entity_mismatch(self, ticker: str, sbp_org_name: Optional[str]) -> Tuple[bool, Optional[str]]:
        """Detect misattributed SBP non-financial records mapped onto unrelated PSX companies.

        Example observed in real data: ticker `ABL` (Allied Bank Limited — Commercial Bank)
        tagged with SBP non-financial entity `340208 - S.G. Allied Businesses Ltd. (Formerly: S.G. Fibers Ltd.)`.
        """
        if not sbp_org_name or str(sbp_org_name).strip().lower() in ("", "nan", "none"):
            return False, None
        org = str(sbp_org_name).strip()
        if org.upper().startswith("PSX-"):
            return False, None
        entry = self.companies.get(str(ticker).strip().upper())
        if not entry or not entry.company_name:
            return False, None

        org_low = org.lower()
        name_low = entry.company_name.lower()

        # Rule 1: Commercial Bank ticker paired with a non-bank / textile / fiber / sugar / cement SBP org
        if entry.is_financial_sector and "bank" in name_low:
            if not any(k in org_low for k in ("bank", "banking", "islami", "habib", "meezan", "askari", "soneri", "alfalah", "faysal", "mcb", "ubl", "nbp", "scb")):
                return True, f"Commercial bank ticker {ticker} ({entry.company_name}) mis-mapped to non-bank SBP entity '{org}'"
            if any(k in org_low for k in ("fibers", "textile", "spinning", "weaving", "allied businesses", "sugar", "cement")):
                return True, f"Commercial bank ticker {ticker} ({entry.company_name}) mis-mapped to non-financial SBP entity '{org}'"

        # Rule 2: Zero significant word overlap between registered company name and SBP org name
        stop = {"limited", "ltd", "pakistan", "company", "corp", "corporation", "the", "of", "and", "mills", "industries", "formerly", "pvt"}
        name_words = {w for w in re.findall(r"[a-z]{3,}", name_low) if w not in stop}
        org_words = {w for w in re.findall(r"[a-z]{3,}", org_low) if w not in stop}
        if name_words and org_words and name_words.isdisjoint(org_words):
            return True, f"Zero core name overlap between {ticker} ({entry.company_name}) and SBP entity '{org}'"

        return False, None

    def to_mapping_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.mapping_rows)

    def to_companies_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([c.to_dict() for c in sorted(self.companies.values(), key=lambda x: x.canonical_ticker)])
