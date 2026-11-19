"""Read-only dataset loaders for PSX news corpora and company/ticker metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import pandas as pd

from config.settings import Module2Settings, get_settings
from .schema_mapper import CanonicalArticle, SchemaMapper


@dataclass
class CompanyRecord:
    ticker: str
    company_name: str
    sector: str
    sector_category: str = ""
    isin: str = ""
    is_kse100: bool = False
    is_shariah: bool = False


class CompanyMetadataLoader:
    """Loads PSX company names, tickers, and sectors from read-only metadata files."""

    def __init__(self, settings: Optional[Module2Settings] = None) -> None:
        self.settings = settings or get_settings()

    def load_companies(self) -> Dict[str, CompanyRecord]:
        files = self.settings.discover_readonly_company_files()
        companies: Dict[str, CompanyRecord] = {}

        # 1. Primary rich KSE-100 / directory files
        for key in ("companies_clean", "psx_companies_directory"):
            path = files.get(key)
            if not path or not path.exists():
                continue
            df = pd.read_csv(path, low_memory=False)
            for row in df.to_dict(orient="records"):
                sym = str(row.get("symbol", "")).strip().upper()
                if not sym:
                    continue
                name = str(row.get("company_name") or row.get("name") or "").strip()
                sector = str(row.get("sector") or row.get("sectorName") or "").strip()
                sec_cat = str(row.get("sector_category") or row.get("sectorCategory") or "").strip()
                isin = str(row.get("isin") or "").strip()
                is_kse = bool(row.get("is_kse100", key == "psx_companies_directory"))
                is_shariah = bool(row.get("is_shariah", row.get("isShariah", False)))
                if sym not in companies or (name and not companies[sym].company_name):
                    companies[sym] = CompanyRecord(
                        ticker=sym,
                        company_name=name,
                        sector=sector,
                        sector_category=sec_cat,
                        isin=isin,
                        is_kse100=is_kse,
                        is_shariah=is_shariah,
                    )

        # 2. Sarmaya company profiles (adds full names for extra tickers)
        profiles_dir = files.get("sarmaya_company_profiles_dir")
        if profiles_dir and profiles_dir.is_dir():
            for pfile in profiles_dir.glob("*_profile.json"):
                try:
                    data = json.loads(pfile.read_text(encoding="utf-8", errors="ignore"))
                    sym = str(data.get("symbol") or pfile.stem.replace("_profile", "")).strip().upper()
                    name = str(data.get("company_name") or data.get("name") or "").strip()
                    sector = str(data.get("sector") or "").strip()
                    if sym and sym not in companies:
                        companies[sym] = CompanyRecord(
                            ticker=sym,
                            company_name=name,
                            sector=sector,
                        )
                    elif sym and name and not companies[sym].company_name:
                        companies[sym].company_name = name
                except Exception:
                    continue

        # 3. Full 508-ticker sector map (`stock_sectors.json`)
        sec_path = files.get("stock_sectors")
        if sec_path and sec_path.exists():
            try:
                sec_map = json.loads(sec_path.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(sec_map, dict):
                    for sym, sector in sec_map.items():
                        sym_u = str(sym).strip().upper()
                        if sym_u and sym_u not in companies:
                            companies[sym_u] = CompanyRecord(
                                ticker=sym_u,
                                company_name="",
                                sector=str(sector or "").strip(),
                            )
                        elif sym_u and sector and not companies[sym_u].sector:
                            companies[sym_u].sector = str(sector).strip()
            except Exception:
                pass

        return companies


class NewsDatasetLoader:
    """Read-only loader for all discovered PSX financial news datasets."""

    # Ordered from richest text coverage (full article text) to broadest historical coverage
    PRIMARY_SOURCES = (
        "news_articles_clean",
        "financial_news_historical_2002_2026",
        "master_news_corpus_complete",
        "live_news_cache",
    )

    def __init__(self, settings: Optional[Module2Settings] = None) -> None:
        self.settings = settings or get_settings()

    def list_available_sources(self) -> Dict[str, Path]:
        return self.settings.discover_readonly_news_files()

    def load_single_file(self, path: Path, origin_name: Optional[str] = None) -> List[CanonicalArticle]:
        origin = origin_name or path.stem
        suffix = path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(path, low_memory=False)
            return SchemaMapper.map_dataframe(df, dataset_origin=origin)
        if suffix == ".parquet":
            df = pd.read_parquet(path)
            return SchemaMapper.map_dataframe(df, dataset_origin=origin)
        if suffix == ".jsonl":
            articles: List[CanonicalArticle] = []
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    articles.append(SchemaMapper.map_record(json.loads(line), dataset_origin=origin))
            return articles
        if suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(raw, list):
                return [SchemaMapper.map_record(r, dataset_origin=origin) for r in raw if isinstance(r, dict)]
            if isinstance(raw, dict):
                for key in ("articles", "news", "items", "data"):
                    if isinstance(raw.get(key), list):
                        return [SchemaMapper.map_record(r, dataset_origin=origin) for r in raw[key] if isinstance(r, dict)]
            return []
        raise ValueError(f"Unsupported news dataset format: {suffix}")

    def iter_file_chunks(
        self,
        path: Path,
        origin_name: Optional[str] = None,
        chunk_size: int = 500,
    ) -> Iterator[List[CanonicalArticle]]:
        """Stream articles in chunks to avoid loading huge files into RAM unnecessarily."""
        origin = origin_name or path.stem
        suffix = path.suffix.lower()
        if suffix == ".csv":
            for chunk_df in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
                yield SchemaMapper.map_dataframe(chunk_df, dataset_origin=origin)
        elif suffix == ".jsonl":
            buf: List[CanonicalArticle] = []
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    buf.append(SchemaMapper.map_record(json.loads(line), dataset_origin=origin))
                    if len(buf) >= chunk_size:
                        yield buf
                        buf = []
            if buf:
                yield buf
        else:
            all_items = self.load_single_file(path, origin_name=origin)
            for i in range(0, len(all_items), chunk_size):
                yield all_items[i : i + chunk_size]

    def load_all_primary_sources(self) -> Tuple[List[CanonicalArticle], Dict[str, int]]:
        """Load all non-redundant primary news files in priority order (full-text first)."""
        available = self.list_available_sources()
        all_articles: List[CanonicalArticle] = []
        counts_by_file: Dict[str, int] = {}

        for name in self.PRIMARY_SOURCES:
            path = available.get(name)
            if not path or not path.exists():
                continue
            loaded = self.load_single_file(path, origin_name=name)
            counts_by_file[name] = len(loaded)
            all_articles.extend(loaded)

        return all_articles, counts_by_file
