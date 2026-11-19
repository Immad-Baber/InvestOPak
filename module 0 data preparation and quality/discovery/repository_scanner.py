"""Read-only repository scanner discovering datasets across all project locations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import Module0Settings, get_settings

DATA_EXTENSIONS = {".csv", ".gz", ".parquet", ".json", ".jsonl", ".xlsx", ".db", ".sqlite", ".pkl"}
SKIP_DIR_PARTS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".pytest_cache", "module 0 data preparation and quality"}


def _classify_category_and_provenance(path: Path) -> Dict[str, str]:
    low = str(path).lower()
    name = path.name.lower()

    if "1_market_and_prices" in low or "stocks" in low or "prices" in low or "ohlcv" in low or "corporate_payouts" in low or "corporate_actions" in low:
        cat = "Category A — Historical PSX Market Data"
    elif "technical_indicators" in low and "universe" not in name:
        cat = "Category B — Technical Analysis Data"
    elif "3_fundamentals" in low or "financial_statements" in low or "financials" in low or "sbp_fsa" in name:
        cat = "Category C — Fundamental Financial Data"
    elif "7_news_and_sentiment" in low or "news data" in low or "news_articles" in name or "financial_news" in name or "live_news" in name:
        cat = "Category D — Financial News Data"
    elif "8_companies_metadata" in low or "companies" in name or "constituents" in name or "stock_sectors" in name:
        cat = "Category E — Company Reference Data"
    elif "universe" in name or "walkforward" in low or "poc_results" in name or "metric_comparison" in name or "models" in low or "forward_testing" in low or "module 2" in low or "market_data.json" in name:
        cat = "Category F — Existing Derived Datasets"
    elif "5_corporate_announcements" in low or "6_audited_filing" in low:
        cat = "Category C/E — Exchange Announcements & Filings"
    else:
        cat = "Category F — Existing Derived / Other"

    # Raw vs derived
    if any(k in low for k in ("raw", "sbp_fsa", "original_documents", "pypsx", "psx_portal", "sarmaaya_all_historical")):
        stage = "RAW"
    elif any(k in low for k in ("clean", "processed", "universe", "technical_indicators", "walkforward", "poc_results", "sentiment_results", "module 2")):
        stage = "DERIVED"
    elif "cache" in low or "live_news" in name:
        stage = "CACHED"
    else:
        stage = "UNKNOWN"

    # Provenance
    if "sbp_fsa" in name:
        prov = "State Bank of Pakistan (SBP FSA Excel Archive)"
    elif "sarmaaya" in low or "sarmaya" in low:
        prov = "Sarmaaya.pk API / Historical Dump"
    elif "pypsx" in low:
        prov = "PyPSX Exchange API"
    elif "dps" in low or "psx_portal" in low:
        prov = "PSX Data Portal (dps.psx.com.pk)"
    elif "master_news_corpus" in name or "psx_sector_and_stock_news" in name:
        prov = "Scraped Pakistani Press (Tribune, Profit, DAWN, Business Recorder, Mettis)"
    elif "module 2" in low:
        prov = "InvestOPak Module 2 FinBERT Pipeline"
    elif "module 1" in low or "v3_verified" in name or "combined_universe" in name:
        prov = "InvestOPak Module 1 Feature Pipeline"
    elif "investopak.db" in name:
        prov = "InvestOPak Backend SQLite Database"
    else:
        prov = "UNKNOWN"

    return {"category": cat, "data_stage": stage, "provenance": prov}


def scan_repository_datasets(settings: Optional[Module0Settings] = None) -> Dict[str, Any]:
    """Scan key read-only roots and catalog individual datasets + folder collections."""
    settings = settings or get_settings()
    roots_to_scan = [
        settings.psx_all_data_dir,
        settings.investopak_dir,
        settings.module1_dir,
        settings.module2_dir,
    ]

    discovered_files: List[Dict[str, Any]] = []
    collection_dirs: Dict[str, Dict[str, Any]] = {}

    # Folders containing hundreds of per-ticker files are summarized as collection datasets
    COLLECTION_FOLDER_NAMES = {
        "individual_stocks_history",
        "yearly_market_dumps",
        "pypsx_ohlcv",
        "sarmaya_company_profiles",
        "psx_dps_announcements",
        "walkforward_evaluations",
        "raw_scraped_archives",
        "stocks",
        "prices",
        "psx_portal",
        "sarmaya",
        "original_documents",
    }

    seen_paths = set()
    for root in roots_to_scan:
        if not root.exists():
            continue
        for cur_root_str, dirs, files in root.walk() if hasattr(root, "walk") else []:
            pass
        # Standard os.walk for full Python compatibility
        import os

        for cur_root_str, dirs, files in os.walk(root):
            cur_root = Path(cur_root_str)
            if any(part in SKIP_DIR_PARTS for part in cur_root.parts):
                dirs[:] = []
                continue
            if cur_root.name in COLLECTION_FOLDER_NAMES:
                data_files = [f for f in files if Path(f).suffix.lower() in DATA_EXTENSIONS or f.lower().endswith(".pdf")]
                if data_files:
                    total_bytes = sum((cur_root / f).stat().st_size for f in data_files)
                    meta = _classify_category_and_provenance(cur_root)
                    collection_dirs[str(cur_root)] = {
                        "path": str(cur_root),
                        "file_count": len(data_files),
                        "total_size_mb": round(total_bytes / (1024 * 1024), 3),
                        "sample_files": sorted(data_files)[:5],
                        **meta,
                    }
                dirs[:] = []
                continue

            for fname in files:
                fpath = cur_root / fname
                ext = fpath.suffix.lower()
                if ext not in DATA_EXTENSIONS:
                    continue
                if fname.lower() in ("package.json", "package-lock.json", "tsconfig.json"):
                    continue
                key = str(fpath.resolve())
                if key in seen_paths:
                    continue
                seen_paths.add(key)
                meta = _classify_category_and_provenance(fpath)
                discovered_files.append(
                    {
                        "path": str(fpath),
                        "name": fname,
                        "format": ".csv.gz" if fname.lower().endswith(".csv.gz") else ext,
                        "size_mb": round(fpath.stat().st_size / (1024 * 1024), 3),
                        **meta,
                    }
                )

    return {
        "individual_files_count": len(discovered_files),
        "collection_folders_count": len(collection_dirs),
        "individual_files": sorted(discovered_files, key=lambda x: (x["category"], x["path"])),
        "collection_folders": sorted(collection_dirs.values(), key=lambda x: (x["category"], x["path"])),
    }
