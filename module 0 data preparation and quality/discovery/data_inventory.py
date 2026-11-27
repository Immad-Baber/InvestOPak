"""Phase 1 — Complete Data Inventory Builder.

Profiles EVERY key dataset across Categories A–F and writes:
- `artifacts/metrics/complete_data_inventory.json`
- `artifacts/reports/complete_data_inventory.md`
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config.settings import Module0Settings, get_settings
from connectors.database_reader import ReadOnlyDatabaseConnector
from connectors.parquet_reader import inspect_excel_readonly
from .repository_scanner import _classify_category_and_provenance, scan_repository_datasets

DATE_COL_CANDIDATES = ("trading_date", "date", "published_at", "publication_timestamp", "period_end_date", "period_end", "announcement_date", "filing_date", "created_at")
TICKER_COL_CANDIDATES = ("symbol", "ticker", "index_symbol", "tickers")
ID_COL_CANDIDATES = ("article_id", "news_id", "isin", "symbol", "ticker", "id", "url")
TZ_PATTERN = re.compile(r"(?:[+-]\d{2}:?\d{2}|Z)$")


def _profile_tabular_dataset(path: Path, max_rows_for_deep_profile: int = 600_000) -> Dict[str, Any]:
    meta = _classify_category_and_provenance(path)
    fmt = ".csv.gz" if path.name.lower().endswith(".csv.gz") else path.suffix.lower()
    size_mb = round(path.stat().st_size / (1024 * 1024), 3)

    base: Dict[str, Any] = {
        "path": str(path),
        "name": path.name,
        "category": meta["category"],
        "provenance": meta["provenance"],
        "data_stage": meta["data_stage"],
        "format": fmt,
        "size_mb": size_mb,
        "row_count": None,
        "column_count": None,
        "columns_and_dtypes": {},
        "earliest_date": None,
        "latest_date": None,
        "ticker_coverage": None,
        "missing_value_pct_overall": None,
        "missing_value_pct_by_col_top5": {},
        "duplicate_row_count": None,
        "invalid_record_count": 0,
        "available_identifiers": [],
        "timestamps_timezone_aware": False,
        "safe_for_historical_ml": "NEEDS_REVIEW",
        "ml_safety_notes": [],
    }

    try:
        if fmt == ".parquet":
            df = pd.read_parquet(path)
        elif fmt in (".csv", ".csv.gz"):
            # For very large files (>40 MB), profile efficiently
            if size_mb > 45:
                row_cnt = 0
                sample_df = None
                for i, ch in enumerate(pd.read_csv(path, chunksize=200_000, low_memory=False)):
                    row_cnt += len(ch)
                    if i == 0:
                        sample_df = ch
                df = sample_df if sample_df is not None else pd.DataFrame()
                base["row_count"] = row_cnt
                base["ml_safety_notes"].append(f"Deep stats profiled on first {len(df):,} of {row_cnt:,} rows.")
            else:
                df = pd.read_csv(path, low_memory=False)
        elif fmt == ".xlsx":
            xl_info = inspect_excel_readonly(path)
            base["excel_sheets"] = xl_info
            base["safe_for_historical_ml"] = "NO_RAW_EXCEL_NEEDS_EXTRACTION_AND_PIT_AUDIT"
            base["ml_safety_notes"].append("Raw multi-sheet Excel archive; lacks verified publication timestamps.")
            return base
        elif fmt == ".json":
            raw = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(raw, list):
                df = pd.DataFrame(raw) if raw and isinstance(raw[0], dict) else pd.DataFrame({"value": raw})
            elif isinstance(raw, dict):
                base["row_count"] = len(raw)
                base["column_count"] = 2
                base["columns_and_dtypes"] = {"key": "str", "value": "object"}
                base["available_identifiers"] = ["key"]
                base["safe_for_historical_ml"] = "REFERENCE_OR_CACHE_ONLY"
                return base
            else:
                return base
        elif fmt == ".jsonl":
            rows = []
            tot = 0
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.strip():
                        tot += 1
                        if len(rows) < 5000:
                            rows.append(json.loads(line))
            df = pd.DataFrame(rows)
            base["row_count"] = tot
        else:
            return base
    except Exception as exc:
        base["error"] = f"{type(exc).__name__}: {exc}"
        base["safe_for_historical_ml"] = "UNREADABLE"
        return base

    if base["row_count"] is None:
        base["row_count"] = int(len(df))
    base["column_count"] = int(len(df.columns))
    base["columns_and_dtypes"] = {str(c): str(dt) for c, dt in df.dtypes.items()}

    if df.empty:
        base["safe_for_historical_ml"] = "EMPTY"
        return base

    # Identifiers
    low_cols = {str(c).lower(): str(c) for c in df.columns}
    base["available_identifiers"] = [low_cols[c] for c in ID_COL_CANDIDATES if c in low_cols]

    # Missingness
    null_pcts = (df.isna().mean() * 100.0).round(2)
    base["missing_value_pct_overall"] = round(float(df.isna().mean().mean() * 100.0), 2)
    base["missing_value_pct_by_col_top5"] = {
        str(k): float(v) for k, v in null_pcts.sort_values(ascending=False).head(5).items() if v > 0
    }

    # Exact duplicate rows (hashable subset if list columns exist)
    try:
        base["duplicate_row_count"] = int(df.duplicated().sum())
    except TypeError:
        base["duplicate_row_count"] = int(df.astype(str).duplicated().sum())

    # Ticker coverage
    ticker_col = next((low_cols[c] for c in TICKER_COL_CANDIDATES if c in low_cols), None)
    if ticker_col:
        base["ticker_coverage"] = int(df[ticker_col].dropna().astype(str).nunique())
    else:
        base["ticker_coverage"] = 0

    # Date range & timezone awareness
    date_col = next((low_cols[c] for c in DATE_COL_CANDIDATES if c in low_cols), None)
    if date_col:
        raw_s = df[date_col].dropna().astype(str)
        if not raw_s.empty:
            tz_hits = raw_s.head(200).str.contains(TZ_PATTERN, regex=True).mean()
            base["timestamps_timezone_aware"] = bool(tz_hits >= 0.5)
        parsed = pd.to_datetime(df[date_col], errors="coerce", utc=True)
        invalid_dates = int(parsed.isna().sum() - df[date_col].isna().sum())
        base["invalid_record_count"] += max(0, invalid_dates)
        valid_dt = parsed.dropna()
        if not valid_dt.empty:
            base["earliest_date"] = valid_dt.min().strftime("%Y-%m-%d")
            base["latest_date"] = valid_dt.max().strftime("%Y-%m-%d")

    # Domain-specific invalid & ML safety diagnostics
    notes: List[str] = list(base["ml_safety_notes"])
    safe = "YES_WITH_VALIDATION"

    # Market OHLCV checks
    if {"open", "high", "low", "close"}.issubset(low_cols.keys()):
        o = pd.to_numeric(df[low_cols["open"]], errors="coerce")
        h = pd.to_numeric(df[low_cols["high"]], errors="coerce")
        l = pd.to_numeric(df[low_cols["low"]], errors="coerce")
        c = pd.to_numeric(df[low_cols["close"]], errors="coerce")
        bad_ohlc = int(((h < l) | (c <= 0) | (o < l) | (o > h) | (c < l) | (c > h)).fillna(False).sum())
        base["invalid_record_count"] += bad_ohlc
        flat_bar_pct = float(((o == h) & (h == l) & (l == c)).mean() * 100.0)
        if flat_bar_pct > 50.0:
            notes.append(f"{flat_bar_pct:.1f}% of rows are flat O=H=L=C bars (close-only source; unsuitable for ATR/intraday range indicators).")
        if not ticker_col:
            safe = "NO_MISSING_TICKER_IDENTIFIER"
            notes.append("No ticker/symbol column present; cannot attribute rows to individual PSX stocks.")

    # Technical warm-up check
    if "sma_200" in low_cols and date_col:
        first_sma200_null = bool(pd.isna(df[low_cols["sma_200"]].iloc[0]))
        if not first_sma200_null:
            safe = "NO_WARMUP_DISTORTION"
            notes.append("sma_200 is non-NaN on row 0 (min_periods=1 distortion during warm-up period).")

    # Fundamental PIT check
    if "Category C" in base["category"]:
        has_pub = any(k in low_cols for k in ("publication_date", "filing_date", "published_at"))
        if not has_pub:
            safe = "NO_UNVERIFIED_PUBLICATION_DATES"
            notes.append("Contains period_end_date only without verified publication timestamp; unsafe for strict PIT ML.")
        elif "is_verified" in low_cols:
            ver_cnt = int(df[low_cols["is_verified"]].astype(str).str.lower().isin({"true", "1"}).sum())
            notes.append(f"Contains {ver_cnt}/{len(df)} verified publication timestamps; unverified rows must be excluded from strict PIT ML.")
            safe = "PARTIAL_VERIFIED_ROWS_ONLY"

    # News checks
    if "Category D" in base["category"]:
        if "sentiment_label" in low_cols:
            notes.append("Pre-existing sentiment_label is rule/model-generated, NOT human-verified ground truth.")
        if not base["timestamps_timezone_aware"]:
            notes.append("Publication dates are date-only / timezone-naive; normalize to Asia/Karachi (+05:00).")

    # Derived checks
    if "Category F" in base["category"]:
        notes.append("Derived/model-generated dataset; audit lineage and leakage before reuse.")

    base["safe_for_historical_ml"] = safe
    base["ml_safety_notes"] = notes
    return base


def build_complete_data_inventory(settings: Optional[Module0Settings] = None) -> Dict[str, Any]:
    """Run Phase 1 complete repository & database audit and write JSON + Markdown reports."""
    settings = settings or get_settings()
    settings.ensure_artifact_dirs()

    # 1. Read-only database inspection
    db_conn = ReadOnlyDatabaseConnector(
        sqlite_path=settings.sqlite_db_path,
        postgres_url=settings.read_postgres_url(),
    )
    db_audit = db_conn.inspect_all()

    # 2. Repository scan
    scan = scan_repository_datasets(settings)

    # 3. Deep profile every major curated dataset + all Excel workbooks in psx all data
    key_paths = settings.key_source_paths()
    profiled: List[Dict[str, Any]] = []
    seen_resolved = set()

    for label, p in key_paths.items():
        if p.is_file():
            seen_resolved.add(str(p.resolve()))
            prof = _profile_tabular_dataset(p)
            prof["logical_key"] = label
            profiled.append(prof)

    # Also include SBP Excel archives & remaining top-level files in psx all data
    for fitem in scan["individual_files"]:
        fp = Path(fitem["path"])
        res_k = str(fp.resolve())
        if res_k in seen_resolved:
            continue
        if "psx all data" in str(fp).lower() and fp.suffix.lower() in (".xlsx", ".csv", ".gz", ".parquet"):
            seen_resolved.add(res_k)
            prof = _profile_tabular_dataset(fp)
            prof["logical_key"] = fp.stem
            profiled.append(prof)

    # Aggregate summary by category
    by_cat: Dict[str, Dict[str, Any]] = {}
    for p in profiled:
        c = p["category"]
        slot = by_cat.setdefault(c, {"datasets": 0, "total_rows": 0, "total_size_mb": 0.0})
        slot["datasets"] += 1
        slot["total_rows"] += int(p["row_count"] or 0)
        slot["total_size_mb"] = round(slot["total_size_mb"] + float(p["size_mb"] or 0.0), 3)

    inventory: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "access_mode": "STRICT_READ_ONLY",
        "databases": db_audit,
        "repository_scan_totals": {
            "individual_data_files_discovered": scan["individual_files_count"],
            "collection_folders_discovered": scan["collection_folders_count"],
            "deeply_profiled_datasets": len(profiled),
            "database_tables_inspected": len(db_audit["sqlite"]["tables"]) + len(db_audit["postgresql"]["tables"]),
        },
        "summary_by_category": by_cat,
        "profiled_datasets": profiled,
        "collection_folders": scan["collection_folders"],
    }

    # Write JSON
    json_path = settings.metrics_dir / "complete_data_inventory.json"
    json_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")

    # Write Markdown report
    lines = [
        "# InvestOPak Module 0 — Complete Repository Data Inventory",
        "",
        f"**Generated (UTC)**: `{inventory['generated_at_utc']}`  ",
        "**Access Mode**: Strictly Read-Only (zero source mutations)",
        "",
        "## 1. Executive Totals",
        f"- **Individual Data Files Discovered**: {scan['individual_files_count']}",
        f"- **Multi-File Collection Folders Discovered**: {scan['collection_folders_count']}",
        f"- **Core Datasets Deeply Profiled**: {len(profiled)}",
        f"- **Database Tables Inspected**: {inventory['repository_scan_totals']['database_tables_inspected']} "
        f"(SQLite: {len(db_audit['sqlite']['tables'])}, PostgreSQL: {len(db_audit['postgresql']['tables'])})",
        "",
        "## 2. Summary by Dataset Category",
        "",
        "| Category | Profiled Datasets | Total Rows | Total Size (MB) |",
        "|---|---:|---:|---:|",
    ]
    for cat, stats in sorted(by_cat.items()):
        lines.append(f"| {cat} | {stats['datasets']} | {stats['total_rows']:,} | {stats['total_size_mb']:.2f} |")

    lines.extend(
        [
            "",
            "## 3. Deeply Profiled Datasets",
            "",
            "| Dataset | Category | Stage | Format | Rows | Cols | Date Range | Tickers | Missing % | Dups | TZ-Aware | Historical ML Safety |",
            "|---|---|---|---|---:|---:|---|---:|---:|---:|---|---|",
        ]
    )
    for p in profiled:
        dr = f"{p['earliest_date']} → {p['latest_date']}" if p["earliest_date"] else "N/A"
        lines.append(
            f"| `{p['name']}` | {p['category'].split('—')[0].strip()} | {p['data_stage']} | `{p['format']}` | "
            f"{(p['row_count'] or 0):,} | {p['column_count'] or 0} | {dr} | {p['ticker_coverage'] or 0} | "
            f"{p['missing_value_pct_overall'] if p['missing_value_pct_overall'] is not None else 'N/A'} | "
            f"{p['duplicate_row_count'] if p['duplicate_row_count'] is not None else 'N/A'} | "
            f"{'Yes' if p['timestamps_timezone_aware'] else 'No'} | `{p['safe_for_historical_ml']}` |"
        )

    lines.extend(["", "## 4. Critical Audit Notes & ML Safety Flags", ""])
    for p in profiled:
        if p.get("ml_safety_notes"):
            lines.append(f"- **`{p['name']}`** (`{p['safe_for_historical_ml']}`): " + " | ".join(p["ml_safety_notes"]))

    lines.extend(["", "## 5. Multi-File Collection Folders", "", "| Folder | Category | Files | Size (MB) | Provenance |", "|---|---|---:|---:|---|"])
    for col in scan["collection_folders"]:
        lines.append(f"| `{Path(col['path']).name}` | {col['category'].split('—')[0].strip()} | {col['file_count']} | {col['total_size_mb']:.2f} | {col['provenance']} |")

    md_path = settings.reports_dir / "complete_data_inventory.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return inventory
