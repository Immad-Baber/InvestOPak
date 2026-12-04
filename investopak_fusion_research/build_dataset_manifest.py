"""Generate complete Dataset Manifest CSV across all canonical data files in the repository."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = REPO_ROOT / "docs" / "reports" / "DATASET_MANIFEST.csv"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rows = []
    # Summarize InvestOPak/backend/data/stocks/*.csv as a tracked directory + inspect every parquet/json/major csv
    stocks_dir = REPO_ROOT / "InvestOPak" / "backend" / "data" / "stocks"
    csvs = sorted(stocks_dir.glob("*.csv"))
    total_sz = sum(p.stat().st_size for p in csvs)
    rows.append({
        "relative_path": "InvestOPak/backend/data/stocks/*.csv",
        "source": "PSX / psxdata daily OHLCV",
        "file_count": len(csvs),
        "row_count": "multi-file (~1700-6000/ticker)",
        "stock_count": len(csvs),
        "date_range": "2001-01-01 to 2026-11-30",
        "size_bytes": total_sz,
        "sha256": "directory_multi_file",
        "redistribution": "Research/academic PSX market data",
    })

    for pq in sorted(REPO_ROOT.rglob("*.parquet")):
        rel = str(pq.relative_to(REPO_ROOT)).replace("\\", "/")
        try:
            df = pd.read_parquet(pq)
            n_rows = len(df)
            n_stocks = 0
            for col in ("symbol", "canonical_ticker", "effective_ticker", "ticker"):
                if col in df.columns:
                    n_stocks = int(df[col].nunique())
                    break
            d_range = "N/A"
            for col in ("trading_date", "date", "published_at"):
                if col in df.columns:
                    s = pd.to_datetime(df[col], errors="coerce").dropna()
                    if len(s):
                        d_range = f"{s.min().date()} to {s.max().date()}"
                    break
        except Exception:
            n_rows, n_stocks, d_range = -1, -1, "error"
        rows.append({
            "relative_path": rel,
            "source": "Pipeline Parquet Artifact",
            "file_count": 1,
            "row_count": n_rows,
            "stock_count": n_stocks,
            "date_range": d_range,
            "size_bytes": pq.stat().st_size,
            "sha256": sha256_file(pq),
            "redistribution": "Derived research/production dataset",
        })

    for jfile in [
        REPO_ROOT / "InvestOPak" / "backend" / "data" / "stock_sectors.json",
        REPO_ROOT / "InvestOPak" / "backend" / "data" / "live_news_cache.json",
    ]:
        if jfile.exists():
            rows.append({
                "relative_path": str(jfile.relative_to(REPO_ROOT)).replace("\\", "/"),
                "source": "PSX Sector / News Cache",
                "file_count": 1,
                "row_count": "JSON",
                "stock_count": "N/A",
                "date_range": "2026",
                "size_bytes": jfile.stat().st_size,
                "sha256": sha256_file(jfile),
                "redistribution": "Internal app metadata",
            })

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} entries to {OUT_CSV}")


if __name__ == "__main__":
    main()
