"""Validate your CSV files.

    python -m backend.check_data                                   # summary on screen
    python -m backend.check_data --report docs/data_quality_report.md
    python -m backend.check_data --prefix PSX: --active-since 2026-01-01 --min-rows 3000
    python -m backend.check_data --only FFC LUCK OGDC

Screen output is a short summary (counts + the 25 worst rows). The full per-ticker table,
every reason, skipped files and duplicate tickers go into the --report file.
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import List, Optional

import pandas as pd

from . import config, data_loader

ORDER = {"FAIL": 0, "WARN": 1, "OK": 2}


def build_rows(tickers: List[str], prefix: Optional[str], today: Optional[pd.Timestamp] = None) -> List[dict]:
    rows = []
    for t in tickers:
        try:
            df = data_loader.load_stock(t, prefix=prefix)
            q = data_loader.data_quality(df)
            a = data_loader.assess(q, today=today)
        except KeyError:
            continue                                           # filtered out by --prefix
        except data_loader.DataError as e:
            q, a = data_loader.data_quality(None), {"status": "FAIL", "reasons": [str(e)], "stale": False}
        except Exception as e:                                  # noqa: never let one ticker stop the scan
            q, a = data_loader.data_quality(None), {"status": "FAIL", "reasons": [f"unexpected error: {e}"], "stale": False}
        rows.append({"ticker": t, "source": data_loader.chosen_source(t) or "", **q, **a})
    return rows


def _fmt(r: dict) -> str:
    return (f"{r['ticker']:10s} {r['status']:4s} {r['rows']:6d}  {str(r['first_date']):10s}  {str(r['last_date']):10s} "
            f"{r['extreme_moves']:6d} {r['gaps_over_10_days']:5d}  {'; '.join(r['reasons'])[:70]}")


def write_report(path: str, rows: List[dict], counts: dict, excluded: dict, args) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    L = ["# Data quality report", "",
         f"Generated: {date.today()}  |  data folder: `{config.DATA_DIR}`", "",
         "## Rules",
         f"- **FAIL**: no valid rows, or fewer than {config.MIN_HISTORY_ROWS} rows.",
         f"- **WARN**: extreme moves (>{config.RETURN_CLIP:.0%} in one day) on more than {config.WARN_EXTREME_PCT}% of days; "
         f"more than {config.WARN_GAP_COUNT} gaps longer than 10 days; or last row older than {config.STALE_DAYS} days (stale).",
         "- **OK**: none of the above.", "",
         "## Filters used",
         f"- prefix: {args.prefix or 'none'}; only: {', '.join(args.only) if args.only else 'all'}; "
         f"min rows: {args.min_rows or 'none'}; active since: {args.active_since or 'none'}",
         f"- excluded by filters: {excluded['short']} too short, {excluded['inactive']} inactive", "",
         "## Summary", "", "| status | tickers |", "|---|---|"]
    L += [f"| {k} | {counts.get(k, 0)} |" for k in ("OK", "WARN", "FAIL")]
    L += ["", "## All tickers", "",
          "| ticker | source | status | rows | first | last | extreme | extreme % | gaps>10d | zero vol | reasons |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (ORDER[r["status"]], r["ticker"])):
        L.append(f"| {r['ticker']} | {r['source']} | {r['status']} | {r['rows']} | {r['first_date'] or ''} | {r['last_date'] or ''} | "
                 f"{r['extreme_moves']} | {r['extreme_pct']} | {r['gaps_over_10_days']} | {r['zero_volume_days']} | {'; '.join(r['reasons'])} |")
    skipped = data_loader.skipped_files()
    L += ["", "## Skipped files", ""]
    L += [f"- `{n}`: {why}" for n, why, _ in skipped] or ["- none"]
    dup = data_loader.duplicates()
    L += ["", "## Tickers present in more than one source (the first entry was used)", ""]
    L += [f"- {t}: " + ", ".join(f"{r} (last {d}, {n} rows)" for r, d, n in v) for t, v in sorted(dup.items())] or ["- none"]
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Validate stock CSV files.")
    ap.add_argument("--report", help="write a markdown report to this path")
    ap.add_argument("--only", nargs="+", help="check only these tickers")
    ap.add_argument("--prefix", help='use only source symbols starting with this, e.g. "PSX:"')
    ap.add_argument("--min-rows", type=int, help="leave out tickers with fewer rows than this")
    ap.add_argument("--active-since", help="leave out tickers whose last date is before YYYY-MM-DD")
    args = ap.parse_args(argv)

    print(f"Reading CSVs from: {config.DATA_DIR}")
    files = data_loader.file_info()
    skipped = data_loader.skipped_files()
    print(f"{len(files)} price file(s), {len(skipped)} skipped.")
    for name, why, _ in skipped[:10]:
        print(f"  skipped {name}: {why}")

    tickers = data_loader.list_tickers()
    if args.only:
        wanted = {data_loader.normalize_symbol(x) for x in args.only}
        tickers = [t for t in tickers if t in wanted]
    if not tickers:
        print("No usable tickers. Need price files with Date and Close columns.")
        return 1

    rows = build_rows(tickers, args.prefix)
    excluded = {"short": 0, "inactive": 0}
    kept = []
    for r in rows:
        if args.min_rows and r["rows"] < args.min_rows:
            excluded["short"] += 1
        elif args.active_since and (r["last_date"] is None or r["last_date"] < args.active_since):
            excluded["inactive"] += 1
        else:
            kept.append(r)

    counts = {k: sum(1 for r in kept if r["status"] == k) for k in ORDER}
    print(f"\n{len(kept)} tickers checked: OK {counts['OK']}, WARN {counts['WARN']}, FAIL {counts['FAIL']}"
          f"   (excluded: {excluded['short']} too short, {excluded['inactive']} inactive)")
    dup = data_loader.duplicates()
    if dup:
        ex = ", ".join(f"{t}->{v[0][0]}" for t, v in list(sorted(dup.items()))[:5])
        print(f"{len(dup)} tickers exist in more than one source; kept the later one (e.g. {ex}).")

    print(f"\n{'ticker':10s} {'stat':4s} {'rows':>6s}  {'first':10s}  {'last':10s} {'extrm':>6s} {'gaps':>5s}  reason")
    for r in sorted(kept, key=lambda r: (ORDER[r["status"]], r["ticker"]))[:25]:
        print(_fmt(r))
    if len(kept) > 25:
        print(f"... {len(kept) - 25} more (worst first). Use --report PATH for the full table.")

    if args.report:
        write_report(args.report, kept, counts, excluded, args)
        print(f"\nReport written to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
