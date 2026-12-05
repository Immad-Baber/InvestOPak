
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import re 

from . import backtest, config, data_loader, ga


def safe_ticker_filename(ticker: str) -> str:
    """Convert a ticker into a Windows-safe filename."""
    return re.sub(r'[<>:"/\\|?*]', "_", ticker)


def main():
    parser = argparse.ArgumentParser(
        description="Run GA optimization across eligible stock tickers."
    )
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--pop", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cost", type=float, default=backtest.DEFAULT_COST)
    parser.add_argument("--limit", type=int, default=None,
                        help="maximum successful optimizations (default: process every discovered ticker)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output_dir = config.DOCS_DIR / "ga_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "batch_summary.json"
    tickers = data_loader.list_tickers()

    summary = {
        "total_discovered": len(tickers),
        "optimized": [],
        "skipped": [],
        "failed": [],
        "settings": {
            "generations": args.generations,
            "population": args.pop,
            "seed": args.seed,
            "cost": args.cost,
            "limit": args.limit,
        },
    }

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    for index, ticker in enumerate(tickers, start=1):
        ticker = ticker.upper()
        safe_name = safe_ticker_filename(ticker)
        result_path = output_dir / f"{safe_name}.json"

        if result_path.exists() and not args.overwrite:
            summary["skipped"].append({
                "ticker": ticker,
                "reason": "result already exists",
            })
            continue

        try:
            df = data_loader.load_stock(ticker)

            if len(df) < ga.MIN_ROWS:
                summary["skipped"].append({
                    "ticker": ticker,
                    "rows": len(df),
                    "reason": f"fewer than {ga.MIN_ROWS} rows",
                })
                continue

            print(
                f"[{index}/{len(tickers)}] Optimizing {ticker} "
                f"({len(df)} rows)...",
                flush=True,
            )

            df.attrs["ticker"] = ticker
            result = ga.optimize(
                df,
                pop=args.pop,
                generations=args.generations,
                seed=args.seed,
                cost=args.cost,
            )

            # Write to a temporary file before replacing the result.
            temp_path = result_path.with_suffix(".json.tmp")
            temp_path.write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            temp_path.replace(result_path)

            summary["optimized"].append({
                "ticker": ticker,
                "result_file": str(result_path),
            })

        except Exception as exc:
            summary["failed"].append({
                "ticker": ticker,
                "error": str(exc),
            })
            print(f"FAILED {ticker}: {exc}", flush=True)

        # Save progress after each attempted optimization.
        summary_path.write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        if args.limit is not None and len(summary["optimized"]) >= args.limit:
            break

    summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\nBatch complete.")
    print("Discovered:", summary["total_discovered"])
    print("Optimized this run:", len(summary["optimized"]))
    print("Skipped (existing result or ineligible data):", len(summary["skipped"]))
    print("Failed:", len(summary["failed"]))
    print("Accounted for:", len(summary["optimized"]) + len(summary["skipped"]) + len(summary["failed"]))
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
