"""Append missing daily OHLCV bars to a per-stock CSV, with a backup.

From the project root:
    python -m backend.scripts.update_historical_data OGDC
    python -m backend.scripts.update_historical_data OGDC --dry-run
    python -m backend.scripts.update_historical_data --all
"""
import argparse
import os
import re
import shutil
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_DIR / ".env", override=False)
    load_dotenv(PROJECT_DIR / "backend" / ".env", override=False)
except ImportError:
    pass

from backend import config

ALIASES = {
    "date": ("date", "time", "datetime", "timestamp", "day"),
    "open": ("open", "opening", "open_price", "openprice"),
    "high": ("high", "highest", "high_price", "highprice"),
    "low": ("low", "lowest", "low_price", "lowprice"),
    "close": ("close", "closing", "close_price", "closeprice", "adj close", "adj_close", "last", "price", "ltp"),
    "volume": ("volume", "vol", "qty", "quantity", "shares_traded"),
}


def find_col(columns, field):
    names = {str(c).strip().lower(): c for c in columns}
    return next((names[a] for a in ALIASES[field] if a in names), None)


def provider_frame(rows, symbol):
    if not rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    frame = pd.DataFrame(rows)
    cols = {k: find_col(frame.columns, k) for k in ALIASES}
    missing = [k for k in ALIASES if cols[k] is None]
    if missing:
        raise RuntimeError(f"{symbol}: provider omitted {missing}; file not changed. Fields: {list(frame.columns)}")
    out = pd.DataFrame({k: frame[v] for k, v in cols.items()})
    out["date"] = pd.to_datetime(out["date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    for k in ("open", "high", "low", "close", "volume"):
        out[k] = pd.to_numeric(out[k].astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")
    out = out.dropna(subset=["date", "open", "high", "low", "close"])
    out = out[(out[["open", "high", "low", "close"]] > 0).all(axis=1)]
    out = out[(out["high"] >= out[["open", "low", "close"]].max(axis=1)) &
              (out["low"] <= out[["open", "high", "close"]].min(axis=1))]
    out["volume"] = out["volume"].fillna(0).clip(lower=0)
    return out.sort_values("date").drop_duplicates("date", keep="last")[["date", "open", "high", "low", "close", "volume"]]


def update_one(client, symbol, dry_run=False):
    symbol = re.sub(r"^PSX:", "", symbol.strip().upper())
    if not re.fullmatch(r"[A-Z0-9&.-]{1,24}", symbol):
        raise ValueError(f"Invalid ticker: {symbol!r}")
    path = config.DATA_DIR / f"{symbol}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"No per-stock CSV found: {path}")
    raw = pd.read_csv(path, dtype=str, skipinitialspace=True)
    if any(str(c).strip().lower() in ("symbol", "ticker", "scrip", "stock", "company") for c in raw.columns):
        raise RuntimeError(f"{path.name} appears to contain multiple symbols; refusing to overwrite it.")
    cols = {k: find_col(raw.columns, k) for k in ALIASES}
    if cols["date"] is None or cols["close"] is None:
        raise RuntimeError(f"{path.name} is not a recognized price CSV; refusing to overwrite it.")
    old = pd.DataFrame()
    old["date"] = pd.to_datetime(raw[cols["date"]], errors="coerce", dayfirst=True).dt.normalize()
    for k in ("open", "high", "low", "close", "volume"):
        col = cols[k]
        old[k] = (pd.to_numeric(raw[col].astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")
                  if col is not None else float("nan"))
    old = old.dropna(subset=["date", "close"])
    if old.empty:
        raise RuntimeError(f"{path.name} has no valid dated prices; refusing to overwrite it.")
    latest = old["date"].max()
    start = (latest + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    end = date.today().strftime("%Y-%m-%d")
    if start > end:
        print(f"{symbol}: already current through {latest:%Y-%m-%d}; nothing to fetch.")
        return 0
    rows = client.get_historical(symbol, start=start, end=end, interval="1d")
    new = provider_frame(rows, symbol)
    new = new[new["date"] > latest]
    if new.empty:
        print(f"{symbol}: provider returned no newer valid daily bars; CSV unchanged.")
        return 0
    merged = pd.concat([old, new], ignore_index=True).sort_values("date")
    merged = merged.drop_duplicates("date", keep="first")[["date", "open", "high", "low", "close", "volume"]]
    print(f"{symbol}: found {len(new)} new bars through {new['date'].max():%Y-%m-%d}.")
    if dry_run:
        print(f"{symbol}: dry run; no files changed.")
        return len(new)
    backup = path.with_name(f"{path.stem}.backup-{datetime.now():%Y%m%d-%H%M%S}{path.suffix}")
    shutil.copy2(path, backup)
    temp = path.with_suffix(".csv.tmp")
    try:
        merged["date"] = merged["date"].dt.strftime("%Y-%m-%d")
        merged.to_csv(temp, index=False)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()
    print(f"{symbol}: updated {path.name}; backup: {backup.name}")
    return len(new)


def main():
    parser = argparse.ArgumentParser(description="Safely append missing daily PSX OHLCV bars.")
    parser.add_argument("symbol", nargs="?", help="Ticker, e.g. OGDC")
    parser.add_argument("--all", action="store_true", help="Update direct per-stock CSVs")
    parser.add_argument("--dry-run", action="store_true", help="Fetch/validate without writing files")
    args = parser.parse_args()
    if bool(args.symbol) == bool(args.all):
        parser.error("provide one ticker, or use --all")
    if not os.getenv("PYPSX_API_KEY_ID", "").strip() or not os.getenv("PYPSX_API_SECRET_KEY", "").strip():
        raise SystemExit("pyPSX credentials are not loaded. Use environment variables or a project/backend .env file; never paste secrets here.")
    from pypsx import TradingClient
    default_mode = "live" if os.getenv("PYPSX_API_KEY_ID", "").strip().startswith("AK_") else "paper"
    mode = os.getenv("PYPSX_MODE", default_mode).lower()
    client = TradingClient.from_env(paper=(mode != "live"))
    try:
        if args.all:
            symbols = []
            for path in sorted(config.DATA_DIR.glob("*.csv")):
                sym = path.stem.upper()
                if not re.fullmatch(r"[A-Z0-9&.-]{1,24}", sym):
                    continue
                try:
                    header = pd.read_csv(path, nrows=0, dtype=str).columns
                    multi = any(str(c).strip().lower() in ("symbol", "ticker", "scrip", "stock", "company") for c in header)
                    if find_col(header, "date") and find_col(header, "close") and not multi:
                        symbols.append(sym)
                except Exception:
                    continue
            if not symbols:
                raise SystemExit(f"No per-stock price CSVs found in {config.DATA_DIR}")
            failures = []
            for sym in symbols:
                try:
                    update_one(client, sym, args.dry_run)
                except Exception as exc:
                    print(f"{sym}: FAILED — {exc}")
                    failures.append(sym)
            if failures:
                raise SystemExit(f"Finished with failures for: {', '.join(failures)}")
        else:
            update_one(client, args.symbol, args.dry_run)
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    main()
