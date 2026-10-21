"""
Extract full historical OHLCV data from Sarmaaya_All_Historical_Data.csv
into individual per-ticker CSV files (SYS.csv, OGDC.csv, FFC.csv, etc.)
so that every stock has full historical data from inception (2002, 2004, 2015, etc.).
"""
import os
import time
from pathlib import Path
import pandas as pd

def extract_all():
    base_dir = Path(__file__).resolve().parent.parent
    csv_dir = base_dir / "data" / "stocks"
    sarmaaya_path = csv_dir / "Sarmaaya_All_Historical_Data.csv"
    
    if not sarmaaya_path.exists():
        print(f"File not found: {sarmaaya_path}")
        return

    t0 = time.time()
    print(f"Reading {sarmaaya_path.name}...")
    df = pd.read_csv(sarmaaya_path)
    df.columns = [c.lower() for c in df.columns]
    df['symbol'] = df['symbol'].astype(str).str.replace('^PSX:', '', regex=True).str.strip().str.upper()

    df = df.rename(columns={'symbol': 'ticker'})
    cols = ['date', 'open', 'high', 'low', 'close', 'volume']
    df = df[cols + ['ticker']].dropna(subset=['date', 'close'])

    updated = 0
    for ticker, group in df.groupby('ticker'):
        if not ticker or ticker == 'NAN':
            continue
        target_file = csv_dir / f"{ticker}.csv"
        sorted_group = group[cols].sort_values('date')
        sorted_group.to_csv(target_file, index=False)
        updated += 1

    # Remove stale cache if exists
    cache_file = base_dir / "cache" / "prices_store.pkl"
    if cache_file.exists():
        cache_file.unlink()
        print("Removed stale cache prices_store.pkl")

    print(f"Successfully extracted {updated} stocks from inception in {time.time()-t0:.2f}s!")

if __name__ == "__main__":
    extract_all()
