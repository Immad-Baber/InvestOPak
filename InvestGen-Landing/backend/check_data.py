"""Sanity-check your CSV files:   python -m backend.check_data"""
from . import config, data_loader

if __name__ == "__main__":
    print(f"Reading CSVs from: {config.DATA_DIR}\n")
    infos = data_loader.file_info()
    for name, what, cols in infos:
        print(f"[price file] {name}: {what}")
        print(f"             date={cols['date']!r} open={cols['open']!r} high={cols['high']!r} "
              f"low={cols['low']!r} close={cols['close']!r} volume={cols['volume']!r}")
    for name, why, cols in data_loader.skipped_files():
        print(f"[skipped]    {name}: {why}")
        if cols:
            print(f"             first columns: {cols}")

    tickers = data_loader.list_tickers()
    print(f"\n{len(tickers)} tickers found.")
    if not tickers:
        print("No usable price files. Need columns like Date, Open, High, Low, Close, Volume.")
        raise SystemExit(1)

    bad, shown = 0, 0
    print(f"\n{'ticker':10s} {'rows':>5s}  {'first':10s}  {'last':10s}  extreme gaps>10d zero_vol")
    for t in tickers:
        try:
            q = data_loader.data_quality(data_loader.load_stock(t))
        except Exception as e:                                           # noqa
            print(f"{t:10s} ERROR: {e}"); bad += 1; continue
        flag = q["extreme_moves"] > 5 or q["rows"] < config.MIN_HISTORY_ROWS
        bad += flag
        if shown < 25 or flag:
            shown += 1
            note = "  <-- check (splits/bonus adjustments or too little history)" if flag else ""
            print(f"{t:10s} {q['rows']:5d}  {q['first_date']}  {q['last_date']}  "
                  f"{q['extreme_moves']:7d} {q['gaps_over_10_days']:6d} {q['zero_volume_days']:8d}{note}")
    print(f"\n{len(tickers) - bad} tickers look fine, {bad} need a look.")
