import json
import os
from pathlib import Path
import pandas as pd

def update_market_data():
    base_dir = Path(__file__).resolve().parent.parent
    project_dir = base_dir.parent
    json_path = project_dir / "frontend" / "data" / "market_data.json"
    csv_dir = base_dir / "data" / "stocks"
    
    if not json_path.exists():
        print(f"File not found: {json_path}")
        return

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 1. Update index_chart from KSE100.csv
    kse_csv = csv_dir / "KSE100.csv"
    if kse_csv.exists():
        df_kse = pd.read_csv(kse_csv)
        cols = {c.lower(): c for c in df_kse.columns}
        d_col = cols['date']
        o_col = cols['open']
        h_col = cols['high']
        l_col = cols['low']
        c_col = cols['close']
        v_col = cols.get('volume')
        
        kse_candles = []
        for _, row in df_kse.iterrows():
            candle = {
                'time': str(row[d_col]),
                'open': round(float(row[o_col]), 2),
                'high': round(float(row[h_col]), 2),
                'low': round(float(row[l_col]), 2),
                'close': round(float(row[c_col]), 2)
            }
            if v_col and pd.notna(row[v_col]):
                candle['volume'] = int(float(row[v_col]))
            kse_candles.append(candle)
        
        kse_candles.sort(key=lambda x: x['time'])
        data['market_overview']['index_chart'] = kse_candles
        print(f"Updated index_chart: {len(kse_candles)} candles (earliest {kse_candles[0]['time']}, latest {kse_candles[-1]['time']})")

    # 2. Update chart_data for all stocks in market_data.json
    stocks_dict = data.get('stocks', {})
    for ticker in stocks_dict:
        t_csv = csv_dir / f"{ticker}.csv"
        if t_csv.exists():
            df_t = pd.read_csv(t_csv)
            cols = {c.lower(): c for c in df_t.columns}
            d_col = cols['date']
            o_col = cols['open']
            h_col = cols['high']
            l_col = cols['low']
            c_col = cols['close']
            v_col = cols.get('volume')
            
            t_candles = []
            for _, row in df_t.iterrows():
                c = {
                    'time': str(row[d_col]),
                    'open': round(float(row[o_col]), 2),
                    'high': round(float(row[h_col]), 2),
                    'low': round(float(row[l_col]), 2),
                    'close': round(float(row[c_col]), 2)
                }
                if v_col and pd.notna(row[v_col]):
                    c['volume'] = int(float(row[v_col]))
                t_candles.append(c)
            t_candles.sort(key=lambda x: x['time'])
            stocks_dict[ticker]['chart_data'] = t_candles
            print(f"Updated {ticker}: {len(t_candles)} candles (earliest {t_candles[0]['time']}, latest {t_candles[-1]['time']})")

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f)

    print(f"Saved {json_path} with full historical candles from inception. Size: {json_path.stat().st_size} bytes")

if __name__ == '__main__':
    update_market_data()
