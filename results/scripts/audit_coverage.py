import pandas as pd
from pathlib import Path

DATA_DIR = Path(r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-\InvestOPak\backend\data")
df_a = pd.read_parquet(DATA_DIR / "track_a_technical_panel.parquet", columns=["effective_ticker", "trading_date", "close"])
df_b = pd.read_parquet(DATA_DIR / "track_b_fundamental_panel.parquet", columns=["effective_ticker", "trading_date", "has_verified_pit_fundamental"])
df_c = pd.read_parquet(DATA_DIR / "track_c_news_panel_v2.parquet", columns=["effective_ticker", "trading_date", "news_comp_has_news_20d", "news_mkt_has_news_5d"])

for d in (df_a, df_b, df_c):
    d["trading_date"] = pd.to_datetime(d["trading_date"])
    d.rename(columns={"effective_ticker": "symbol"}, inplace=True)

p = df_a.merge(df_b, on=["symbol", "trading_date"], how="left").merge(df_c, on=["symbol", "trading_date"], how="left")
p["yr"] = p["trading_date"].dt.year
print("Track A max_date:", p["trading_date"].max(), "min_date:", p["trading_date"].min(), "total_rows:", len(p))
for y in range(2016, 2027):
    sub = p[p["yr"] == y]
    print(
        f"{y}: rows={len(sub):5d} stocks={sub['symbol'].nunique():3d} days={sub['trading_date'].nunique():3d} | "
        f"fund_pit={sub['has_verified_pit_fundamental'].fillna(0).mean():.3f} | "
        f"comp_news20={sub['news_comp_has_news_20d'].fillna(0).mean():.3f} | "
        f"mkt_news5={sub['news_mkt_has_news_5d'].fillna(0).mean():.3f}"
    )
