import pandas as pd
from pathlib import Path

SCRATCH = Path(r"C:\Users\FastComputer\.gemini\antigravity\brain\39e19d09-0fd8-42d2-838e-da00c7ef80da\scratch")
DATA_DIR = Path(r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-\InvestOPak\backend\data")
p = pd.read_parquet(SCRATCH / "cached_wf_panel.parquet", columns=["symbol", "trading_date", "yr", "has_verified_pit_fundamental", "news_comp_has_news_20d", "news_mkt_has_news_5d"])

print("=== FULL 2000-2026 COVERAGE AUDIT ===")
for y in sorted(p["yr"].unique()):
    sub = p[p["yr"] == y]
    print(
        f"{y}: rows={len(sub):5d} stocks={sub['symbol'].nunique():3d} days={sub['trading_date'].nunique():3d} | "
        f"fund_pit={sub['has_verified_pit_fundamental'].fillna(0).mean():.3f} | "
        f"comp_news20={sub['news_comp_has_news_20d'].fillna(0).mean():.3f} | "
        f"mkt_news5={sub['news_mkt_has_news_5d'].fillna(0).mean():.3f}"
    )

try:
    import hmmlearn
    print("\nhmmlearn available:", hmmlearn.__version__)
except Exception as e:
    print("\nhmmlearn NOT available:", e)
