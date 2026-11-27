import pandas as pd
from pathlib import Path
import sys

module_root = Path("PSX-prototype-/InvestOPak/module 1 technical and fundamental")
sys.path.insert(0, str(module_root))
from data_sources.database_connector import ReadOnlyDatabaseConnector

db = ReadOnlyDatabaseConnector()
db_sys = db.load_ohlcv("SYS")
print("=== DB SYS rows around Oct 2026 ===")
sub = db_sys[(db_sys["date"] >= "2026-10-01") & (db_sys["date"] <= "2026-11-17")]
print(sub)

csv_path = Path("PSX-prototype-/InvestOPak/backend/data/stocks/SYS.csv")
if csv_path.exists():
    csv_sys = pd.read_csv(csv_path)
    csv_sys["date"] = pd.to_datetime(csv_sys["date"])
    print("\n=== Backend CSV SYS rows around Oct 2026 ===")
    sub_csv = csv_sys[(csv_sys["date"] >= "2026-10-01") & (csv_sys["date"] <= "2026-11-17")]
    print(sub_csv.tail(15))
