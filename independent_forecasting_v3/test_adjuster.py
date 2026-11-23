import logging
import sys
from pathlib import Path
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

V3_DIR = Path(__file__).resolve().parent
REPO_ROOT = V3_DIR.parent
DATA_V2_DIR = REPO_ROOT / "independent_forecasting_v2" / "data_v2"

sys.path.insert(0, str(V3_DIR))
from v3_src.corporate_action_adjuster import resolve_extreme_jumps_audit, build_adjusted_price_panel

def main():
    ohlcv_path = DATA_V2_DIR / "market_ohlcv_v2.parquet"
    print(f"Loading {ohlcv_path}...")
    ohlcv = pd.read_parquet(ohlcv_path)
    print(f"Loaded {len(ohlcv)} rows.")

    res_df, summary = resolve_extreme_jumps_audit(ohlcv)
    print("=" * 60)
    print("JUMP RESOLUTION AUDIT SUMMARY:")
    print("Total jumps > 20%:", summary["total_extreme_events"])
    print(f"Resolved / Explained: {summary['resolved_or_explained_count']} ({summary['resolved_or_explained_pct']}%)")
    print("Unexplained shocks:", summary["unexplained_count"])
    print("\nCategory breakdown:")
    for cat, count in summary["category_counts"].items():
        print(f"  - {cat}: {count}")

    print("\nUnexplained events sample (first 10 of", len(summary["unexplained_events"]), "):")
    for ev in summary["unexplained_events"][:10]:
        print(f"  {ev['ticker']} on {ev['trading_date']}: ret={ev['daily_return_pct']:+.1f}%, close={ev['close']}, vol={ev['volume']}")

    # Save to artifacts
    artifacts_dir = V3_DIR / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(artifacts_dir / "corporate_action_resolution_audit.csv", index=False)
    print(f"\nSaved full audit to {artifacts_dir / 'corporate_action_resolution_audit.csv'}")

    # Test build adjusted price panel
    raw_panel_path = DATA_V2_DIR / "track_a_technical_panel.parquet"
    raw_panel = pd.read_parquet(raw_panel_path)
    adj_panel, adj_stats = build_adjusted_price_panel(raw_panel)
    print("Adjusted panel stats:", adj_stats)

if __name__ == "__main__":
    main()
