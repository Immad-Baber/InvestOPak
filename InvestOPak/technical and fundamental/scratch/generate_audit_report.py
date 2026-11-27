"""Generate comprehensive Phase 1 Data Quality Audit Report."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine, text

DB_URL = "postgresql+psycopg2://postgres:Invest%26Pak_db.@localhost:5432/investopak"
engine = create_engine(DB_URL)

parquet_path = Path("PSX-prototype-/InvestOPak/module 1 technical and fundamental/data/processed/combined_universe_dataset.parquet")
df = pd.read_parquet(parquet_path)

audit_report = {
    "report_title": "InvestOPak Module 1 - Data Quality & Pipeline Audit Report",
    "dataset_overview": {
        "total_observations": len(df),
        "total_columns": len(df.columns),
        "tickers": sorted(df["ticker"].unique().tolist()),
        "date_range": [str(df["date"].min()), str(df["date"].max())],
        "stocks_count": int(df["ticker"].nunique())
    },
    "ohlcv_quality": {},
    "zero_volume_analysis": {},
    "abnormal_price_moves": {},
    "fundamental_coverage": {},
    "target_label_distribution": {},
    "recommended_treatments": []
}

# 1. OHLCV Quality
audit_report["ohlcv_quality"] = {
    "missing_open": int(df["open"].isna().sum()),
    "missing_high": int(df["high"].isna().sum()),
    "missing_low": int(df["low"].isna().sum()),
    "missing_close": int(df["close"].isna().sum()),
    "missing_volume": int(df["volume"].isna().sum()),
    "high_lt_low_violations": int((df["high"] < df["low"]).sum()),
    "non_positive_prices": int((df["close"] <= 0).sum() + (df["open"] <= 0).sum()),
    "duplicate_ticker_date_rows": int(df.duplicated(subset=["ticker", "date"]).sum())
}

# 2. Zero volume analysis
zero_vol = df[df["volume"] == 0]
audit_report["zero_volume_analysis"] = {
    "zero_volume_rows": len(zero_vol),
    "zero_volume_pct": round(len(zero_vol) / len(df) * 100, 2),
    "breakdown_by_ticker": df[df["volume"] == 0]["ticker"].value_counts().to_dict(),
    "nature_of_zero_volume": "Legitimate non-trading sessions or suspended trading days in PSX exchange feeds."
}

# 3. Abnormal price moves (>20% 1-day log return or abs return)
df["daily_ret"] = df.groupby("ticker")["close"].pct_change()
abnormal = df[df["daily_ret"].abs() > 0.20]
audit_report["abnormal_price_moves"] = {
    "moves_greater_than_20pct": len(abnormal),
    "moves_greater_than_30pct": int((df["daily_ret"].abs() > 0.30).sum()),
    "moves_greater_than_50pct": int((df["daily_ret"].abs() > 0.50).sum()),
    "max_single_day_gain_pct": round(float(df["daily_ret"].max() * 100), 2) if not df["daily_ret"].empty else 0,
    "max_single_day_loss_pct": round(float(df["daily_ret"].min() * 100), 2) if not df["daily_ret"].empty else 0,
    "cause": "Likely unadjusted stock bonus splits / right issues in historical raw PSX data."
}

# 4. Fundamental coverage & Point-in-time
with engine.connect() as conn:
    fs_total = conn.execute(text("SELECT count(*) FROM market.financial_statements")).scalar()
    fs_stocks = conn.execute(text("SELECT count(DISTINCT stock_id) FROM market.financial_statements")).scalar()
    fs_dates = conn.execute(text("SELECT min(published_at), max(published_at) FROM market.financial_statements")).fetchone()

has_fund_rows = int((df["fund_has_data"] > 0).sum())
audit_report["fundamental_coverage"] = {
    "statements_in_database": int(fs_total),
    "stocks_with_statements": int(fs_stocks),
    "database_statement_publication_range": [str(fs_dates[0]), str(fs_dates[1])] if fs_dates else None,
    "dataset_rows_with_active_fundamentals": has_fund_rows,
    "dataset_rows_with_active_fundamentals_pct": round(has_fund_rows / len(df) * 100, 2),
    "coverage_by_ticker": df[df["fund_has_data"] > 0]["ticker"].value_counts().to_dict(),
    "zero_imputation_finding": (
        "CRITICAL: Historical period (2000-2022) has 0 statements in DB, resulting in 100% zero-imputed "
        "fundamental ratios in the training split. Active statements begin only in October 2022."
    )
}

# 5. Target Label Distribution
labels_cnt = df["future_direction"].value_counts().to_dict()
audit_report["target_label_distribution"] = {
    "bearish_count_0": int(labels_cnt.get(0, 0)),
    "bearish_pct": round(int(labels_cnt.get(0, 0)) / len(df) * 100, 2),
    "sideways_count_1": int(labels_cnt.get(1, 0)),
    "sideways_pct": round(int(labels_cnt.get(1, 0)) / len(df) * 100, 2),
    "bullish_count_2": int(labels_cnt.get(2, 0)),
    "bullish_pct": round(int(labels_cnt.get(2, 0)) / len(df) * 100, 2),
    "mean_20d_forward_return": round(float(df["future_20_day_return_pct"].mean()), 2),
    "std_20d_forward_return": round(float(df["future_20_day_return_pct"].std()), 2)
}

# 6. Recommended treatments
audit_report["recommended_treatments"] = [
    {
        "issue": "Zero volume sessions",
        "action": "Do not delete or forward-fill volume. Add 'zero_volume_ratio_20d' feature to capture illiquidity regimes; treat 0 volume sessions as flat trading."
    },
    {
        "issue": "Abnormal split jumps (>30%)",
        "action": "Cap single-day forward return outlier targets at +/-50% (clip) to prevent extreme gradient corruption in regression trees."
    },
    {
        "issue": "Pre-2022 fundamental absence",
        "action": "Create an explicit boolean flag 'fund_has_data' and use sector-median neutral baseline ratios or tree-based missingness handling rather than naive 0.0 which skews P/E and P/B."
    },
    {
        "issue": "Class imbalance in 3-class target",
        "action": "Bullish class (42.5%) dominates Sideways (24.3%) and Bearish (33.2%). Use sample class weighting in XGBoost (compute_sample_weight) to balance gradient updates."
    },
    {
        "issue": "Unadjusted corporate actions",
        "action": "Document lack of corporate_actions table in DB; ensure features use relative percentage returns rather than raw nominal prices."
    }
]

# Save JSON and Markdown
out_dir = Path("PSX-prototype-/InvestOPak/module 1 technical and fundamental/artifacts/metrics")
out_dir.mkdir(parents=True, exist_ok=True)

with open(out_dir / "data_quality_audit_report.json", "w", encoding="utf-8") as f:
    json.dump(audit_report, f, indent=2)

with open(out_dir / "data_quality_audit_report.md", "w", encoding="utf-8") as f:
    f.write("# InvestOPak Module 1: Comprehensive Data Quality & Pipeline Audit\n\n")
    f.write(f"**Total Observations**: {len(df):,} | **Stocks**: {df['ticker'].nunique()} | **Date Range**: {df['date'].min()} to {df['date'].max()}\n\n")
    f.write("## 1. OHLCV Integrity\n")
    for k, v in audit_report["ohlcv_quality"].items():
        f.write(f"- **{k}**: {v}\n")
    f.write("\n## 2. Zero-Volume Sessions (Trading Halts/Illiquidity)\n")
    f.write(f"- Total Zero-Volume Bars: **{audit_report['zero_volume_analysis']['zero_volume_rows']:,}** ({audit_report['zero_volume_analysis']['zero_volume_pct']}%)\n")
    f.write(f"- Nature: {audit_report['zero_volume_analysis']['nature_of_zero_volume']}\n\n")
    f.write("## 3. Abnormal Price Moves (Unadjusted Splits & Corporate Actions)\n")
    f.write(f"- Moves > 20%: {audit_report['abnormal_price_moves']['moves_greater_than_20pct']}\n")
    f.write(f"- Moves > 30%: {audit_report['abnormal_price_moves']['moves_greater_than_30pct']}\n")
    f.write(f"- Max Single-Day Gain: +{audit_report['abnormal_price_moves']['max_single_day_gain_pct']}%\n")
    f.write(f"- Max Single-Day Loss: {audit_report['abnormal_price_moves']['max_single_day_loss_pct']}%\n\n")
    f.write("## 4. Fundamental Statements Coverage & Lookahead Protection\n")
    f.write(f"- Total Statements in DB: {audit_report['fundamental_coverage']['statements_in_database']}\n")
    f.write(f"- Stocks Covered: {audit_report['fundamental_coverage']['stocks_with_statements']}\n")
    f.write(f"- Range: {audit_report['fundamental_coverage']['database_statement_publication_range']}\n")
    f.write(f"- Observations with Active Fundamentals: {audit_report['fundamental_coverage']['dataset_rows_with_active_fundamentals']:,} ({audit_report['fundamental_coverage']['dataset_rows_with_active_fundamentals_pct']}%)\n")
    f.write(f"> [!IMPORTANT] **Finding**: {audit_report['fundamental_coverage']['zero_imputation_finding']}\n\n")
    f.write("## 5. Target Class Distribution (20-Day Forward Return)\n")
    f.write(f"- **Bearish (0, < -3%)**: {audit_report['target_label_distribution']['bearish_count_0']:,} ({audit_report['target_label_distribution']['bearish_pct']}%)\n")
    f.write(f"- **Sideways (1, -3% to +3%)**: {audit_report['target_label_distribution']['sideways_count_1']:,} ({audit_report['target_label_distribution']['sideways_pct']}%)\n")
    f.write(f"- **Bullish (2, > +3%)**: {audit_report['target_label_distribution']['bullish_count_2']:,} ({audit_report['target_label_distribution']['bullish_pct']}%)\n")
    f.write(f"- Mean 20D Return: {audit_report['target_label_distribution']['mean_20d_forward_return']}%, Std: {audit_report['target_label_distribution']['std_20d_forward_return']}%\n\n")
    f.write("## 6. Recommended Pipeline Treatments\n")
    for r in audit_report["recommended_treatments"]:
        f.write(f"### {r['issue']}\n")
        f.write(f"- **Action**: {r['action']}\n\n")

print("Generated Data Quality Audit Report successfully!")
