"""Audit Task 3: Validation baseline trades and check top winners for anomalies."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb

module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))

from scratch.v3_feature_definitions import TECH_COLS
from evaluation.corrected_backtester import CorrectedPortfolioBacktester

def audit_trades():
    print("=" * 80)
    print("TASK 3: AUDITING REMAINING VALIDATION BASELINE TRADES (+314.29%)")
    print("=" * 80)

    dataset_path = module_root / "data" / "processed" / "v3_verified_universe_dataset.parquet"
    df = pd.read_parquet(dataset_path)
    val_mask = (df["date"] >= "2024-01-29") & (df["date"] <= "2025-06-30")
    val_df = df[val_mask].sort_values(["date", "ticker"]).copy().reset_index(drop=True)

    # Exclude the 23 circuit-breaker corrupted tickers identified in Task 1
    corrupted_tickers = [
        "ABL", "ARCTM", "ASC", "BILF", "BML", "CYAN", "FDPL", "HIFA", "HPL", "KEL",
        "LUCK", "MCBIM", "PMI", "SEARL", "SILK", "SYS", "TCORP", "TPLL", "TSMF", "UBL",
        "WASL", "WTL", "YOUW"
    ]
    clean_val = val_df[~val_df["ticker"].isin(corrupted_tickers)].copy().reset_index(drop=True)

    models_dir = module_root / "artifacts" / "trained_models" / "v3_technical_expanded"
    clf = xgb.XGBClassifier()
    clf.load_model(str(models_dir / "classifier.json"))
    reg = xgb.XGBRegressor()
    reg.load_model(str(models_dir / "regressor.json"))

    probs = clf.predict_proba(clean_val[TECH_COLS])
    preds_raw = np.argmax(probs, axis=1)
    ret_preds = reg.predict(clean_val[TECH_COLS])
    bull_probs = probs[:, 2]

    clean_val["pred_dir"] = preds_raw
    clean_val["pred_ret"] = ret_preds
    clean_val["bull_prob"] = bull_probs

    backtester = CorrectedPortfolioBacktester(
        initial_capital=10_000_000.0,
        max_positions=10,
        round_trip_fee_bps=70.0,
        holding_period_days=20
    )

    sig_clean = np.where((clean_val["pred_dir"] == 2) & (clean_val["pred_ret"] > 0), 2, 0)
    trades_df, equity_df, metrics = backtester.run_simulation(
        clean_val, sig_clean, ret_preds, bull_probs, "Clean_Baseline"
    )

    print(f"Total Trades: {len(trades_df)}")
    print(f"Total PnL: PKR {trades_df['pnl_pkr'].sum():,.2f}")
    print(f"Final Equity: PKR {metrics['final_equity_pkr']:,.2f}")
    print(f"Total Net Return: {metrics['total_net_return_pct']:.2f}%")
    print(f"Annualized Sharpe: {metrics['annualized_sharpe_ratio']:.2f}")
    print(f"Max Drawdown: {metrics['max_drawdown_pct']:.2f}%")

    top_trades = trades_df.sort_values("pnl_pkr", ascending=False).head(15)
    print("\n--- TOP 15 WINNING TRADES ---")
    cols_show = ["trade_id", "ticker", "entry_date", "entry_price", "exit_date", "exit_price", "net_return_pct", "pnl_pkr"]
    print(top_trades[cols_show].to_string(index=False))

    # Inspect daily price series for the top winning tickers
    prices_dir = module_root / "data" / "processed" / "prices"
    print("\n--- VERIFYING TOP WINNING TICKER PRICE HISTORIES ---")
    top_tickers = top_trades["ticker"].unique()[:5]
    for tick in top_tickers:
        p_file = prices_dir / f"{tick}.csv"
        if p_file.exists():
            df_p = pd.read_csv(p_file)
            df_p["date"] = pd.to_datetime(df_p["date"])
            t_trades = top_trades[top_trades["ticker"] == tick]
            for _, tr in t_trades.iterrows():
                e_date = tr["entry_date"]
                x_date = tr["exit_date"]
                sub = df_p[(df_p["date"] >= e_date) & (df_p["date"] <= x_date)].sort_values("date")
                pct_chgs = sub["raw_close"].pct_change() * 100.0
                max_daily_jump = pct_chgs.abs().max()
                print(f"[{tick}] Trade {tr['trade_id']}: Entry {e_date} @ {tr['entry_price']} -> Exit {x_date} @ {tr['exit_price']} ({tr['net_return_pct']:+.1f}%). Max 1-day move: {max_daily_jump:.1f}%, Sessions: {len(sub)}")

if __name__ == "__main__":
    audit_trades()
