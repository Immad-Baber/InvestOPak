"""Recalculate validation performance on fully de-duplicated and clean universe.

Resolves:
1. Exclusion of circuit-breaker corrupted tickers (cross-source scale mismatches)
2. De-duplication of symbol aliases (CWSM/CLOUD, PIAA/PIAHCLA, DAWH/ENGROH, PMI/WASL, SHEL/WAFI)
3. Evaluates:
   - Baseline V3 Technical (Clean Universe)
   - Enhancement 1: Market Regime Filter
   - Enhancement 2: Volatility Filter
   - Enhancement 3: Confidence Hurdle
   - Enhancement 4: Combined Multi-Gate System
   - Benchmark: KSE-100 Buy & Hold
   - Existing Technical Baseline (legacy technical-only model)
4. Computes:
   - Classification accuracy
   - Balanced accuracy
   - Macro F1
   - Directional hit rate
   - Regression MAE
   - Total Net Return (%)
   - Annualized Sharpe Ratio
   - Max Drawdown (%)
   - Trade Win Rate (%)
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error
import xgboost as xgb

module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))

from scratch.v3_feature_definitions import TECH_COLS
from evaluation.corrected_backtester import CorrectedPortfolioBacktester

def main():
    print("=" * 80)
    print("TASK 4: RECHECKING MODEL PERFORMANCE ON CLEAN DE-DUPLICATED UNIVERSE")
    print("=" * 80)

    # 1. Load Parquet Dataset
    dataset_path = module_root / "data" / "processed" / "v3_verified_universe_dataset.parquet"
    df = pd.read_parquet(dataset_path)

    # Validation Fold: 2024-01-29 to 2025-06-30
    val_mask = (df["date"] >= "2024-01-29") & (df["date"] <= "2025-06-30")
    val_df = df[val_mask].sort_values(["date", "ticker"]).copy().reset_index(drop=True)

    # 2. Decontamination:
    # A) Circuit-breaker corrupted tickers (single-day moves > 15% due to DB/CSV scale mismatches)
    corrupted_tickers = {
        "ABL", "ARCTM", "ASC", "BILF", "BML", "CYAN", "FDPL", "HIFA", "HPL", "KEL",
        "LUCK", "MCBIM", "PMI", "SEARL", "SILK", "SYS", "TCORP", "TPLL", "TSMF", "UBL",
        "WASL", "WTL", "YOUW"
    }

    # B) Symbol Aliases to De-duplicate (drop the legacy alias, keep canonical)
    # CWSM was renamed to CLOUD -> drop CWSM
    # PIAA was restructured to PIAHCLA -> drop PIAA
    # DAWH restructured to ENGROH -> drop DAWH
    # SHEL acquired by WAFI -> drop SHEL
    alias_drops = {"CWSM", "PIAA", "DAWH", "SHEL"}

    excluded_symbols = corrupted_tickers.union(alias_drops)
    clean_val = val_df[~val_df["ticker"].isin(excluded_symbols)].copy().reset_index(drop=True)
    print(f"Validation Universe: {val_df['ticker'].nunique()} raw -> {clean_val['ticker'].nunique()} clean, de-duplicated tickers")
    print(f"Clean validation observations: {len(clean_val):,} rows across {clean_val['date'].nunique()} trading days")

    # 3. Load Market Benchmark (KSE-100)
    prices_dir = module_root / "data" / "processed" / "prices"
    kse_df = pd.read_csv(prices_dir / "KSE100.csv")
    kse_df["date"] = pd.to_datetime(kse_df["date"])
    kse_df = kse_df.sort_values("date").reset_index(drop=True)
    kse_df["kse_ema50"] = kse_df["raw_close"].ewm(span=50, adjust=False).mean()
    kse_df["kse_ret20"] = (kse_df["raw_close"] / kse_df["raw_close"].shift(20) - 1.0) * 100.0
    kse_df["kse_regime_bull"] = (kse_df["raw_close"] > kse_df["kse_ema50"]) & (kse_df["kse_ret20"] > 0)
    kse_regime_map = dict(zip(kse_df["date"], kse_df["kse_regime_bull"]))
    clean_val["kse_bull"] = clean_val["date"].map(kse_regime_map).fillna(True)

    # 4. Load Models
    # V3 Technical Model
    v3_dir = module_root / "artifacts" / "trained_models" / "v3_technical_expanded"
    v3_clf = xgb.XGBClassifier()
    v3_clf.load_model(str(v3_dir / "classifier.json"))
    v3_reg = xgb.XGBRegressor()
    v3_reg.load_model(str(v3_dir / "regressor.json"))

    # Legacy Technical-Only Model (active_era_technical)
    leg_dir = module_root / "artifacts" / "trained_models" / "active_era_technical"
    leg_clf = xgb.XGBClassifier()
    leg_clf.load_model(str(leg_dir / "classifier.json"))
    leg_reg = xgb.XGBRegressor()
    leg_reg.load_model(str(leg_dir / "regressor.json"))

    # 5. Predictions on Clean Validation Fold
    v3_probs = v3_clf.predict_proba(clean_val[TECH_COLS])
    v3_preds_dir = np.argmax(v3_probs, axis=1)
    v3_ret_preds = v3_reg.predict(clean_val[TECH_COLS])
    v3_bull_probs = v3_probs[:, 2]

    clean_val["v3_pred_dir"] = v3_preds_dir
    clean_val["v3_pred_ret"] = v3_ret_preds
    clean_val["v3_bull_prob"] = v3_bull_probs

    leg_probs = leg_clf.predict_proba(clean_val[TECH_COLS])
    leg_preds_dir = np.argmax(leg_probs, axis=1)
    leg_ret_preds = leg_reg.predict(clean_val[TECH_COLS])
    leg_bull_probs = leg_probs[:, 2]

    clean_val["leg_pred_dir"] = leg_preds_dir
    clean_val["leg_pred_ret"] = leg_ret_preds
    clean_val["leg_bull_prob"] = leg_bull_probs

    # 6. Compute Statistical / Machine Learning Metrics
    y_true_dir = clean_val["target_direction"].values
    y_true_ret = clean_val["target_20d_ret"].values

    def compute_ml_metrics(y_dir_pred, y_ret_pred, y_dir_true, y_ret_true):
        acc = float(accuracy_score(y_dir_true, y_dir_pred)) * 100.0
        bal_acc = float(balanced_accuracy_score(y_dir_true, y_dir_pred)) * 100.0
        f1 = float(f1_score(y_dir_true, y_dir_pred, average="macro"))
        mae = float(mean_absolute_error(y_ret_true, y_ret_pred))
        # Directional hit rate: predicted return sign matches realized return sign
        valid_signs = (y_ret_pred != 0) & (y_ret_true != 0)
        dir_hit = float(np.mean(np.sign(y_ret_pred[valid_signs]) == np.sign(y_ret_true[valid_signs]))) * 100.0
        return {
            "accuracy_pct": round(acc, 2),
            "balanced_accuracy_pct": round(bal_acc, 2),
            "macro_f1": round(f1, 4),
            "mae": round(mae, 4),
            "directional_hit_rate_pct": round(dir_hit, 2)
        }

    v3_ml_metrics = compute_ml_metrics(v3_preds_dir, v3_ret_preds, y_true_dir, y_true_ret)
    leg_ml_metrics = compute_ml_metrics(leg_preds_dir, leg_ret_preds, y_true_dir, y_true_ret)

    print("\n--- ML EVALUATION METRICS (Validation Fold) ---")
    print("V3 Technical Expanded:")
    print(json.dumps(v3_ml_metrics, indent=2))
    print("Legacy Active-Era Technical:")
    print(json.dumps(leg_ml_metrics, indent=2))

    # 7. Portfolio Backtesting Simulation
    backtester = CorrectedPortfolioBacktester(
        initial_capital=10_000_000.0,
        max_positions=10,
        round_trip_fee_bps=70.0,
        holding_period_days=20
    )

    results = {}

    # A) V3 Technical Baseline (Clean Universe)
    sig_v3_base = np.where((clean_val["v3_pred_dir"] == 2) & (clean_val["v3_pred_ret"] > 0), 2, 0)
    t_v3, eq_v3, m_v3 = backtester.run_simulation(clean_val, sig_v3_base, v3_ret_preds, v3_bull_probs, "V3_Technical_Baseline")
    results["v3_technical_baseline"] = {**v3_ml_metrics, **m_v3}

    # B) V3 Enhancement 1: Regime Gated
    sig_v3_regime = np.where((clean_val["v3_pred_dir"] == 2) & (clean_val["v3_pred_ret"] > 0) & (clean_val["kse_bull"] == True), 2, 0)
    t_regime, eq_regime, m_regime = backtester.run_simulation(clean_val, sig_v3_regime, v3_ret_preds, v3_bull_probs, "V3_Regime_Gated")
    results["v3_enhancement_1_regime_gated"] = {**v3_ml_metrics, **m_regime}

    # C) V3 Enhancement 2: Volatility Filter
    vol_mask = (clean_val["tech_atr_pct"] <= 6.5) & (clean_val["tech_hist_vol_20d"] <= 70.0)
    sig_v3_vol = np.where((clean_val["v3_pred_dir"] == 2) & (clean_val["v3_pred_ret"] > 0) & vol_mask, 2, 0)
    t_vol, eq_vol, m_vol = backtester.run_simulation(clean_val, sig_v3_vol, v3_ret_preds, v3_bull_probs, "V3_Volatility_Filtered")
    results["v3_enhancement_2_volatility_filtered"] = {**v3_ml_metrics, **m_vol}

    # D) V3 Enhancement 3: Confidence Hurdle
    conf_mask = (clean_val["v3_bull_prob"] >= 0.42) & (clean_val["v3_pred_ret"] >= 3.5)
    sig_v3_conf = np.where((clean_val["v3_pred_dir"] == 2) & conf_mask, 2, 0)
    t_conf, eq_conf, m_conf = backtester.run_simulation(clean_val, sig_v3_conf, v3_ret_preds, v3_bull_probs, "V3_Confidence_Filtered")
    results["v3_enhancement_3_confidence_hurdle"] = {**v3_ml_metrics, **m_conf}

    # E) V3 Enhancement 4: Combined Multi-Gate System
    multi_mask = (clean_val["kse_bull"] == True) & vol_mask & conf_mask
    sig_v3_multi = np.where((clean_val["v3_pred_dir"] == 2) & multi_mask, 2, 0)
    t_multi, eq_multi, m_multi = backtester.run_simulation(clean_val, sig_v3_multi, v3_ret_preds, v3_bull_probs, "V3_Combined_Multi_Gate")
    results["v3_enhancement_4_combined_multi_gate"] = {**v3_ml_metrics, **m_multi}

    # F) Legacy Technical-Only Baseline
    sig_leg_base = np.where((clean_val["leg_pred_dir"] == 2) & (clean_val["leg_pred_ret"] > 0), 2, 0)
    t_leg, eq_leg, m_leg = backtester.run_simulation(clean_val, sig_leg_base, leg_ret_preds, leg_bull_probs, "Legacy_Technical_Baseline")
    results["legacy_technical_baseline"] = {**leg_ml_metrics, **m_leg}

    # G) KSE-100 Buy & Hold Benchmark
    kse_val = kse_df[(kse_df["date"] >= "2024-01-29") & (kse_df["date"] <= "2025-06-30")].sort_values("date")
    kse_return = float((kse_val["raw_close"].iloc[-1] / kse_val["raw_close"].iloc[0] - 1.0) * 100.0)
    kse_daily_rets = kse_val["raw_close"].pct_change().dropna()
    kse_sharpe = float(np.sqrt(252) * kse_daily_rets.mean() / (kse_daily_rets.std() + 1e-8))
    kse_cum = (1.0 + kse_daily_rets).cumprod()
    kse_peak = kse_cum.cummax()
    kse_dd = float(((kse_cum - kse_peak) / kse_peak).min() * 100.0)

    results["kse100_buy_and_hold"] = {
        "total_net_return_pct": round(kse_return, 2),
        "annualized_sharpe_ratio": round(kse_sharpe, 2),
        "max_drawdown_pct": round(kse_dd, 2)
    }

    # Print Comparison Table
    print("\n" + "=" * 95)
    print("COMPARATIVE PERFORMANCE ON DE-DUPLICATED CLEAN VALIDATION UNIVERSE")
    print("=" * 95)
    hdr = f"{'Strategy / Model':<35} | {'Net Ret%':<9} | {'Sharpe':<7} | {'Max DD%':<8} | {'Win Rate%':<9} | {'Trades':<6} | {'MAE':<6} | {'Dir Hit%':<8}"
    print(hdr)
    print("-" * 95)

    order = [
        ("V3 Technical Baseline", "v3_technical_baseline"),
        ("V3 Enhancement 1 (Regime)", "v3_enhancement_1_regime_gated"),
        ("V3 Enhancement 2 (Volatility)", "v3_enhancement_2_volatility_filtered"),
        ("V3 Enhancement 3 (Confidence)", "v3_enhancement_3_confidence_hurdle"),
        ("V3 Enhancement 4 (Multi-Gate)", "v3_enhancement_4_combined_multi_gate"),
        ("Legacy Technical Baseline", "legacy_technical_baseline"),
    ]

    for label, key in order:
        r = results[key]
        row_str = f"{label:<35} | {r['total_net_return_pct']:>+8.2f}% | {r['annualized_sharpe_ratio']:>7.2f} | {r['max_drawdown_pct']:>7.2f}% | {r['trade_win_rate_pct']:>8.1f}% | {r['total_trades_executed']:>6} | {r['mae']:>6.2f} | {r['directional_hit_rate_pct']:>7.1f}%"
        print(row_str)

    k = results["kse100_buy_and_hold"]
    print(f"{'KSE-100 Buy & Hold Benchmark':<35} | {k['total_net_return_pct']:>+8.2f}% | {k['annualized_sharpe_ratio']:>7.2f} | {k['max_drawdown_pct']:>7.2f}% | {'N/A':>9} | {'N/A':>6} | {'N/A':>6} | {'N/A':>8}")
    print("=" * 95)

    # Save to reports
    out_path = module_root / "reports" / "validation_clean_recheck.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved comprehensive results to", out_path)

if __name__ == "__main__":
    main()
