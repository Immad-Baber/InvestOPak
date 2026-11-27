"""Tune technical model enhancements strictly on the Validation Fold (2024-01-29 to 2025-06-30).

Excludes the 2025-2026 test set to guarantee empirical independence.
Evaluates:
- Baseline V3 Technical Model
- Enhancement 1: Market Regime Filter (KSE-100 trend gating)
- Enhancement 2: Volatility Filter (capping extreme ATR/volatility)
- Enhancement 3: Confidence-Based Selection (conviction & expected return thresholds)
- Enhancement 4: Combined Multi-Gate System (Regime + Volatility + Confidence)
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import xgboost as xgb

module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))

from scratch.v3_feature_definitions import TECH_COLS
from evaluation.corrected_backtester import CorrectedPortfolioBacktester

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("investopak.tune_technical")

def run_tuning():
    logger.info("Starting Task 4: Technical Model Enhancement on Validation Fold...")

    dataset_path = module_root / "data" / "processed" / "v3_verified_universe_dataset.parquet"
    df = pd.read_parquet(dataset_path)

    # STRICT DEVELOPMENT ISOLATION: Validation Fold Only (2024-01-29 to 2025-06-30)
    val_mask = (df["date"] >= "2024-01-29") & (df["date"] <= "2025-06-30")
    val_df = df[val_mask].sort_values(["date", "ticker"]).copy().reset_index(drop=True)
    logger.info("Validation fold samples: %d rows across %d trading sessions.", len(val_df), val_df["date"].nunique())

    # Load KSE100 for market regime gating
    prices_dir = module_root / "data" / "processed" / "prices"
    kse_df = pd.read_csv(prices_dir / "KSE100.csv")
    kse_df["date"] = pd.to_datetime(kse_df["date"])
    kse_df = kse_df.sort_values("date").reset_index(drop=True)
    kse_df["kse_ema50"] = kse_df["raw_close"].ewm(span=50, adjust=False).mean()
    kse_df["kse_ret20"] = (kse_df["raw_close"] / kse_df["raw_close"].shift(20) - 1.0) * 100.0
    kse_df["kse_regime_bull"] = (kse_df["raw_close"] > kse_df["kse_ema50"]) & (kse_df["kse_ret20"] > 0)
    kse_regime_map = dict(zip(kse_df["date"], kse_df["kse_regime_bull"]))

    # Load V3 Technical Model
    models_dir = module_root / "artifacts" / "trained_models" / "v3_technical_expanded"
    clf = xgb.XGBClassifier()
    clf.load_model(str(models_dir / "classifier.json"))
    reg = xgb.XGBRegressor()
    reg.load_model(str(models_dir / "regressor.json"))

    probs = clf.predict_proba(val_df[TECH_COLS])
    preds_raw = np.argmax(probs, axis=1)
    ret_preds = reg.predict(val_df[TECH_COLS])
    bull_probs = probs[:, 2]

    val_df["pred_dir"] = preds_raw
    val_df["pred_ret"] = ret_preds
    val_df["bull_prob"] = bull_probs
    val_df["kse_bull"] = val_df["date"].map(kse_regime_map).fillna(True)

    backtester = CorrectedPortfolioBacktester(
        initial_capital=10_000_000.0,
        max_positions=10,
        round_trip_fee_bps=70.0,
        holding_period_days=20
    )

    experiments = {}

    # 1. Baseline: Unfiltered V3 Technical
    sig_baseline = np.where((val_df["pred_dir"] == 2) & (val_df["pred_ret"] > 0), 2, 0)
    _, _, m_base = backtester.run_simulation(val_df, sig_baseline, ret_preds, bull_probs, "Baseline_V3_Tech")
    experiments["baseline_v3_technical"] = m_base

    # 2. Enhancement 1: Market Regime Filter (Only trade when KSE100 is in bull regime)
    sig_regime = np.where((val_df["pred_dir"] == 2) & (val_df["pred_ret"] > 0) & (val_df["kse_bull"] == True), 2, 0)
    _, _, m_regime = backtester.run_simulation(val_df, sig_regime, ret_preds, bull_probs, "Regime_Gated")
    experiments["enhancement_1_regime_gated"] = m_regime

    # 3. Enhancement 2: Volatility Filter (Exclude extreme ATR / historical volatility)
    vol_mask = (val_df["tech_atr_pct"] <= 6.5) & (val_df["tech_hist_vol_20d"] <= 70.0)
    sig_vol = np.where((val_df["pred_dir"] == 2) & (val_df["pred_ret"] > 0) & vol_mask, 2, 0)
    _, _, m_vol = backtester.run_simulation(val_df, sig_vol, ret_preds, bull_probs, "Volatility_Filtered")
    experiments["enhancement_2_volatility_filtered"] = m_vol

    # 4. Enhancement 3: Confidence & Expected Return Hurdle (P(Bull) >= 0.42, Expected Return >= 3.5%)
    conf_mask = (val_df["bull_prob"] >= 0.42) & (val_df["pred_ret"] >= 3.5)
    sig_conf = np.where((val_df["pred_dir"] == 2) & conf_mask, 2, 0)
    _, _, m_conf = backtester.run_simulation(val_df, sig_conf, ret_preds, bull_probs, "Confidence_Filtered")
    experiments["enhancement_3_confidence_hurdle"] = m_conf

    # 5. Enhancement 4: Combined Multi-Gate System (Regime + Volatility + Confidence)
    combined_mask = (val_df["kse_bull"] == True) & vol_mask & conf_mask
    sig_multi = np.where((val_df["pred_dir"] == 2) & combined_mask, 2, 0)
    trades_multi, eq_multi, m_multi = backtester.run_simulation(val_df, sig_multi, ret_preds, bull_probs, "Combined_Multi_Gate")
    experiments["enhancement_4_combined_multi_gate"] = m_multi

    # KSE100 Benchmark Return on Validation Fold
    kse_val = kse_df[(kse_df["date"] >= "2024-01-29") & (kse_df["date"] <= "2025-06-30")].sort_values("date")
    kse_return_val = float((kse_val["raw_close"].iloc[-1] / kse_val["raw_close"].iloc[0] - 1.0) * 100.0)
    experiments["kse100_buy_and_hold"] = {"total_net_return_pct": round(kse_return_val, 2)}

    # Save results
    reports_dir = module_root / "reports"
    out_file = reports_dir / "technical_model_tuning_validation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(experiments, f, indent=2)

    logger.info("Validation tuning complete. Saved report to %s", out_file)
    print(json.dumps(experiments, indent=2))

if __name__ == "__main__":
    run_tuning()
