"""Market Feature Date-Level Shuffling Experiment.

Tests whether permuting date-level market feature vectors across dates destroys the IC lift.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

V3_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = V3_DIR.parent
V2_DIR = REPO_ROOT / "independent_forecasting_v2"
sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V3_DIR))

from src.model_zoo import (
    StrictTrainOnlyPreprocessor,
    apply_temperature,
    fit_classifier_single,
    fit_temperature_scaler,
)
from src.stage4_features import TRACK_A_STOCK_ONLY_FEATURES
from src.temporal_engine import build_annual_walk_forward_folds
from v3_src.data_builder import NEW_MARKET_FEATURES, build_enhanced_v3_panel
from v3_src.evaluator import compute_daily_ic_statistics

panel_path = V2_DIR / "data_v2/track_a_technical_panel.parquet"
kse_path = V2_DIR / "data_v2/market_index_kse100_v2.parquet"
enhanced_panel, _ = build_enhanced_v3_panel(panel_path, kse_path)

date_level_mkt_cols = [
    "mkt_kse100_ret_5d", "mkt_kse100_ret_20d", "mkt_kse100_ret_60d",
    "mkt_kse100_vol_20d", "mkt_kse100_dist_sma50_pct", "mkt_kse100_dist_sma200_pct",
    "mkt_breadth_above_sma50", "mkt_kse100_drawdown_252d", "mkt_kse100_realized_vol_60d",
    "mkt_breadth_above_sma200",
]

rng = np.random.default_rng(42)
unique_dates = sorted(enhanced_panel["trading_date"].unique())
perm_dates = rng.permutation(unique_dates)

mkt_df = enhanced_panel[["trading_date"] + date_level_mkt_cols].drop_duplicates("trading_date").set_index("trading_date")
perm_mkt_df = mkt_df.loc[perm_dates].copy()
perm_mkt_df.index = unique_dates

shuffled_panel = enhanced_panel.copy()
for col in date_level_mkt_cols:
    shuffled_panel[col] = shuffled_panel["trading_date"].map(perm_mkt_df[col]).fillna(0.0)

folds_true = build_annual_walk_forward_folds(enhanced_panel, eval_years=list(range(2021, 2027)), horizon_sessions=20, embargo_sessions=5, target_end_col="target_end_date")
folds_shuf = build_annual_walk_forward_folds(shuffled_panel, eval_years=list(range(2021, 2027)), horizon_sessions=20, embargo_sessions=5, target_end_col="target_end_date")

target_col = "target_rank_tercile_cls_20d"
test_features = TRACK_A_STOCK_ONLY_FEATURES + date_level_mkt_cols
cfg = {
    "learning_rate": 0.05,
    "max_iter": 120,
    "max_leaf_nodes": 31,
    "max_depth": 5,
    "min_samples_leaf": 50,
    "l2_regularization": 5.0,
    "max_bins": 255,
    "max_features": 0.8,
    "class_weight_mode": "balanced",
}


def eval_folds(folds_list):
    dfs = []
    for f in folds_list:
        yr = f.eval_year
        prep_in = StrictTrainOnlyPreprocessor(test_features)
        X_in_tr = prep_in.fit_transform(f.inner_train_df, active_only=True)
        X_in_va = prep_in.transform(f.inner_val_df, active_only=True)
        prep_out = StrictTrainOnlyPreprocessor(test_features)
        X_out_tr = prep_out.fit_transform(f.outer_train_df, active_only=True)
        X_out_ev = prep_out.transform(f.outer_eval_df, active_only=True)

        y_in_tr = f.inner_train_df[target_col].astype(int).to_numpy()
        y_in_va = f.inner_val_df[target_col].astype(int).to_numpy()
        y_out_tr = f.outer_train_df[target_col].astype(int).to_numpy()

        m_in, info = fit_classifier_single("hist_gbdt", X_in_tr, y_in_tr, X_in_va, y_in_va, cfg, seed=42 + yr, use_early_stopping=True)
        T = fit_temperature_scaler(m_in.predict_proba(X_in_va), y_in_va)
        m_out, _ = fit_classifier_single("hist_gbdt", X_out_tr, y_out_tr, None, None, info, seed=42 + yr, use_early_stopping=False)
        p_ev = apply_temperature(m_out.predict_proba(X_out_ev), T)

        sub = f.outer_eval_df[["effective_ticker", "trading_date", "fwd_ret_20d"]].copy()
        sub["pred_score"] = p_ev[:, 2] - p_ev[:, 0]
        dfs.append(sub)
    full = pd.concat(dfs, ignore_index=True)
    return compute_daily_ic_statistics(full, score_col="pred_score", ret_col="fwd_ret_20d")


print("Evaluating True Market Features...")
ic_true = eval_folds(folds_true)
print(f"True Market Features Daily IC: {ic_true['mean_daily_ic']:.4f} (NW t: {ic_true['ic_t_stat_newey_west']:.2f})")

print("Evaluating Shuffled Market Features...")
ic_shuf = eval_folds(folds_shuf)
print(f"Shuffled Market Features Daily IC: {ic_shuf['mean_daily_ic']:.4f} (NW t: {ic_shuf['ic_t_stat_newey_west']:.2f})")

delta_ic = ic_true["mean_daily_ic"] - ic_shuf["mean_daily_ic"]
print(f"Difference in Daily IC (True - Shuffled): {delta_ic:+.4f}")
