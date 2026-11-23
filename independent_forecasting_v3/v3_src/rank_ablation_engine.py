"""Rank-Target Feature Ablation Engine: Classification & Continuous Regression.

Implements Item 4:
- Evaluates Models 1-4 (Stock-only, +Market, +Cross-Sectional, +HMM) on:
  1. `target_rank_tercile_cls_20d` (3-class tercile classification)
  2. Continuous cross-sectional percentile rank regression (HistGBDT Regressor)
- Expanding walk-forward folds across 2021-2026 with 25-session purge+embargo.
- Computes Daily IC (naive t, Newey-West t, non-overlapping t) and regression metrics (MSE, MAE, R²).
- Runs paired date-block bootstrap hypothesis tests against Model 1.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.model_zoo import (
    StrictTrainOnlyPreprocessor,
    apply_temperature,
    fit_classifier_single,
    fit_temperature_scaler,
)
from src.temporal_engine import build_annual_walk_forward_folds
from v3_src.evaluator import compute_daily_ic_statistics, compute_full_eval_metrics
from v3_src.hmm_engine import PureGaussianHMM3, extract_kse100_hmm_features
from v3_src.significance_engine import (
    compute_newey_west_ic_stats,
    compute_paired_ablation_bootstrap,
)

logger = logging.getLogger("v3.rank_ablation")


def run_rank_classification_ablation(
    panel_df: pd.DataFrame,
    kse_df: pd.DataFrame,
    feature_configs: List[Tuple[str, List[str], bool]],
    eval_years: List[int] = list(range(2021, 2027)),
    seed: int = 42,
    artifacts_dir: Path | None = None,
) -> Tuple[Dict[str, Any], Dict[str, pd.DataFrame]]:
    """Execute classification ablation on target_rank_tercile_cls_20d."""
    logger.info("Executing Rank-Tercile Classification Ablation across %d models...", len(feature_configs))
    target_col = "target_rank_tercile_cls_20d"

    folds = build_annual_walk_forward_folds(
        panel_df,
        eval_years=eval_years,
        horizon_sessions=20,
        embargo_sessions=5,
        window_mode="expanding",
        target_end_col="target_end_date",
    )

    hmm_kse_feats = extract_kse100_hmm_features(kse_df)
    results = {}
    oof_dfs = {}

    for aname, fcols, use_hmm in feature_configs:
        logger.info("Training Classification [%s] (%d features, HMM=%s)...", aname, len(fcols), use_hmm)
        all_y_true = []
        all_p_pred = []
        all_eval_dfs = []

        for fold in folds:
            yr = fold.eval_year
            outer_tr = fold.outer_train_df.copy()
            outer_ev = fold.outer_eval_df.copy()
            inner_tr = fold.inner_train_df.copy()
            inner_va = fold.inner_val_df.copy()

            active_features = list(fcols)
            if use_hmm:
                max_train_date = fold.metadata["outer_train_dates"][1]
                train_kse_sub = hmm_kse_feats[hmm_kse_feats["trading_date"] <= max_train_date].dropna()
                X_hmm_tr = train_kse_sub[["hmm_mom10", "hmm_mom20", "hmm_vol20"]].to_numpy()

                hmm_model = PureGaussianHMM3(n_components=3, n_iter=50, seed=seed + yr).fit(X_hmm_tr)

                def _attach(target_df: pd.DataFrame) -> pd.DataFrame:
                    m = pd.merge(target_df, hmm_kse_feats, on="trading_date", how="left")
                    X_sub = m[["hmm_mom10", "hmm_mom20", "hmm_vol20"]].fillna(0.0).to_numpy()
                    probs = hmm_model.predict_proba(X_sub)
                    target_df["hmm_p_bearish"] = probs[:, 0]
                    target_df["hmm_p_sideways"] = probs[:, 1]
                    target_df["hmm_p_bullish"] = probs[:, 2]
                    target_df["hmm_regime_state"] = np.argmax(probs, axis=1).astype(float)
                    return target_df

                outer_tr = _attach(outer_tr)
                outer_ev = _attach(outer_ev)
                inner_tr = _attach(inner_tr)
                inner_va = _attach(inner_va)
                for hf in ["hmm_p_bearish", "hmm_p_sideways", "hmm_p_bullish", "hmm_regime_state"]:
                    if hf not in active_features:
                        active_features.append(hf)

            y_in_tr = inner_tr[target_col].astype(int).to_numpy()
            y_in_va = inner_va[target_col].astype(int).to_numpy()
            y_out_tr = outer_tr[target_col].astype(int).to_numpy()
            y_out_ev = outer_ev[target_col].astype(int).to_numpy()

            prep_in = StrictTrainOnlyPreprocessor(active_features)
            X_in_tr = prep_in.fit_transform(inner_tr, active_only=True)
            X_in_va = prep_in.transform(inner_va, active_only=True)

            prep_out = StrictTrainOnlyPreprocessor(active_features)
            X_out_tr = prep_out.fit_transform(outer_tr, active_only=True)
            X_out_ev = prep_out.transform(outer_ev, active_only=True)

            cfg_params = {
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

            m_in, fitted_info = fit_classifier_single(
                "hist_gbdt", X_in_tr, y_in_tr, X_in_va, y_in_va, cfg_params, seed=seed + yr, use_early_stopping=True
            )
            T = fit_temperature_scaler(m_in.predict_proba(X_in_va), y_in_va)

            m_out, _ = fit_classifier_single(
                "hist_gbdt", X_out_tr, y_out_tr, None, None, fitted_info, seed=seed + yr, use_early_stopping=False
            )
            p_ev = apply_temperature(m_out.predict_proba(X_out_ev), T)

            all_y_true.append(y_out_ev)
            all_p_pred.append(p_ev)

            ev_sub = outer_ev[["effective_ticker", "trading_date", "fwd_ret_20d", target_col]].copy()
            ev_sub["p_bearish"] = p_ev[:, 0]
            ev_sub["p_sideways"] = p_ev[:, 1]
            ev_sub["p_bullish"] = p_ev[:, 2]
            ev_sub["pred_score"] = p_ev[:, 2] - p_ev[:, 0]
            ev_sub["y_true"] = y_out_ev
            all_eval_dfs.append(ev_sub)

        y_pool = np.concatenate(all_y_true)
        p_pool = np.vstack(all_p_pred)
        full_df = pd.concat(all_eval_dfs, ignore_index=True)

        if artifacts_dir:
            full_df.to_parquet(artifacts_dir / f"oof_preds_rank_cls_{aname}.parquet", index=False)

        metrics = compute_full_eval_metrics(y_pool, p_pool)
        ic_stats = compute_daily_ic_statistics(full_df, score_col="pred_score", ret_col="fwd_ret_20d")

        results[aname] = {
            "features_count": len(active_features),
            "metrics": metrics,
            "ic_statistics": ic_stats,
        }
        oof_dfs[aname] = full_df

    # Paired bootstraps vs Model 1
    paired_boot = {}
    df_base = oof_dfs["model_1_stock_only"]
    for comp in ["model_2_plus_market", "model_3_plus_cross_sectional", "model_4_full_plus_hmm"]:
        paired_boot[comp] = compute_paired_ablation_bootstrap(
            eval_df_base=df_base,
            eval_df_ablation=oof_dfs[comp],
            y_true_col="y_true",
            p_cols=["p_bearish", "p_sideways", "p_bullish"],
            score_col="pred_score",
            ret_col="fwd_ret_20d",
            date_col="trading_date",
            n_bootstrap=2500,
            block_size_days=20,
            seed=seed,
        )

    return {"models": results, "paired_bootstraps": paired_boot}, oof_dfs


def run_rank_regression_ablation(
    panel_df: pd.DataFrame,
    kse_df: pd.DataFrame,
    feature_configs: List[Tuple[str, List[str], bool]],
    eval_years: List[int] = list(range(2021, 2027)),
    seed: int = 42,
    artifacts_dir: Path | None = None,
) -> Tuple[Dict[str, Any], Dict[str, pd.DataFrame]]:
    """Execute continuous cross-sectional percentile rank regression ablation."""
    logger.info("Executing Continuous Rank Regression Ablation across %d models...", len(feature_configs))

    # Compute continuous cross-sectional rank target [0, 1] per date
    work_df = panel_df.copy()
    work_df["target_cs_rank_20d"] = work_df.groupby("trading_date")["target_ret_20d_pct"].rank(pct=True).fillna(0.5)

    folds = build_annual_walk_forward_folds(
        work_df,
        eval_years=eval_years,
        horizon_sessions=20,
        embargo_sessions=5,
        window_mode="expanding",
        target_end_col="target_end_date",
    )

    hmm_kse_feats = extract_kse100_hmm_features(kse_df)
    results = {}
    oof_dfs = {}

    for aname, fcols, use_hmm in feature_configs:
        logger.info("Training Regression [%s] (%d features, HMM=%s)...", aname, len(fcols), use_hmm)
        all_y_true = []
        all_y_pred = []
        all_eval_dfs = []

        for fold in folds:
            yr = fold.eval_year
            outer_tr = fold.outer_train_df.copy()
            outer_ev = fold.outer_eval_df.copy()

            active_features = list(fcols)
            if use_hmm:
                max_train_date = fold.metadata["outer_train_dates"][1]
                train_kse_sub = hmm_kse_feats[hmm_kse_feats["trading_date"] <= max_train_date].dropna()
                X_hmm_tr = train_kse_sub[["hmm_mom10", "hmm_mom20", "hmm_vol20"]].to_numpy()
                hmm_model = PureGaussianHMM3(n_components=3, n_iter=50, seed=seed + yr).fit(X_hmm_tr)

                def _attach(target_df: pd.DataFrame) -> pd.DataFrame:
                    m = pd.merge(target_df, hmm_kse_feats, on="trading_date", how="left")
                    X_sub = m[["hmm_mom10", "hmm_mom20", "hmm_vol20"]].fillna(0.0).to_numpy()
                    probs = hmm_model.predict_proba(X_sub)
                    target_df["hmm_p_bearish"] = probs[:, 0]
                    target_df["hmm_p_sideways"] = probs[:, 1]
                    target_df["hmm_p_bullish"] = probs[:, 2]
                    target_df["hmm_regime_state"] = np.argmax(probs, axis=1).astype(float)
                    return target_df

                outer_tr = _attach(outer_tr)
                outer_ev = _attach(outer_ev)
                for hf in ["hmm_p_bearish", "hmm_p_sideways", "hmm_p_bullish", "hmm_regime_state"]:
                    if hf not in active_features:
                        active_features.append(hf)

            y_tr = outer_tr["target_cs_rank_20d"].to_numpy()
            y_ev = outer_ev["target_cs_rank_20d"].to_numpy()

            prep = StrictTrainOnlyPreprocessor(active_features)
            X_tr = prep.fit_transform(outer_tr, active_only=True)
            X_ev = prep.transform(outer_ev, active_only=True)

            reg = HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_iter=120,
                max_leaf_nodes=31,
                max_depth=5,
                min_samples_leaf=50,
                l2_regularization=5.0,
                random_state=seed + yr,
            )
            reg.fit(X_tr, y_tr)
            y_pred_ev = reg.predict(X_ev)

            all_y_true.append(y_ev)
            all_y_pred.append(y_pred_ev)

            ev_sub = outer_ev[["effective_ticker", "trading_date", "fwd_ret_20d", "target_cs_rank_20d"]].copy()
            ev_sub["y_true_rank"] = y_ev
            ev_sub["pred_rank"] = y_pred_ev
            ev_sub["pred_score"] = y_pred_ev  # In regression, predicted rank is the score
            all_eval_dfs.append(ev_sub)

        y_true_all = np.concatenate(all_y_true)
        y_pred_all = np.concatenate(all_y_pred)
        full_df = pd.concat(all_eval_dfs, ignore_index=True)

        if artifacts_dir:
            full_df.to_parquet(artifacts_dir / f"oof_preds_rank_reg_{aname}.parquet", index=False)

        mse = float(mean_squared_error(y_true_all, y_pred_all))
        mae = float(mean_absolute_error(y_true_all, y_pred_all))
        r2 = float(r2_score(y_true_all, y_pred_all))

        # Daily IC
        ic_stats = compute_daily_ic_statistics(full_df, score_col="pred_score", ret_col="fwd_ret_20d")

        results[aname] = {
            "features_count": len(active_features),
            "mse": round(mse, 5),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "ic_statistics": ic_stats,
        }
        oof_dfs[aname] = full_df

    # Paired Date-Block Bootstrap for Regression (Delta MSE and Delta IC vs Model 1)
    df_base = oof_dfs["model_1_stock_only"]
    dates = sorted(df_base["trading_date"].unique())
    blocks = [dates[i : i + 20] for i in range(0, len(dates), 20)]
    n_b = len(blocks)
    base_idx_map = {b: df_base.index[df_base["trading_date"].isin(blocks[b])].to_numpy() for b in range(n_b)}

    paired_boot = {}
    rng = np.random.default_rng(seed)

    # Precompute ICs
    base_ic_map = {}
    for dt, grp in df_base.groupby("trading_date"):
        if len(grp) >= 5:
            r, _ = spearmanr(grp["pred_score"], grp["fwd_ret_20d"])
            if not np.isnan(r):
                base_ic_map[dt] = r

    for comp in ["model_2_plus_market", "model_3_plus_cross_sectional", "model_4_full_plus_hmm"]:
        df_comp = oof_dfs[comp]
        comp_idx_map = {b: df_comp.index[df_comp["trading_date"].isin(blocks[b])].to_numpy() for b in range(n_b)}

        comp_ic_map = {}
        for dt, grp in df_comp.groupby("trading_date"):
            if len(grp) >= 5:
                r, _ = spearmanr(grp["pred_score"], grp["fwd_ret_20d"])
                if not np.isnan(r):
                    comp_ic_map[dt] = r

        delta_mse_list = []
        delta_ic_list = []

        y_t_b = df_base["y_true_rank"].to_numpy()
        y_p_b = df_base["pred_rank"].to_numpy()
        y_p_c = df_comp["pred_rank"].to_numpy()

        n_boot_reg = 2500
        for _ in range(n_boot_reg):
            sampled_b = rng.integers(0, n_b, size=n_b)
            idx_b = np.concatenate([base_idx_map[i] for i in sampled_b if len(base_idx_map[i]) > 0])
            idx_c = np.concatenate([comp_idx_map[i] for i in sampled_b if len(comp_idx_map[i]) > 0])

            mse_b = float(np.mean((y_t_b[idx_b] - y_p_b[idx_b]) ** 2))
            mse_c = float(np.mean((y_t_b[idx_c] - y_p_c[idx_c]) ** 2))
            delta_mse_list.append(mse_c - mse_b)

            sampled_dates = [d for i in sampled_b for d in blocks[i]]
            ics_b = [base_ic_map[d] for d in sampled_dates if d in base_ic_map]
            ics_c = [comp_ic_map[d] for d in sampled_dates if d in comp_ic_map]
            if ics_b and ics_c:
                delta_ic_list.append(float(np.mean(ics_c) - np.mean(ics_b)))

        ci_mse = (round(float(np.percentile(delta_mse_list, 2.5)), 6), round(float(np.percentile(delta_mse_list, 97.5)), 6))
        ci_ic = (round(float(np.percentile(delta_ic_list, 2.5)), 5), round(float(np.percentile(delta_ic_list, 97.5)), 5))
        p_val_mse = float(2.0 * min(float((np.array(delta_mse_list) >= 0).mean()), float((np.array(delta_mse_list) <= 0).mean())))
        p_val_ic = float(2.0 * min(float((np.array(delta_ic_list) >= 0).mean()), float((np.array(delta_ic_list) <= 0).mean())))

        is_mse_sig = bool(not (ci_mse[0] <= 0.0 <= ci_mse[1]))
        is_ic_sig = bool(not (ci_ic[0] <= 0.0 <= ci_ic[1]))

        p_str_mse = "< 0.001" if p_val_mse < 0.001 else f"{p_val_mse:.4f}"
        p_str_ic = "< 0.001" if p_val_ic < 0.001 else f"{p_val_ic:.4f}"

        paired_boot[comp] = {
            "mean_delta_mse": round(float(np.mean(delta_mse_list)), 6),
            "ci95_delta_mse": ci_mse,
            "ci_mse_excludes_zero": is_mse_sig,
            "p_val_delta_mse": round(p_val_mse, 4),
            "p_val_delta_mse_str": p_str_mse,
            "is_mse_significant": is_mse_sig,
            "mean_delta_ic": round(float(np.mean(delta_ic_list)), 5),
            "ci95_delta_ic": ci_ic,
            "ci_ic_excludes_zero": is_ic_sig,
            "p_val_delta_ic": round(p_val_ic, 4),
            "p_val_delta_ic_str": p_str_ic,
            "is_ic_significant": is_ic_sig,
        }

    return {"models": results, "paired_bootstraps": paired_boot}, oof_dfs
