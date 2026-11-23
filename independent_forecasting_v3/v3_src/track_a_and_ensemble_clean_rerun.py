"""Cleaned Data Full Multi-Year Track A (2007-2026) and Multi-Track Ensemble Rerun.

Implements Item 7:
- Retrains Track A across all 20 annual walk-forward folds (2007-2026) on the cleaned CRSP-adjusted panel.
- Compares performance side-by-side with the old headline figures from REPORT_A_TECHNICAL.md.
- Re-evaluates the Multi-Track Ensemble on the cleaned common cohort (2023-2026).
- Compares ensemble results with old headline figures from MULTI_TRACK_ENSEMBLE_REPORT.md.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss

from src.model_zoo import (
    StrictTrainOnlyPreprocessor,
    apply_temperature,
    fit_classifier_single,
    fit_temperature_scaler,
)
from src.stage4_features import TRACK_A_ALL_FEATURES
from src.temporal_engine import build_annual_walk_forward_folds
from v3_src.evaluator import compute_daily_ic_statistics, compute_full_eval_metrics

logger = logging.getLogger("v3.clean_rerun")


def rerun_track_a_full_history(
    clean_panel_df: pd.DataFrame,
    eval_years: List[int] = list(range(2007, 2027)),
    seed: int = 42,
    save_parquet_path: Path | None = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Rerun Track A across all 20 annual expanding folds (2007-2026) on cleaned adjusted data."""
    logger.info("Executing Full 20-Year Track A Walk-Forward (2007-2026, %d folds)...", len(eval_years))

    folds = build_annual_walk_forward_folds(
        clean_panel_df,
        eval_years=eval_years,
        horizon_sessions=20,
        embargo_sessions=5,
        window_mode="expanding",
        target_end_col="target_end_date",
    )

    all_y_true = []
    all_p_pred = []
    all_eval_dfs = []
    fold_summaries = []

    active_features = list(TRACK_A_ALL_FEATURES)

    for fold in folds:
        yr = fold.eval_year
        outer_tr = fold.outer_train_df
        outer_ev = fold.outer_eval_df
        inner_tr = fold.inner_train_df
        inner_va = fold.inner_val_df

        y_in_tr = inner_tr["target_raw_cls_20d"].astype(int).to_numpy()
        y_in_va = inner_va["target_raw_cls_20d"].astype(int).to_numpy()
        y_out_tr = outer_tr["target_raw_cls_20d"].astype(int).to_numpy()
        y_out_ev = outer_ev["target_raw_cls_20d"].astype(int).to_numpy()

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

        m_yr = compute_full_eval_metrics(y_out_ev, p_ev)
        fold_summaries.append({
            "year": yr,
            "train_samples": len(y_out_tr),
            "eval_samples": len(y_out_ev),
            "macro_f1": m_yr["macro_f1"],
            "accuracy": m_yr["accuracy"],
            "log_loss": m_yr["log_loss"],
        })

        all_y_true.append(y_out_ev)
        all_p_pred.append(p_ev)

        ev_sub = outer_ev[["effective_ticker", "trading_date", "available_from_timestamp", "fwd_ret_20d", "target_raw_cls_20d"]].copy()
        ev_sub["p_bearish"] = p_ev[:, 0]
        ev_sub["p_sideways"] = p_ev[:, 1]
        ev_sub["p_bullish"] = p_ev[:, 2]
        ev_sub["pred_score"] = p_ev[:, 2] - p_ev[:, 0]
        ev_sub["y_true"] = y_out_ev
        all_eval_dfs.append(ev_sub)

    y_pool = np.concatenate(all_y_true)
    p_pool = np.vstack(all_p_pred)
    full_df = pd.concat(all_eval_dfs, ignore_index=True)

    if save_parquet_path:
        full_df.to_parquet(save_parquet_path, index=False)
        logger.info("Saved 20-Year Track A OOF predictions (%d rows) to %s", len(full_df), save_parquet_path.name)

    metrics = compute_full_eval_metrics(y_pool, p_pool)
    ic_stats = compute_daily_ic_statistics(full_df, score_col="pred_score", ret_col="fwd_ret_20d")

    # Historical headline numbers from REPORT_A_TECHNICAL.md
    old_headline = {
        "samples": 192921,
        "accuracy": 0.4034,
        "balanced_accuracy": 0.3996,
        "macro_f1": 0.3995,
        "log_loss": 1.0865,
        "brier_score": 0.6582,
    }

    comparison = {
        "cleaned_data_samples": len(y_pool),
        "old_headline_samples": old_headline["samples"],
        "accuracy": {"new": metrics["accuracy"], "old": old_headline["accuracy"], "diff": round(metrics["accuracy"] - old_headline["accuracy"], 4)},
        "balanced_accuracy": {"new": metrics["balanced_accuracy"], "old": old_headline["balanced_accuracy"], "diff": round(metrics["balanced_accuracy"] - old_headline["balanced_accuracy"], 4)},
        "macro_f1": {"new": metrics["macro_f1"], "old": old_headline["macro_f1"], "diff": round(metrics["macro_f1"] - old_headline["macro_f1"], 4)},
        "log_loss": {"new": metrics["log_loss"], "old": old_headline["log_loss"], "diff": round(metrics["log_loss"] - old_headline["log_loss"], 4)},
        "brier_score": {"new": metrics["brier_score"], "old": old_headline["brier_score"], "diff": round(metrics["brier_score"] - old_headline["brier_score"], 4)},
        "daily_ic": ic_stats,
        "per_year_summaries": fold_summaries,
    }
    return comparison, full_df


def rerun_multi_track_ensemble_clean(
    cleaned_track_a_oof: pd.DataFrame,
    v2_dir: Path,
    n_bootstrap: int = 2500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Re-evaluate multi-track ensemble on the cleaned cohort (2023-2026)."""
    logger.info("Re-evaluating Multi-Track Ensemble on cleaned common cohort (2023-2026)...")
    ob = pd.read_parquet(v2_dir / "artifacts/track_b_fundamental/oof_predictions_track_b_20d.parquet")
    oc = pd.read_parquet(v2_dir / "artifacts/track_c_news/oof_predictions_track_c_20d.parquet")

    # Cleaned Track A subset
    oa = cleaned_track_a_oof.rename(columns={
        "effective_ticker": "ticker",
        "available_from_timestamp": "as_of_timestamp",
        "p_bearish": "p_a_bearish",
        "p_sideways": "p_a_sideways",
        "p_bullish": "p_a_bullish",
    })

    sub_b = ob[["ticker", "as_of_timestamp", "p_bearish", "p_sideways", "p_bullish"]].rename(
        columns={"p_bearish": "p_b_bearish", "p_sideways": "p_b_sideways", "p_bullish": "p_b_bullish"}
    )
    sub_c = oc[["ticker", "as_of_timestamp", "p_bearish", "p_sideways", "p_bullish"]].rename(
        columns={"p_bearish": "p_c_bearish", "p_sideways": "p_c_sideways", "p_bullish": "p_c_bullish"}
    )

    # Merge on ticker and timestamp
    m = pd.merge(oa[["ticker", "as_of_timestamp", "trading_date", "fwd_ret_20d", "y_true", "p_a_bearish", "p_a_sideways", "p_a_bullish"]], sub_b, on=["ticker", "as_of_timestamp"], how="inner")
    m = pd.merge(m, sub_c, on=["ticker", "as_of_timestamp"], how="inner").sort_values(["trading_date", "ticker"]).reset_index(drop=True)
    m["year"] = m["trading_date"].str[:4].astype(int)

    y_true = m["y_true"].to_numpy().astype(int)
    p_a = m[["p_a_bearish", "p_a_sideways", "p_a_bullish"]].to_numpy()
    p_b = m[["p_b_bearish", "p_b_sideways", "p_b_bullish"]].to_numpy()
    p_c = m[["p_c_bearish", "p_c_sideways", "p_c_bullish"]].to_numpy()

    # Normalization to simplex
    p_a = np.clip(p_a / p_a.sum(axis=1, keepdims=True), 1e-6, 1.0 - 1e-6)
    p_a /= p_a.sum(axis=1, keepdims=True)
    p_b = np.clip(p_b / p_b.sum(axis=1, keepdims=True), 1e-6, 1.0 - 1e-6)
    p_b /= p_b.sum(axis=1, keepdims=True)
    p_c = np.clip(p_c / p_c.sum(axis=1, keepdims=True), 1e-6, 1.0 - 1e-6)
    p_c /= p_c.sum(axis=1, keepdims=True)

    # Causal walk-forward training priors per year
    priors_map = {
        2023: [0.3569, 0.3026, 0.3406],
        2024: [0.3505, 0.2952, 0.3543],
        2025: [0.3386, 0.2919, 0.3695],
        2026: [0.3314, 0.2914, 0.3772],
    }
    p_train_prior = np.array([priors_map.get(yr, [0.3333, 0.3333, 0.3334]) for yr in m["year"]])

    # Historical frequency baseline (test marginal frequency)
    counts = np.bincount(y_true, minlength=3)
    p_hist_freq = np.tile(counts / counts.sum(), (len(y_true), 1))

    # Candidate ensembles
    p_eq_abc = (p_a + p_b + p_c) / 3.0
    p_asym_70_25_05 = 0.70 * p_a + 0.25 * p_b + 0.05 * p_c

    ens_models = {
        "hist_freq_baseline": p_hist_freq,
        "train_prior_baseline": p_train_prior,
        "track_a_technical_only": p_a,
        "track_b_fundamental_only": p_b,
        "track_c_news_only": p_c,
        "equal_weight_abc": p_eq_abc,
        "fixed_asym_70a_25b_05c": p_asym_70_25_05,
    }

    eval_results = {}
    for name, probs in ens_models.items():
        eval_results[name] = compute_full_eval_metrics(y_true, probs)

    # Old headline numbers from MULTI_TRACK_ENSEMBLE_REPORT.md
    old_headlines = {
        "hist_freq_baseline": {"accuracy": 0.4246, "macro_f1": 0.1987, "log_loss": 1.0799},
        "train_prior_baseline": {"accuracy": 0.3820, "macro_f1": 0.2654, "log_loss": 1.0926},
        "track_a_technical_only": {"accuracy": 0.4104, "macro_f1": 0.3903, "log_loss": 1.0871},
        "track_b_fundamental_only": {"accuracy": 0.3570, "macro_f1": 0.3206, "log_loss": 1.1174},
        "track_c_news_only": {"accuracy": 0.3401, "macro_f1": 0.3403, "log_loss": 1.0939},
        "equal_weight_abc": {"accuracy": 0.4089, "macro_f1": 0.3794, "log_loss": 1.0853},
        "fixed_asym_70a_25b_05c": {"accuracy": 0.4119, "macro_f1": 0.3851, "log_loss": 1.0830},
    }

    comparison_table = {}
    for name, new_m in eval_results.items():
        old_m = old_headlines.get(name, {})
        comparison_table[name] = {
            "samples": new_m["samples"],
            "accuracy": {"new": new_m["accuracy"], "old": old_m.get("accuracy", 0.0), "diff": round(new_m["accuracy"] - old_m.get("accuracy", 0.0), 4)},
            "macro_f1": {"new": new_m["macro_f1"], "old": old_m.get("macro_f1", 0.0), "diff": round(new_m["macro_f1"] - old_m.get("macro_f1", 0.0), 4)},
            "log_loss": {"new": new_m["log_loss"], "old": old_m.get("log_loss", 0.0), "diff": round(new_m["log_loss"] - old_m.get("log_loss", 0.0), 4)},
            "brier": new_m["brier_score"],
            "ece": new_m["ece"],
        }

    # Paired Date-Block Bootstrap of fixed_asym_70a_25b_05c vs track_a_technical_only
    m["score_a"] = p_a[:, 2] - p_a[:, 0]
    m["score_asym"] = p_asym_70_25_05[:, 2] - p_asym_70_25_05[:, 0]

    ic_a_map = {}
    ic_asym_map = {}
    from scipy.stats import spearmanr
    for dt, grp in m.groupby("trading_date"):
        if len(grp) >= 5:
            ra, _ = spearmanr(grp["score_a"], grp["fwd_ret_20d"])
            rasym, _ = spearmanr(grp["score_asym"], grp["fwd_ret_20d"])
            if not np.isnan(ra) and not np.isnan(rasym):
                ic_a_map[dt] = ra
                ic_asym_map[dt] = rasym

    dates = sorted(m["trading_date"].unique())
    block_size = 20
    blocks = [dates[i : i + block_size] for i in range(0, len(dates), block_size)]
    n_b = len(blocks)
    blk_idx_map = {b: m.index[m["trading_date"].isin(blocks[b])].to_numpy() for b in range(n_b)}

    oh_y = np.eye(3)[y_true]
    rng = np.random.default_rng(seed)
    delta_ll_list = []
    delta_ic_list = []

    for _ in range(n_bootstrap):
        sb = rng.integers(0, n_b, size=n_b)
        idx = np.concatenate([blk_idx_map[b] for b in sb if len(blk_idx_map[b]) > 0])

        ll_a = -float(np.mean(np.sum(oh_y[idx] * np.log(p_a[idx]), axis=1)))
        ll_asym = -float(np.mean(np.sum(oh_y[idx] * np.log(p_asym_70_25_05[idx]), axis=1)))
        delta_ll_list.append(ll_asym - ll_a)

        s_dts = [d for b in sb for d in blocks[b]]
        icas = [ic_a_map[d] for d in s_dts if d in ic_a_map]
        icasyms = [ic_asym_map[d] for d in s_dts if d in ic_asym_map]
        if icas and icasyms:
            delta_ic_list.append(float(np.mean(icasyms) - np.mean(icas)))

    ci_ll = (round(float(np.percentile(delta_ll_list, 2.5)), 5), round(float(np.percentile(delta_ll_list, 97.5)), 5))
    ci_ic = (round(float(np.percentile(delta_ic_list, 2.5)), 5), round(float(np.percentile(delta_ic_list, 97.5)), 5))
    p_ll = float(2.0 * min(float((np.array(delta_ll_list) >= 0).mean()), float((np.array(delta_ll_list) <= 0).mean())))
    p_ic = float(2.0 * min(float((np.array(delta_ic_list) >= 0).mean()), float((np.array(delta_ic_list) <= 0).mean())))

    paired_boot_asym_vs_a = {
        "n_bootstrap": n_bootstrap,
        "mean_delta_log_loss": round(float(np.mean(delta_ll_list)), 5),
        "ci95_delta_log_loss": ci_ll,
        "ci_log_loss_excludes_zero": bool(not (ci_ll[0] <= 0 <= ci_ll[1])),
        "p_val_delta_log_loss": round(p_ll, 4),
        "p_val_delta_log_loss_str": "< 0.001" if p_ll < 0.001 else f"{p_ll:.4f}",
        "is_log_loss_significant": bool(not (ci_ll[0] <= 0 <= ci_ll[1])),
        "mean_delta_daily_ic": round(float(np.mean(delta_ic_list)), 5),
        "ci95_delta_daily_ic": ci_ic,
        "ci_daily_ic_excludes_zero": bool(not (ci_ic[0] <= 0 <= ci_ic[1])),
        "p_val_delta_daily_ic": round(p_ic, 4),
        "p_val_delta_daily_ic_str": "< 0.001" if p_ic < 0.001 else f"{p_ic:.4f}",
        "is_daily_ic_significant": bool(not (ci_ic[0] <= 0 <= ci_ic[1])),
    }

    # Annual Track A Log Loss Skill per calendar year (2021-2026) vs Annual Training-Prior Baselines
    # Priors from 2021 to 2026
    full_priors_map = {
        2021: [0.3307, 0.2862, 0.3832],
        2022: [0.3434, 0.2945, 0.3621],
        2023: [0.3569, 0.3026, 0.3406],
        2024: [0.3505, 0.2952, 0.3543],
        2025: [0.3386, 0.2919, 0.3695],
        2026: [0.3314, 0.2914, 0.3772],
    }
    cleaned_track_a_oof["eval_year"] = cleaned_track_a_oof["trading_date"].str[:4].astype(int)
    annual_track_a_skill = []
    for yr in range(2021, 2027):
        sub_yr = cleaned_track_a_oof[cleaned_track_a_oof["eval_year"] == yr]
        if len(sub_yr) > 0:
            y_yr = sub_yr["y_true"].to_numpy().astype(int)
            p_yr_m = sub_yr[["p_bearish", "p_sideways", "p_bullish"]].to_numpy()
            p_yr_m = np.clip(p_yr_m / p_yr_m.sum(axis=1, keepdims=True), 1e-6, 1.0 - 1e-6)
            p_yr_m /= p_yr_m.sum(axis=1, keepdims=True)

            pr = full_priors_map[yr]
            p_yr_b = np.tile(pr, (len(y_yr), 1))
            y_yr_b = np.full(len(y_yr), int(np.argmax(pr)))

            from sklearn.metrics import log_loss, accuracy_score
            ll_m = float(log_loss(y_yr, p_yr_m, labels=[0, 1, 2]))
            ll_b = float(log_loss(y_yr, p_yr_b, labels=[0, 1, 2]))
            acc_m = float(accuracy_score(y_yr, np.argmax(p_yr_m, axis=1)))
            acc_b = float(accuracy_score(y_yr, y_yr_b))

            annual_track_a_skill.append({
                "year": yr,
                "eval_samples": len(y_yr),
                "baseline_log_loss": round(ll_b, 4),
                "model_log_loss": round(ll_m, 4),
                "log_loss_skill": round(ll_b - ll_m, 4),
                "baseline_accuracy": round(acc_b, 4),
                "model_accuracy": round(acc_m, 4),
                "accuracy_skill": round(acc_m - acc_b, 4),
                "beats_baseline_log_loss": bool(ll_m < ll_b),
            })

    return {
        "common_cohort_samples": len(m),
        "comparison_table": comparison_table,
        "paired_bootstrap_asym_vs_track_a": paired_boot_asym_vs_a,
        "annual_track_a_skill_2021_2026": annual_track_a_skill,
    }
