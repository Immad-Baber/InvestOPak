"""Strict Walk-Forward Train-Prior Baseline Evaluator for V3.

Implements Item 2:
- Recomputes majority-class and log-loss baselines using TRAINING-fold class frequencies only
  (strict walk-forward point-in-time, no lookahead into evaluation folds).
- Evaluates on raw, excess, and rank-tercile targets across expanding folds (2021-2026).
- Computes Accuracy Skill and Log Loss Skill with 95% date-block bootstrap confidence intervals.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from src.temporal_engine import build_annual_walk_forward_folds


def evaluate_train_prior_baselines(
    panel_df: pd.DataFrame,
    target_cols: List[str] = ["target_raw_cls_20d", "target_excess_cls_20d", "target_rank_tercile_cls_20d"],
    eval_years: List[int] = list(range(2021, 2027)),
    n_bootstrap: int = 2500,
    block_size_days: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute strictly causal training-fold prior baselines and skill with block-bootstrap CIs."""
    folds = build_annual_walk_forward_folds(
        panel_df,
        eval_years=eval_years,
        horizon_sessions=20,
        embargo_sessions=5,
        window_mode="expanding",
        target_end_col="target_end_date",
    )

    results = {}

    for tcol in target_cols:
        all_y_true = []
        all_y_base_pred = []
        all_p_base_pred = []
        all_eval_dfs = []

        fold_priors = []

        for fold in folds:
            yr = fold.eval_year
            outer_tr = fold.outer_train_df
            outer_ev = fold.outer_eval_df

            y_tr = outer_tr[tcol].astype(int).to_numpy()
            y_ev = outer_ev[tcol].astype(int).to_numpy()

            # Train-only class frequencies
            tr_counts = np.bincount(y_tr, minlength=3)
            tr_priors = tr_counts / tr_counts.sum()
            tr_maj_class = int(np.argmax(tr_priors))

            fold_priors.append({
                "year": yr,
                "train_samples": len(y_tr),
                "eval_samples": len(y_ev),
                "train_priors": [round(float(p), 4) for p in tr_priors],
                "train_majority_class": tr_maj_class,
            })

            # Predictions on evaluation fold using train-only priors
            y_base = np.full(len(y_ev), tr_maj_class, dtype=int)
            p_base = np.tile(tr_priors, (len(y_ev), 1))

            all_y_true.append(y_ev)
            all_y_base_pred.append(y_base)
            all_p_base_pred.append(p_base)

            ev_sub = outer_ev[["effective_ticker", "trading_date", tcol]].copy()
            ev_sub["y_true"] = y_ev
            ev_sub["y_base_pred"] = y_base
            ev_sub["p_base_0"] = p_base[:, 0]
            ev_sub["p_base_1"] = p_base[:, 1]
            ev_sub["p_base_2"] = p_base[:, 2]
            all_eval_dfs.append(ev_sub)

        y_all = np.concatenate(all_y_true)
        y_base_all = np.concatenate(all_y_base_pred)
        p_base_all = np.vstack(all_p_base_pred)
        full_df = pd.concat(all_eval_dfs, ignore_index=True)

        # Baseline performance metrics
        acc_base = accuracy_score(y_all, y_base_all)
        ll_base = log_loss(y_all, p_base_all, labels=[0, 1, 2])

        # Date-block bootstrap for baseline and skill
        dates = sorted(full_df["trading_date"].unique())
        blocks = [dates[i : i + block_size_days] for i in range(0, len(dates), block_size_days)]
        n_b = len(blocks)
        blk_idx_map = {b: full_df.index[full_df["trading_date"].isin(blocks[b])].to_numpy() for b in range(n_b)}

        rng = np.random.default_rng(seed)
        boot_base_acc = []
        boot_base_ll = []

        for _ in range(n_bootstrap):
            sampled_b = rng.integers(0, n_b, size=n_b)
            idx = np.concatenate([blk_idx_map[b] for b in sampled_b if len(blk_idx_map[b]) > 0])
            b_acc = accuracy_score(y_all[idx], y_base_all[idx])
            b_ll = log_loss(y_all[idx], p_base_all[idx], labels=[0, 1, 2])
            boot_base_acc.append(b_acc)
            boot_base_ll.append(b_ll)

        results[tcol] = {
            "samples": len(y_all),
            "train_prior_baseline_accuracy": round(float(acc_base), 4),
            "train_prior_baseline_accuracy_ci95": (
                round(float(np.percentile(boot_base_acc, 2.5)), 4),
                round(float(np.percentile(boot_base_acc, 97.5)), 4),
            ),
            "train_prior_baseline_log_loss": round(float(ll_base), 4),
            "train_prior_baseline_log_loss_ci95": (
                round(float(np.percentile(boot_base_ll, 2.5)), 4),
                round(float(np.percentile(boot_base_ll, 97.5)), 4),
            ),
            "fold_priors": fold_priors,
            "eval_df": full_df,
        }

    return results


def compute_skill_with_bootstrap(
    oof_model_df: pd.DataFrame,
    base_eval_df: pd.DataFrame,
    n_bootstrap: int = 2500,
    block_size_days: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute accuracy skill and log loss skill vs train-prior baseline with 95% CIs."""
    # Align rows
    merged = pd.merge(
        oof_model_df[["effective_ticker", "trading_date", "y_true", "p_bearish", "p_sideways", "p_bullish"]],
        base_eval_df[["effective_ticker", "trading_date", "y_base_pred", "p_base_0", "p_base_1", "p_base_2"]],
        on=["effective_ticker", "trading_date"],
        how="inner",
    )

    y_true = merged["y_true"].to_numpy().astype(int)
    p_model = merged[["p_bearish", "p_sideways", "p_bullish"]].to_numpy()
    p_model = np.clip(p_model / np.maximum(p_model.sum(axis=1, keepdims=True), 1e-12), 1e-6, 1.0 - 1e-6)
    p_model /= p_model.sum(axis=1, keepdims=True)
    y_model = np.argmax(p_model, axis=1)

    y_base = merged["y_base_pred"].to_numpy().astype(int)
    p_base = merged[["p_base_0", "p_base_1", "p_base_2"]].to_numpy()

    acc_mod = accuracy_score(y_true, y_model)
    acc_base = accuracy_score(y_true, y_base)
    acc_skill = acc_mod - acc_base

    ll_mod = log_loss(y_true, p_model, labels=[0, 1, 2])
    ll_base = log_loss(y_true, p_base, labels=[0, 1, 2])
    ll_skill = ll_base - ll_mod  # positive means model beats baseline

    # Date-block bootstrap for skill differences
    dates = sorted(merged["trading_date"].unique())
    blocks = [dates[i : i + block_size_days] for i in range(0, len(dates), block_size_days)]
    n_b = len(blocks)
    blk_idx_map = {b: merged.index[merged["trading_date"].isin(blocks[b])].to_numpy() for b in range(n_b)}

    rng = np.random.default_rng(seed)
    boot_acc_skill = []
    boot_ll_skill = []

    for _ in range(n_bootstrap):
        sampled_b = rng.integers(0, n_b, size=n_b)
        idx = np.concatenate([blk_idx_map[b] for b in sampled_b if len(blk_idx_map[b]) > 0])

        m_acc = accuracy_score(y_true[idx], y_model[idx])
        b_acc = accuracy_score(y_true[idx], y_base[idx])
        boot_acc_skill.append(m_acc - b_acc)

        m_ll = log_loss(y_true[idx], p_model[idx], labels=[0, 1, 2])
        b_ll = log_loss(y_true[idx], p_base[idx], labels=[0, 1, 2])
        boot_ll_skill.append(b_ll - m_ll)

    ci_acc = (round(float(np.percentile(boot_acc_skill, 2.5)), 4), round(float(np.percentile(boot_acc_skill, 97.5)), 4))
    ci_ll = (round(float(np.percentile(boot_ll_skill, 2.5)), 4), round(float(np.percentile(boot_ll_skill, 97.5)), 4))

    is_acc_sig = bool(not (ci_acc[0] <= 0 <= ci_acc[1]))
    is_ll_sig = bool(not (ci_ll[0] <= 0 <= ci_ll[1]))

    p_acc = float(2.0 * min(float((np.array(boot_acc_skill) >= 0).mean()), float((np.array(boot_acc_skill) <= 0).mean())))
    p_ll = float(2.0 * min(float((np.array(boot_ll_skill) >= 0).mean()), float((np.array(boot_ll_skill) <= 0).mean())))

    p_str_acc = "< 0.001" if p_acc < 0.001 else f"{p_acc:.4f}"
    p_str_ll = "< 0.001" if p_ll < 0.001 else f"{p_ll:.4f}"

    return {
        "aligned_samples": len(merged),
        "model_accuracy": round(float(acc_mod), 4),
        "baseline_accuracy": round(float(acc_base), 4),
        "accuracy_skill": round(float(acc_skill), 4),
        "accuracy_skill_ci95": ci_acc,
        "ci_accuracy_skill_excludes_zero": is_acc_sig,
        "p_val_accuracy_skill": round(p_acc, 4),
        "p_val_accuracy_skill_str": p_str_acc,
        "is_accuracy_skill_significant": is_acc_sig,
        "model_log_loss": round(float(ll_mod), 4),
        "baseline_log_loss": round(float(ll_base), 4),
        "log_loss_skill": round(float(ll_skill), 4),
        "log_loss_skill_ci95": ci_ll,
        "ci_log_loss_skill_excludes_zero": is_ll_sig,
        "p_val_log_loss_skill": round(p_ll, 4),
        "p_val_log_loss_skill_str": p_str_ll,
        "is_log_loss_skill_significant": is_ll_sig,
    }
