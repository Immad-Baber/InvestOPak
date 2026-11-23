"""Chronological Walk-Forward Threshold Selector (Leakage-Safe Second-Level Validation).

Implements Phase D:
- Pre-eval cutoff: strictly 25 trading sessions (20-session horizon + 5-session embargo)
  before the first trading date of each evaluation year.
- Selects optimal confidence threshold on historical OOF data only using conservative lower bound.
- Evaluates frozen threshold on unseen evaluation year.
- Supports sensitivity analysis across coverage constraints (20%, 30%, 40%, 50%).
- Aggregates performance across eras: 2007-2015, 2016-2020, 2021-2023, 2024-2026.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

logger = logging.getLogger("confidence.walk_forward")

ERAS = {
    "2007-2015": (2007, 2015),
    "2016-2020": (2016, 2020),
    "2021-2023": (2021, 2023),
    "2024-2026": (2024, 2026),
}


def run_walk_forward_threshold_selection(
    df: pd.DataFrame,
    min_coverage_constraint: float = 0.30,
    min_samples: int = 100,
    candidate_thresholds: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    """Execute leakage-safe walk-forward threshold selection.
    
    Returns:
    - per_year_df: DataFrame of year-by-year selected thresholds and unseen eval metrics.
    - era_summary: Dict of aggregate performance across the 4 key historical eras.
    - pooled_eval_df: Pooled predictions for all non-warmup years with selected threshold flags.
    """
    if candidate_thresholds is None:
        candidate_thresholds = np.linspace(0.3333, 0.65, 65)

    all_dates = sorted(df["trading_date"].unique())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    years = sorted(df["year"].unique())
    records = []
    eval_accepted_dfs = []

    for yr in years:
        eval_mask = df["year"] == yr
        eval_dates = sorted(df.loc[eval_mask, "trading_date"].unique())
        if not eval_dates:
            continue

        first_eval_date = eval_dates[0]
        first_idx = date_to_idx[first_eval_date]

        # Purge 20 sessions + 5 sessions embargo = 25 trading sessions strictly prior
        cutoff_idx = first_idx - 25

        if cutoff_idx < 0:
            # 2007 has 0 historical OOF data: marked strictly as WARM_UP
            ev_df = df[eval_mask]
            yt = ev_df["y_true"].to_numpy().astype(int)
            yp = ev_df["y_pred"].to_numpy().astype(int)
            records.append({
                "year": int(yr),
                "status": "WARM_UP",
                "selected_threshold": np.nan,
                "hist_samples": 0,
                "eval_samples": len(ev_df),
                "eval_coverage_pct": np.nan,
                "eval_selective_acc": np.nan,
                "eval_baseline_acc": round(float(accuracy_score(yt, yp)), 4),
                "accuracy_lift": np.nan,
                "eval_balanced_acc": round(float(balanced_accuracy_score(yt, yp)), 4),
                "eval_macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
            })
            continue

        cutoff_date = all_dates[cutoff_idx]
        hist_df = df[df["trading_date"] <= cutoff_date]

        if len(hist_df) < min_samples:
            ev_df = df[eval_mask]
            yt = ev_df["y_true"].to_numpy().astype(int)
            yp = ev_df["y_pred"].to_numpy().astype(int)
            records.append({
                "year": int(yr),
                "status": "WARM_UP_INSUFFICIENT_SAMPLES",
                "selected_threshold": np.nan,
                "hist_samples": len(hist_df),
                "eval_samples": len(ev_df),
                "eval_coverage_pct": np.nan,
                "eval_selective_acc": np.nan,
                "eval_baseline_acc": round(float(accuracy_score(yt, yp)), 4),
                "accuracy_lift": np.nan,
                "eval_balanced_acc": round(float(balanced_accuracy_score(yt, yp)), 4),
                "eval_macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
            })
            continue

        # Optimize threshold on hist_df
        h_conf = hist_df["conf"].to_numpy()
        h_pred = hist_df["y_pred"].to_numpy()
        h_true = hist_df["y_true"].to_numpy().astype(int)
        n_hist = len(hist_df)

        best_th = 0.3333
        best_obj = -999.0

        for th in candidate_thresholds:
            m = h_conf >= th
            n_acc = int(m.sum())
            cov = n_acc / n_hist
            if cov < min_coverage_constraint or n_acc < min_samples:
                continue

            acc = float(np.mean(h_pred[m] == h_true[m]))
            se = float(np.sqrt(acc * (1.0 - acc) / n_acc))
            obj = acc - 1.0 * se  # Conservative 1-sigma lower confidence bound

            if obj > best_obj:
                best_obj = obj
                best_th = th

        # Apply frozen threshold to unseen evaluation year
        ev_df = df[eval_mask].copy()
        ev_conf = ev_df["conf"].to_numpy()
        ev_pred = ev_df["y_pred"].to_numpy()
        ev_true = ev_df["y_true"].to_numpy().astype(int)
        n_eval = len(ev_df)

        ev_mask = ev_conf >= best_th
        ev_n_acc = int(ev_mask.sum())
        ev_cov = ev_n_acc / n_eval if n_eval > 0 else 0.0

        base_acc = float(accuracy_score(ev_true, ev_pred))

        if ev_n_acc > 0:
            sel_acc = float(accuracy_score(ev_true[ev_mask], ev_pred[ev_mask]))
            sel_bal = float(balanced_accuracy_score(ev_true[ev_mask], ev_pred[ev_mask]))
            sel_f1 = float(f1_score(ev_true[ev_mask], ev_pred[ev_mask], average="macro", zero_division=0))
            diff_acc = sel_acc - base_acc
            ev_df["is_accepted_wf"] = ev_mask
            eval_accepted_dfs.append(ev_df)
        else:
            sel_acc = np.nan
            sel_bal = np.nan
            sel_f1 = np.nan
            diff_acc = np.nan

        records.append({
            "year": int(yr),
            "status": "EVALUATED",
            "selected_threshold": round(float(best_th), 4),
            "hist_samples": len(hist_df),
            "eval_samples": n_eval,
            "eval_coverage_pct": round(ev_cov * 100.0, 2),
            "eval_selective_acc": round(sel_acc, 4) if not np.isnan(sel_acc) else np.nan,
            "eval_baseline_acc": round(base_acc, 4),
            "accuracy_lift": round(diff_acc, 4) if not np.isnan(diff_acc) else np.nan,
            "eval_balanced_acc": round(sel_bal, 4) if not np.isnan(sel_bal) else np.nan,
            "eval_macro_f1": round(sel_f1, 4) if not np.isnan(sel_f1) else np.nan,
        })

    per_year_df = pd.DataFrame(records)

    # Compute Era Aggregates
    era_summary = {}
    if eval_accepted_dfs:
        all_eval_merged = pd.concat(eval_accepted_dfs, ignore_index=True)
    else:
        all_eval_merged = pd.DataFrame()

    for era_name, (y_start, y_end) in ERAS.items():
        era_rows = per_year_df[per_year_df["year"].between(y_start, y_end)]
        evaluated_rows = era_rows[era_rows["status"] == "EVALUATED"]

        if evaluated_rows.empty:
            era_summary[era_name] = {
                "years": f"{y_start}-{y_end}",
                "status": "ALL_WARM_UP",
                "mean_coverage_pct": np.nan,
                "mean_selective_acc": np.nan,
                "mean_baseline_acc": np.nan,
                "mean_accuracy_lift": np.nan,
            }
            continue

        if not all_eval_merged.empty:
            m_era = all_eval_merged["year"].between(y_start, y_end)
            era_data = all_eval_merged[m_era]
            tot_era = len(df[df["year"].between(y_start, y_end)])

            acc_era_data = era_data[era_data["is_accepted_wf"]]
            n_acc_era = len(acc_era_data)
            pooled_cov = (n_acc_era / tot_era) * 100.0 if tot_era > 0 else 0.0

            if n_acc_era > 0:
                pooled_sel_acc = float(accuracy_score(acc_era_data["y_true"], acc_era_data["y_pred"]))
                pooled_bal_acc = float(balanced_accuracy_score(acc_era_data["y_true"], acc_era_data["y_pred"]))
                pooled_f1 = float(f1_score(acc_era_data["y_true"], acc_era_data["y_pred"], average="macro", zero_division=0))
            else:
                pooled_sel_acc = np.nan
                pooled_bal_acc = np.nan
                pooled_f1 = np.nan

            base_era_data = df[df["year"].between(y_start, y_end)]
            pooled_base_acc = float(accuracy_score(base_era_data["y_true"], base_era_data["y_pred"]))
            pooled_lift = pooled_sel_acc - pooled_base_acc if not np.isnan(pooled_sel_acc) else np.nan

            era_summary[era_name] = {
                "years": f"{y_start}-{y_end}",
                "total_samples": tot_era,
                "accepted_samples": n_acc_era,
                "pooled_coverage_pct": round(pooled_cov, 2),
                "pooled_selective_acc": round(pooled_sel_acc, 4),
                "pooled_baseline_acc": round(pooled_base_acc, 4),
                "pooled_accuracy_lift": round(pooled_lift, 4),
                "pooled_balanced_acc": round(pooled_bal_acc, 4),
                "pooled_macro_f1": round(pooled_f1, 4),
                "mean_selected_threshold": round(float(evaluated_rows["selected_threshold"].mean()), 4),
            }

    return per_year_df, era_summary, all_eval_merged


def run_walk_forward_sensitivity(
    df: pd.DataFrame,
    coverage_targets: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Run sensitivity analysis across min coverage constraints (20%, 30%, 40%, 50%)."""
    if coverage_targets is None:
        coverage_targets = [0.20, 0.30, 0.40, 0.50]

    sensitivity_results = {}
    for cov_tgt in coverage_targets:
        key = f"cov_{int(cov_tgt * 100)}pct"
        per_yr, era_sum, merged_df = run_walk_forward_threshold_selection(
            df, min_coverage_constraint=cov_tgt
        )

        # Pooled performance across all evaluated non-warmup years
        eval_only = merged_df[merged_df["is_accepted_wf"]]
        all_eval_years = df[df["year"] >= 2008]

        tot_eval = len(all_eval_years)
        tot_acc = len(eval_only)
        p_cov = (tot_acc / tot_eval) * 100.0 if tot_eval > 0 else 0.0

        if tot_acc > 0:
            p_sel_acc = float(accuracy_score(eval_only["y_true"], eval_only["y_pred"]))
            p_bal_acc = float(balanced_accuracy_score(eval_only["y_true"], eval_only["y_pred"]))
            p_f1 = float(f1_score(eval_only["y_true"], eval_only["y_pred"], average="macro", zero_division=0))
        else:
            p_sel_acc = np.nan
            p_bal_acc = np.nan
            p_f1 = np.nan

        p_base_acc = float(accuracy_score(all_eval_years["y_true"], all_eval_years["y_pred"]))
        p_lift = p_sel_acc - p_base_acc if not np.isnan(p_sel_acc) else np.nan

        sensitivity_results[key] = {
            "min_coverage_constraint": cov_tgt,
            "overall_pooled_coverage_pct": round(p_cov, 2),
            "overall_pooled_selective_acc": round(p_sel_acc, 4),
            "overall_pooled_baseline_acc": round(p_base_acc, 4),
            "overall_accuracy_lift": round(p_lift, 4),
            "overall_balanced_acc": round(p_bal_acc, 4),
            "overall_macro_f1": round(p_f1, 4),
            "eras": era_sum,
        }

    return sensitivity_results
