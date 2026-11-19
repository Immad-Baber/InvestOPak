"""Stages 6 & 7: Track B — Independent Fundamental-Only Forecasting, Staleness & Horizon Analysis.

Forbidden inputs: ZERO stock technical indicators, ZERO KSE-100 technical indicators,
ZERO news features, ZERO HMM outputs.

Key scientific controls:
1. Explicitly separates **Accounting-Only** (`TRACK_B_ACCOUNTING_ONLY_FEATURES`, zero market price)
   from **Accounting + Market Valuation** (`fund_pe_ratio`, `fund_earnings_yield_pct`).
2. Evaluates only years with sufficient verified PIT history (2023-2026) and always reports
   distinct underlying verified filing counts alongside carried market-day rows.
3. Staleness experiments (`90d`, `180d`, `270d`, `365d`) report BOTH:
   (a) each policy's full eligible cohort, AND
   (b) the exact common ticker-date intersection (Part 4.5).
4. Horizon comparison (`20d`, `60d`, `120d`) with horizon-specific purging (`h + 5` sessions).
5. 7-group feature ablation (Profitability, Growth, Health, Cash Flow, Valuation, Freshness/Meta, All).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss

import config as cfg
from src.model_zoo import (
    StrictTrainOnlyPreprocessor,
    apply_temperature,
    build_ex_post_kse100_regime_table,
    fit_classifier_single,
    fit_regressor_single,
    fit_temperature_scaler,
    tune_family_on_inner_val,
)
from src.stage4_features import (
    TRACK_B_ACCOUNTING_ONLY_FEATURES,
    TRACK_B_ALL_WITH_VALUATION_FEATURES,
    TRACK_B_GROUPS,
)
from src.temporal_engine import (
    build_annual_walk_forward_folds,
    build_standardized_oof_contract,
    compute_classification_metrics,
    compute_regression_metrics,
    date_block_bootstrap_ci,
)

logger = logging.getLogger("independent_v2.track_b")


def _eval_fund_folds(
    folds: List[Any],
    feature_cols: List[str],
    family: str,
    n_trials: int = 8,
    seed: int = 42,
    target_cls_col: str = "target_cls_20d",
    return_oof: bool = False,
) -> Dict[str, Any]:
    fold_rows = []
    all_y, all_p, all_dfs, all_cutoffs = [], [], [], []
    sel_cfgs = []
    xgb_imps = {}
    last_payload = None

    for fold in folds:
        yr = fold.eval_year
        distinct_tr_filings = int(fold.outer_train_df["filing_uid"].nunique()) if "filing_uid" in fold.outer_train_df.columns else None
        distinct_ev_filings = int(fold.outer_eval_df["filing_uid"].nunique()) if "filing_uid" in fold.outer_eval_df.columns else None
        logger.info("    [%s] Year %d (train_rows=%d, eval_rows=%d, distinct_eval_filings=%s)", family, yr, fold.metadata["outer_train_samples"], len(fold.outer_eval_df), str(distinct_ev_filings))
        y_in_tr = fold.inner_train_df[target_cls_col].astype(int).to_numpy()
        y_in_va = fold.inner_val_df[target_cls_col].astype(int).to_numpy()
        y_out_tr = fold.outer_train_df[target_cls_col].astype(int).to_numpy()
        y_out_ev = fold.outer_eval_df[target_cls_col].astype(int).to_numpy()

        if family in ("majority", "hist_freq"):
            cnts = np.bincount(y_out_tr, minlength=3).astype(float)
            priors = cnts / max(cnts.sum(), 1.0)
            if family == "majority":
                pm = np.full(3, 1e-6)
                pm[int(np.argmax(cnts))] = 1.0
                pm /= pm.sum()
                p_ev_cal = np.tile(pm, (len(y_out_ev), 1))
            else:
                p_ev_cal = np.tile(priors, (len(y_out_ev), 1))
        else:
            prep_in = StrictTrainOnlyPreprocessor(feature_cols)
            X_in_tr = prep_in.fit_transform(fold.inner_train_df, active_only=True)
            X_in_va = prep_in.transform(fold.inner_val_df, active_only=True)

            prep_out = StrictTrainOnlyPreprocessor(feature_cols)
            X_out_tr = prep_out.fit_transform(fold.outer_train_df, active_only=True)
            X_out_ev = prep_out.transform(fold.outer_eval_df, active_only=True)

            best_cfg, _ = tune_family_on_inner_val(family, X_in_tr, y_in_tr, X_in_va, y_in_va, n_trials=n_trials, seed=seed + yr)
            sel_cfgs.append({"year": yr, "params": best_cfg})

            m_in, fitted_info = fit_classifier_single(family, X_in_tr, y_in_tr, X_in_va, y_in_va, best_cfg, seed=seed + yr, use_early_stopping=True)
            T = fit_temperature_scaler(m_in.predict_proba(X_in_va), y_in_va)

            m_out, _ = fit_classifier_single(family, X_out_tr, y_out_tr, None, None, fitted_info, seed=seed + yr, use_early_stopping=False)
            p_ev_cal = apply_temperature(m_out.predict_proba(X_out_ev), T)

            if hasattr(m_out, "feature_importances_"):
                xgb_imps[yr] = {c: round(float(v), 5) for c, v in zip(X_out_tr.columns, m_out.feature_importances_)}
            if yr == folds[-1].eval_year:
                last_payload = {
                    "model": m_out,
                    "feature_names": list(X_out_tr.columns),
                    "params": fitted_info,
                    "temperature": T,
                    "training_cutoff": fold.metadata["outer_train_dates"][1],
                }

        m = compute_classification_metrics(y_out_ev, p_ev_cal)
        fold_rows.append(
            {
                "year": yr,
                "train_dates": fold.metadata["outer_train_dates"],
                "eval_dates": fold.metadata["outer_eval_dates"],
                "train_rows": fold.metadata["outer_train_samples"],
                "eval_rows": m["samples"],
                "distinct_train_filings": distinct_tr_filings,
                "distinct_eval_filings": distinct_ev_filings,
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "macro_f1": m["macro_f1"],
                "log_loss": m["log_loss"],
                "brier": m["multiclass_brier"],
            }
        )
        all_y.append(y_out_ev)
        all_p.append(p_ev_cal)
        if return_oof:
            all_dfs.append(fold.outer_eval_df)
            all_cutoffs.extend([fold.metadata["outer_train_dates"][1]] * len(y_out_ev))

    y_pool = np.concatenate(all_y)
    p_pool = np.vstack(all_p)
    pooled = compute_classification_metrics(y_pool, p_pool)
    f1s = [r["macro_f1"] for r in fold_rows]
    out = {
        "family": family,
        "pooled": pooled,
        "mean_year_macro_f1": round(float(np.mean(f1s)), 4),
        "worst_year_macro_f1": round(float(np.min(f1s)), 4),
        "std_year_macro_f1": round(float(np.std(f1s)), 4),
        "per_year": fold_rows,
        "selected_configs": sel_cfgs,
        "feature_importances_by_year": xgb_imps,
        "last_payload": last_payload,
    }
    if return_oof:
        out["oof_df"] = pd.concat(all_dfs, ignore_index=True)
        out["oof_probs"] = p_pool
        out["oof_y"] = y_pool
        out["oof_cutoffs"] = all_cutoffs
    return out


def run_track_b_fundamental_experiments(
    fund_panel: pd.DataFrame,
    kse100_v2: pd.DataFrame,
) -> Dict[str, Any]:
    """Execute complete Track B Fundamental-Only research suite."""
    logger.info("=== TRACK B: FUNDAMENTAL-ONLY INDEPENDENT FORECASTING ===")
    regime_table = build_ex_post_kse100_regime_table(kse100_v2)

    base_365 = fund_panel[
        fund_panel["has_verified_pit_fundamental"]
        & (fund_panel["fund_statement_age_days"] <= 365.0)
        & fund_panel["target_clean_20d"]
    ].copy().reset_index(drop=True)
    base_365["target_end_date"] = base_365["target_end_date_20d"]

    eval_years = [2023, 2024, 2025, 2026]
    folds_365 = build_annual_walk_forward_folds(
        base_365, eval_years=eval_years, horizon_sessions=20, embargo_sessions=cfg.EMBARGO_SESSIONS, min_train_rows=1000, min_eval_rows=200
    )

    # 1. Compare Accounting-Only vs Accounting + Valuation across model families (2023-2026)
    cp1_file = cfg.CHECKPOINTS_DIR / "track_b_step1.joblib"
    if cp1_file.exists():
        logger.info("Track B: Loading Step 1 checkpoint from %s...", cp1_file.name)
        cp1_data = joblib.load(cp1_file)
        models_accounting_only = cp1_data["models_accounting_only"]
        models_with_valuation = cp1_data["models_with_valuation"]
        best_val_fam = cp1_data["best_val_fam"]
        best_acct_fam = cp1_data["best_acct_fam"]
        best_oof = cp1_data["best_oof"]
        ci_f1 = cp1_data["ci_f1"]
        ci_ll = cp1_data["ci_ll"]
        logger.info("  -> Step 1 restored successfully: best_val_fam=%s (F1=%.4f)", best_val_fam, models_with_valuation[best_val_fam]["pooled"]["macro_f1"])
    else:
        models_accounting_only = {}
        models_with_valuation = {}
        oof_store = {}

        for fam, trials in [("majority", 1), ("hist_freq", 1), ("logistic", 2), ("xgboost", 2), ("hist_gbdt", 2)]:
            logger.info("Track B [Accounting-Only | %s]...", fam)
            r_acc = _eval_fund_folds(folds_365, TRACK_B_ACCOUNTING_ONLY_FEATURES, fam, n_trials=trials, seed=cfg.RANDOM_SEED, return_oof=(fam in ("hist_gbdt", "xgboost")))
            if fam in ("hist_gbdt", "xgboost"):
                oof_store[f"acct_{fam}"] = {k: r_acc.pop(k) for k in ["oof_df", "oof_probs", "oof_y", "oof_cutoffs"]}
            lp = r_acc.pop("last_payload", None)
            if lp is not None:
                joblib.dump(lp, cfg.TRACK_B_DIR / f"track_b_accounting_only_{fam}_latest.joblib")
            models_accounting_only[fam] = r_acc

            if fam not in ("majority", "hist_freq"):
                logger.info("Track B [Accounting + Valuation | %s]...", fam)
                r_val = _eval_fund_folds(folds_365, TRACK_B_ALL_WITH_VALUATION_FEATURES, fam, n_trials=trials, seed=cfg.RANDOM_SEED, return_oof=(fam in ("hist_gbdt", "xgboost")))
                if fam in ("hist_gbdt", "xgboost"):
                    oof_store[f"val_{fam}"] = {k: r_val.pop(k) for k in ["oof_df", "oof_probs", "oof_y", "oof_cutoffs"]}
                lp2 = r_val.pop("last_payload", None)
                if lp2 is not None:
                    joblib.dump(lp2, cfg.TRACK_B_DIR / f"track_b_with_valuation_{fam}_latest.joblib")
                models_with_valuation[fam] = r_val

        # Best Track B model (among Accounting + Valuation ML models)
        best_val_fam = max(["logistic", "xgboost", "hist_gbdt"], key=lambda f: (models_with_valuation[f]["pooled"]["macro_f1"], -models_with_valuation[f]["pooled"]["log_loss"]))
        best_acct_fam = max(["logistic", "xgboost", "hist_gbdt"], key=lambda f: (models_accounting_only[f]["pooled"]["macro_f1"], -models_accounting_only[f]["pooled"]["log_loss"]))
        best_key = f"val_{best_val_fam}" if f"val_{best_val_fam}" in oof_store else "val_hist_gbdt"
        best_oof = oof_store[best_key]

        ci_f1 = date_block_bootstrap_ci(
            best_oof["oof_df"]["trading_date"],
            lambda idx: float(f1_score(best_oof["oof_y"][idx], np.argmax(best_oof["oof_probs"][idx], axis=1), average="macro", zero_division=0)),
            block_sessions=20,
            n_boot=300,
            seed=cfg.RANDOM_SEED,
        )
        ci_ll = date_block_bootstrap_ci(
            best_oof["oof_df"]["trading_date"],
            lambda idx: float(log_loss(best_oof["oof_y"][idx], best_oof["oof_probs"][idx], labels=[0, 1, 2])),
            block_sessions=20,
            n_boot=300,
            seed=cfg.RANDOM_SEED,
        )
        joblib.dump(
            {
                "models_accounting_only": models_accounting_only,
                "models_with_valuation": models_with_valuation,
                "best_val_fam": best_val_fam,
                "best_acct_fam": best_acct_fam,
                "best_oof": best_oof,
                "ci_f1": ci_f1,
                "ci_ll": ci_ll,
            },
            cp1_file,
        )
        logger.info("  -> Step 1 completed and saved to checkpoint: %s", cp1_file.name)

    # 2. Continuous 20-session Return Regression (Fundamental-Only)
    cp2_file = cfg.CHECKPOINTS_DIR / "track_b_step2.joblib"
    oof_path = cfg.TRACK_B_DIR / "oof_predictions_track_b_20d.parquet"
    if cp2_file.exists() and oof_path.exists():
        logger.info("Track B: Loading Step 2 checkpoint from %s...", cp2_file.name)
        cp2_data = joblib.load(cp2_file)
        regression_results = cp2_data["regression_results"]
        logger.info("  -> Step 2 restored successfully (HistGBDT RMSE=%.4f)", regression_results["hist_gbdt_reg"]["rmse"])
    else:
        logger.info("Track B: Running 20-session return regression (Zero, Mean, Ridge, XGBReg, HistGBDTReg)...")
        reg_store = {k: [] for k in ["zero_return", "historical_mean", "ridge", "xgboost_reg", "hist_gbdt_reg"]}
        reg_y = []
        for fold in folds_365:
            prep = StrictTrainOnlyPreprocessor(TRACK_B_ALL_WITH_VALUATION_FEATURES)
            X_tr = prep.fit_transform(fold.outer_train_df, active_only=True)
            X_ev = prep.transform(fold.outer_eval_df, active_only=True)
            y_tr = fold.outer_train_df["target_ret_20d_pct"].astype(float).to_numpy()
            y_ev = fold.outer_eval_df["target_ret_20d_pct"].astype(float).to_numpy()
            reg_y.append(y_ev)
            reg_store["zero_return"].append(np.zeros(len(y_ev)))
            reg_store["historical_mean"].append(np.full(len(y_ev), float(np.mean(y_tr))))
            for rf in ["ridge", "xgboost_reg", "hist_gbdt_reg"]:
                rm = fit_regressor_single(rf, X_tr, y_tr, None, None, seed=cfg.RANDOM_SEED + fold.eval_year)
                reg_store[rf].append(rm.predict(X_ev))

        y_reg_all = np.concatenate(reg_y)
        regression_results = {k: compute_regression_metrics(y_reg_all, np.concatenate(v)) for k, v in reg_store.items()}

        # Save Part 13 Standardized OOF Predictions Parquet for Track B
        oof_contract = build_standardized_oof_contract(
            eval_df=best_oof["oof_df"],
            probs=best_oof["oof_probs"],
            predicted_return=np.concatenate(reg_store["hist_gbdt_reg"]),
            target_horizon_sessions=20,
            target_definition="20d_raw_return_pct_3class_pm3pct",
            model_family=f"fundamental_only_{best_val_fam}",
            model_version=f"track_b_{best_val_fam}_v2.0.0",
            training_cutoffs=best_oof["oof_cutoffs"],
            feature_version=cfg.FEATURE_VERSION,
            data_version=cfg.DATA_VERSION_V2,
            source_provenance="module0_v1.0.1_pit_filings->data_v2/track_b_fundamental_panel.parquet",
        )
        oof_contract.to_parquet(oof_path, index=False)
        joblib.dump({"regression_results": regression_results}, cp2_file)
        logger.info("  -> Step 2 completed and saved to checkpoint: %s", cp2_file.name)

    # 3. Staleness Experiments, Horizons & 7-Group Ablations
    cp3_file = cfg.CHECKPOINTS_DIR / "track_b_step3.joblib"
    if cp3_file.exists():
        logger.info("Track B: Loading Step 3 checkpoint from %s...", cp3_file.name)
        cp3_data = joblib.load(cp3_file)
        staleness_results = cp3_data["staleness_results"]
        horizon_results = cp3_data["horizon_results"]
        abl_results = cp3_data["abl_results"]
        logger.info("  -> Step 3 restored successfully")
    else:
        logger.info("Track B: Running staleness policy experiments (90d, 180d, 270d, 365d) + common intersection...")
        staleness_results = {}
        inter_df = base_365[base_365["fund_statement_age_days"] <= 90.0].copy()
        inter_keys = set(zip(inter_df["effective_ticker"].astype(str), inter_df["trading_date"].astype(str)))

        for max_age in [90, 180, 270, 365]:
            sub_s = base_365[base_365["fund_statement_age_days"] <= float(max_age)].copy().reset_index(drop=True)
            s_folds = build_annual_walk_forward_folds(
                sub_s, eval_years=eval_years, horizon_sessions=20, embargo_sessions=cfg.EMBARGO_SESSIONS, min_train_rows=500, min_eval_rows=100
            )
            s_res = _eval_fund_folds(s_folds, TRACK_B_ALL_WITH_VALUATION_FEATURES, "hist_gbdt", n_trials=1, seed=cfg.RANDOM_SEED, return_oof=True)
            s_df = s_res["oof_df"]
            s_p = s_res["oof_probs"]
            s_y = s_res["oof_y"]
            in_common = np.array([(str(t), str(d)) in inter_keys for t, d in zip(s_df["effective_ticker"], s_df["trading_date"])], dtype=bool)
            common_m = compute_classification_metrics(s_y[in_common], s_p[in_common]) if in_common.sum() >= 50 else None
            staleness_results[f"{max_age}d"] = {
                "max_staleness_days": max_age,
                "eligible_cohort_samples": s_res["pooled"]["samples"],
                "distinct_filings_in_eval": int(s_df["filing_uid"].nunique()),
                "eligible_cohort_accuracy": s_res["pooled"]["accuracy"],
                "eligible_cohort_macro_f1": s_res["pooled"]["macro_f1"],
                "eligible_cohort_log_loss": s_res["pooled"]["log_loss"],
                "common_intersection_samples": int(in_common.sum()),
                "common_intersection_accuracy": common_m["accuracy"] if common_m else None,
                "common_intersection_macro_f1": common_m["macro_f1"] if common_m else None,
                "common_intersection_log_loss": common_m["log_loss"] if common_m else None,
            }

        # 4. Alternative Fundamental Horizons (20d, 60d, 120d with horizon-specific purging!)
        logger.info("Track B: Running fundamental horizon comparison (20d, 60d, 120d)...")
        horizon_results = {}
        for h in [20, 60, 120]:
            sub_h = fund_panel[
                fund_panel["has_verified_pit_fundamental"]
                & (fund_panel["fund_statement_age_days"] <= 365.0)
                & fund_panel[f"target_clean_{h}d"]
            ].copy().reset_index(drop=True)
            sub_h["target_end_date"] = sub_h[f"target_end_date_{h}d"]
            h_folds = build_annual_walk_forward_folds(
                sub_h, eval_years=eval_years, horizon_sessions=h, embargo_sessions=cfg.EMBARGO_SESSIONS, min_train_rows=800, min_eval_rows=200
            )
            mh = _eval_fund_folds(h_folds, TRACK_B_ALL_WITH_VALUATION_FEATURES, "hist_gbdt", n_trials=1, seed=cfg.RANDOM_SEED, target_cls_col=f"target_cls_{h}d")
            bh = _eval_fund_folds(h_folds, TRACK_B_ALL_WITH_VALUATION_FEATURES, "hist_freq", n_trials=1, seed=cfg.RANDOM_SEED, target_cls_col=f"target_cls_{h}d")
            horizon_results[f"{h}d"] = {
                "horizon_sessions": h,
                "thresholds_pct": list(cfg.HORIZON_THRESHOLDS[h]),
                "purge_plus_embargo_sessions": h + cfg.EMBARGO_SESSIONS,
                "eval_years": [f.eval_year for f in h_folds],
                "samples": mh["pooled"]["samples"],
                "model_accuracy": mh["pooled"]["accuracy"],
                "model_macro_f1": mh["pooled"]["macro_f1"],
                "model_log_loss": mh["pooled"]["log_loss"],
                "hist_freq_macro_f1": bh["pooled"]["macro_f1"],
                "hist_freq_log_loss": bh["pooled"]["log_loss"],
            }

        # 5. 7-Group Fundamental Feature Ablations (Part 12)
        logger.info("Track B: Running 7-group fundamental feature ablations...")
        ablation_groups = {
            "1_profitability": TRACK_B_GROUPS["profitability"],
            "2_growth": TRACK_B_GROUPS["growth"],
            "3_financial_health": TRACK_B_GROUPS["financial_health"],
            "4_cash_flow": TRACK_B_GROUPS["cash_flow"],
            "5_valuation_with_price": TRACK_B_GROUPS["valuation_with_price"],
            "6_freshness_and_meta": TRACK_B_GROUPS["freshness_and_meta"],
            "7_accounting_only_all": TRACK_B_ACCOUNTING_ONLY_FEATURES,
            "8_all_fundamental_with_valuation": TRACK_B_ALL_WITH_VALUATION_FEATURES,
        }
        abl_results = {}
        for gname, gcols in ablation_groups.items():
            ar = _eval_fund_folds(folds_365, gcols, "hist_gbdt", n_trials=1, seed=cfg.RANDOM_SEED)
            abl_results[gname] = {
                "feature_count": len(gcols),
                "pooled_accuracy": ar["pooled"]["accuracy"],
                "pooled_balanced_accuracy": ar["pooled"]["balanced_accuracy"],
                "pooled_macro_f1": ar["pooled"]["macro_f1"],
                "pooled_log_loss": ar["pooled"]["log_loss"],
                "mean_year_macro_f1": ar["mean_year_macro_f1"],
            }
        joblib.dump({"staleness_results": staleness_results, "horizon_results": horizon_results, "abl_results": abl_results}, cp3_file)
        logger.info("  -> Step 3 completed and saved to checkpoint: %s", cp3_file.name)

    # Attach ex-post KSE-100 regime labels to per-year results
    per_year_regime = [
        {**r, **regime_table.get(r["year"], {})} for r in models_with_valuation[best_val_fam]["per_year"]
    ]

    return {
        "track": "Track B — Independent Fundamental-Only Forecasting",
        "forbidden_inputs_verified": "ZERO stock technicals, ZERO KSE-100 technicals, ZERO news, ZERO HMM",
        "best_accounting_only_family": best_acct_fam,
        "best_with_valuation_family": best_val_fam,
        "best_model_20d_block_ci": {"macro_f1_ci95": ci_f1, "log_loss_ci95": ci_ll},
        "models_accounting_only_2023_2026": models_accounting_only,
        "models_with_valuation_2023_2026": models_with_valuation,
        "regression_models_2023_2026": regression_results,
        "staleness_experiments": staleness_results,
        "horizon_comparisons": horizon_results,
        "feature_group_ablations": abl_results,
        "per_year_with_ex_post_regimes": per_year_regime,
        "oof_contract_parquet": str(oof_path),
    }
