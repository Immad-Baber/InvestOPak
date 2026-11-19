"""Stages 5 & 7: Track A — Independent Technical-Only Multi-Year, Multi-Regime Forecasting.

Forbidden inputs: ZERO fundamental features, ZERO news features, ZERO HMM outputs.
Evaluates:
1. Full multi-year expanding walk-forward across 2007-2026 (~19 PSX market years!)
   comparing Majority, HistoricalFrequency, Momentum, Logistic, XGBoost, HistGradientBoosting,
   ExtraTrees, RandomForest + continuous return regression (Zero, Mean, Ridge, XGBReg, HistGBDTReg).
2. Expanding vs Rolling-3yr vs Rolling-5yr vs Rolling-10yr window comparison (Part 7.3).
3. Multi-regime breakdown (ex-post Bull/Bear/Sideways, High/Low Vol, Major Drawdown years,
   worst-year, median-year, cross-fold std, feature stability).
4. Comparable 2023-2026 subset comparison against the 41.17% / 0.3864 HistGBDT benchmark.
5. Alternative horizons (5d, 10d, 20d, 60d with horizon-specific purging) &
   alternative targets (volatility-adjusted classes, KSE-100 excess returns, quantile labels).
6. Controlled feature-group ablations (Stock-only, Market-only, Stock+Market, and individual groups)
   + standardized Part 13 out-of-fold predictions parquet.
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
    TRACK_A_ALL_FEATURES,
    TRACK_A_GROUPS,
    TRACK_A_STOCK_ONLY_FEATURES,
)
from src.temporal_engine import (
    build_annual_walk_forward_folds,
    build_standardized_oof_contract,
    compute_classification_metrics,
    compute_regression_metrics,
    date_block_bootstrap_ci,
)

logger = logging.getLogger("independent_v2.track_a")


def _evaluate_model_across_folds(
    folds: List[Any],
    feature_cols: List[str],
    family: str,
    n_tune_trials: int = 6,
    seed: int = 42,
    horizon_sessions: int = 20,
    target_cls_col: str = "target_cls_20d",
    return_oof: bool = False,
) -> Dict[str, Any]:
    """Run inner-val tuning + outer-fold assessment across all folds (zero outer leakage)."""
    fold_rows = []
    all_y, all_p, all_eval_dfs, all_cutoffs = [], [], [], []
    selected_configs = []
    feature_importances_by_year = {}
    last_model_payload = None

    for i, fold in enumerate(folds):
        yr = fold.eval_year
        y_in_tr = fold.inner_train_df[target_cls_col].astype(int).to_numpy()
        y_in_va = fold.inner_val_df[target_cls_col].astype(int).to_numpy()
        y_out_tr = fold.outer_train_df[target_cls_col].astype(int).to_numpy()
        y_out_ev = fold.outer_eval_df[target_cls_col].astype(int).to_numpy()

        if (i + 1) % 5 == 0 or yr == folds[-1].eval_year:
            logger.info("    [%s] Year %d/%d (train_samples=%d, eval_samples=%d)", family, yr, folds[-1].eval_year, len(y_out_tr), len(y_out_ev))
        if family in ("majority", "hist_freq", "momentum_20d"):
            cnts = np.bincount(y_out_tr, minlength=3).astype(float)
            priors = cnts / max(cnts.sum(), 1.0)
            if family == "majority":
                maj = int(np.argmax(cnts))
                pm = np.full(3, 1e-6)
                pm[maj] = 1.0
                pm /= pm.sum()
                p_ev = np.tile(pm, (len(y_out_ev), 1))
            elif family == "hist_freq":
                p_ev = np.tile(priors, (len(y_out_ev), 1))
            else:
                # Trailing 20d return momentum classifier with train-fitted bucket probabilities
                r_tr = pd.to_numeric(fold.outer_train_df["ret_20d"], errors="coerce").fillna(0.0).to_numpy()
                r_ev = pd.to_numeric(fold.outer_eval_df["ret_20d"], errors="coerce").fillna(0.0).to_numpy()
                b_tr = np.where(r_tr < -3.0, 0, np.where(r_tr > 3.0, 2, 1))
                b_ev = np.where(r_ev < -3.0, 0, np.where(r_ev > 3.0, 2, 1))
                p_ev = np.zeros((len(y_out_ev), 3), dtype=float)
                for b in (0, 1, 2):
                    m_b = b_tr == b
                    bp = (np.bincount(y_out_tr[m_b], minlength=3).astype(float) + 1.0) if m_b.any() else priors + 1e-3
                    bp /= bp.sum()
                    p_ev[b_ev == b] = bp
            p_ev_cal = p_ev
        else:
            prep_in = StrictTrainOnlyPreprocessor(feature_cols)
            X_in_tr = prep_in.fit_transform(fold.inner_train_df, active_only=True)
            X_in_va = prep_in.transform(fold.inner_val_df, active_only=True)

            prep_out = StrictTrainOnlyPreprocessor(feature_cols)
            X_out_tr = prep_out.fit_transform(fold.outer_train_df, active_only=True)
            X_out_ev = prep_out.transform(fold.outer_eval_df, active_only=True)

            best_cfg, _ = tune_family_on_inner_val(
                family=family,
                X_in_tr=X_in_tr,
                y_in_tr=y_in_tr,
                X_in_va=X_in_va,
                y_in_va=y_in_va,
                n_trials=n_tune_trials,
                seed=seed + yr,
            )
            selected_configs.append({"year": yr, "params": best_cfg})

            # Validation-only temperature calibration on inner_val
            m_in, fitted_in_info = fit_classifier_single(family, X_in_tr, y_in_tr, X_in_va, y_in_va, best_cfg, seed=seed + yr, use_early_stopping=True)
            p_in_va = m_in.predict_proba(X_in_va)
            T = fit_temperature_scaler(p_in_va, y_in_va)

            # Refit on outer_train using fixed iteration count (zero outer peeking)
            m_out, _ = fit_classifier_single(family, X_out_tr, y_out_tr, None, None, fitted_in_info, seed=seed + yr, use_early_stopping=False)
            p_ev_cal = apply_temperature(m_out.predict_proba(X_out_ev), T)

            if hasattr(m_out, "feature_importances_"):
                imp = m_out.feature_importances_
                feature_importances_by_year[yr] = {
                    col: round(float(val), 5) for col, val in zip(X_out_tr.columns, imp)
                }
            elif hasattr(m_out, "named_steps") and "clf" in m_out.named_steps and hasattr(m_out.named_steps["clf"], "feature_importances_"):
                imp = m_out.named_steps["clf"].feature_importances_
                feature_importances_by_year[yr] = {
                    col: round(float(val), 5) for col, val in zip(X_out_tr.columns, imp)
                }

            if yr == folds[-1].eval_year:
                last_model_payload = {
                    "model": m_out,
                    "feature_names": list(X_out_tr.columns),
                    "params": fitted_in_info,
                    "temperature": T,
                    "training_cutoff": fold.metadata["outer_train_dates"][1],
                }

        m = compute_classification_metrics(y_out_ev, p_ev_cal)
        fold_rows.append(
            {
                "year": yr,
                "train_dates": fold.metadata["outer_train_dates"],
                "eval_dates": fold.metadata["outer_eval_dates"],
                "train_samples": fold.metadata["outer_train_samples"],
                "eval_samples": m["samples"],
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
            all_eval_dfs.append(fold.outer_eval_df)
            all_cutoffs.extend([fold.metadata["outer_train_dates"][1]] * len(y_out_ev))

    y_pool = np.concatenate(all_y)
    p_pool = np.vstack(all_p)
    pooled = compute_classification_metrics(y_pool, p_pool)
    f1s = [r["macro_f1"] for r in fold_rows]
    accs = [r["accuracy"] for r in fold_rows]
    lls = [r["log_loss"] for r in fold_rows]

    out = {
        "family": family,
        "years_evaluated": len(fold_rows),
        "pooled": pooled,
        "mean_year_macro_f1": round(float(np.mean(f1s)), 4),
        "median_year_macro_f1": round(float(np.median(f1s)), 4),
        "worst_year_macro_f1": round(float(np.min(f1s)), 4),
        "best_year_macro_f1": round(float(np.max(f1s)), 4),
        "std_year_macro_f1": round(float(np.std(f1s)), 4),
        "mean_year_accuracy": round(float(np.mean(accs)), 4),
        "mean_year_log_loss": round(float(np.mean(lls)), 4),
        "per_year": fold_rows,
        "selected_configs": selected_configs,
        "feature_importances_by_year": feature_importances_by_year,
        "last_model_payload": last_model_payload,
    }
    if return_oof:
        out["oof_eval_df"] = pd.concat(all_eval_dfs, ignore_index=True)
        out["oof_probs"] = p_pool
        out["oof_y"] = y_pool
        out["oof_cutoffs"] = all_cutoffs
    return out


def run_track_a_technical_experiments(
    tech_panel: pd.DataFrame,
    kse100_v2: pd.DataFrame,
) -> Dict[str, Any]:
    """Execute complete Track A Technical-Only research suite."""
    logger.info("=== TRACK A: TECHNICAL-ONLY INDEPENDENT FORECASTING ===")
    regime_table = build_ex_post_kse100_regime_table(kse100_v2)

    # Primary 20-session clean dataset (2003-2026 after 200d KSE-100 + stock warmup)
    base20 = tech_panel[tech_panel["is_warmup_200d_v2"] & tech_panel["target_clean_20d"]].copy().reset_index(drop=True)
    base20["target_end_date"] = base20["target_end_date_20d"]

    eval_years_full = list(range(2007, 2027))
    exp_folds = build_annual_walk_forward_folds(
        base20,
        eval_years=eval_years_full,
        horizon_sessions=20,
        embargo_sessions=cfg.EMBARGO_SESSIONS,
        window_mode="expanding",
        min_train_rows=1000,
        min_eval_rows=200,
    )
    logger.info("Track A multi-year expanding folds constructed: %d years (%d to %d)", len(exp_folds), exp_folds[0].eval_year, exp_folds[-1].eval_year)

    # 1. Compare all candidate classification model families across all ~19 years (2007-2026)
    cp1_file = cfg.CHECKPOINTS_DIR / "track_a_step1.joblib"
    if cp1_file.exists():
        logger.info("Track A: Loading Step 1 checkpoint from %s...", cp1_file.name)
        cp1_data = joblib.load(cp1_file)
        model_results = cp1_data["model_results"]
        oof_store = cp1_data["oof_store"]
        best_fam = cp1_data["best_fam"]
        best_oof = oof_store[best_fam]
        best_f1_ci = cp1_data["best_f1_ci"]
        best_ll_ci = cp1_data["best_ll_ci"]
        logger.info("  -> Step 1 restored successfully: best_fam=%s (pooled_f1=%.4f)", best_fam, model_results[best_fam]["pooled"]["macro_f1"])
    else:
        families = [
            ("majority", 1),
            ("hist_freq", 1),
            ("momentum_20d", 1),
            ("logistic", 2),
            ("xgboost", 2),
            ("hist_gbdt", 2),
            ("extratrees", 1),
            ("random_forest", 1),
        ]
        model_results = {}
        oof_store = {}
        for fam, trials in families:
            logger.info("Track A [Expanding 2007-2026 | %s] (trials/yr=%d)...", fam, trials)
            need_oof = fam in ("hist_gbdt", "xgboost", "logistic")
            res = _evaluate_model_across_folds(
                exp_folds, TRACK_A_ALL_FEATURES, fam, n_tune_trials=trials, seed=cfg.RANDOM_SEED, return_oof=need_oof
            )
            if need_oof:
                oof_store[fam] = {
                    "df": res.pop("oof_eval_df"),
                    "probs": res.pop("oof_probs"),
                    "y": res.pop("oof_y"),
                    "cutoffs": res.pop("oof_cutoffs"),
                }
            lp = res.pop("last_model_payload", None)
            if lp is not None and fam in ("hist_gbdt", "xgboost"):
                joblib.dump(lp, cfg.TRACK_A_DIR / f"track_a_{fam}_latest.joblib")
            model_results[fam] = res

        # Pick strongest Track A classification family by pooled Macro F1 (tie-break Log Loss)
        ml_fams = ["logistic", "xgboost", "hist_gbdt", "extratrees", "random_forest"]
        best_fam = max(ml_fams, key=lambda f: (model_results[f]["pooled"]["macro_f1"], -model_results[f]["pooled"]["log_loss"]))
        best_oof = oof_store[best_fam]

        # 20-session date-block bootstrap 95% CI for best Track A model vs HistoricalFrequency
        best_f1_ci = date_block_bootstrap_ci(
            best_oof["df"]["trading_date"],
            lambda idx: float(f1_score(best_oof["y"][idx], np.argmax(best_oof["probs"][idx], axis=1), average="macro", zero_division=0)),
            block_sessions=20,
            n_boot=300,
            seed=cfg.RANDOM_SEED,
        )
        best_ll_ci = date_block_bootstrap_ci(
            best_oof["df"]["trading_date"],
            lambda idx: float(log_loss(best_oof["y"][idx], best_oof["probs"][idx], labels=[0, 1, 2])),
            block_sessions=20,
            n_boot=300,
            seed=cfg.RANDOM_SEED,
        )
        joblib.dump(
            {
                "model_results": model_results,
                "oof_store": oof_store,
                "best_fam": best_fam,
                "best_f1_ci": best_f1_ci,
                "best_ll_ci": best_ll_ci,
            },
            cp1_file,
        )
        logger.info("  -> Step 1 completed and saved to checkpoint: %s", cp1_file.name)

    # 2. Continuous 20-session Return Regression across all 2007-2026 folds
    cp2_file = cfg.CHECKPOINTS_DIR / "track_a_step2.joblib"
    oof_contract_path = cfg.TRACK_A_DIR / "oof_predictions_track_a_20d.parquet"
    if cp2_file.exists() and oof_contract_path.exists():
        logger.info("Track A: Loading Step 2 checkpoint from %s...", cp2_file.name)
        cp2_data = joblib.load(cp2_file)
        regression_results = cp2_data["regression_results"]
        best_reg_oof = cp2_data["best_reg_oof"]
        logger.info("  -> Step 2 restored successfully (HistGBDT RMSE=%.4f)", regression_results["hist_gbdt_reg"]["rmse"])
    else:
        logger.info("Track A: Running 20-session return regression (Zero, Mean, Ridge, XGBReg, HistGBDTReg)...")
        reg_preds_store = {k: [] for k in ["zero_return", "historical_mean", "ridge", "xgboost_reg", "hist_gbdt_reg"]}
        reg_y_all = []
        for fold in exp_folds:
            prep_out = StrictTrainOnlyPreprocessor(TRACK_A_ALL_FEATURES)
            X_tr = prep_out.fit_transform(fold.outer_train_df, active_only=True)
            X_ev = prep_out.transform(fold.outer_eval_df, active_only=True)
            y_tr = fold.outer_train_df["target_ret_20d_pct"].astype(float).to_numpy()
            y_ev = fold.outer_eval_df["target_ret_20d_pct"].astype(float).to_numpy()
            reg_y_all.append(y_ev)
            reg_preds_store["zero_return"].append(np.zeros(len(y_ev)))
            reg_preds_store["historical_mean"].append(np.full(len(y_ev), float(np.mean(y_tr))))
            for r_fam in ["ridge", "xgboost_reg", "hist_gbdt_reg"]:
                rm = fit_regressor_single(r_fam, X_tr, y_tr, None, None, seed=cfg.RANDOM_SEED + fold.eval_year)
                reg_preds_store[r_fam].append(rm.predict(X_ev))

        y_reg_cat = np.concatenate(reg_y_all)
        regression_results = {k: compute_regression_metrics(y_reg_cat, np.concatenate(v)) for k, v in reg_preds_store.items()}
        best_reg_oof = np.concatenate(reg_preds_store["hist_gbdt_reg"])

        # Save Part 13 standardized OOF predictions contract for best Track A model
        oof_contract = build_standardized_oof_contract(
            eval_df=best_oof["df"],
            probs=best_oof["probs"],
            predicted_return=best_reg_oof,
            target_horizon_sessions=20,
            target_definition="20d_raw_return_pct_3class_pm3pct",
            model_family=f"technical_only_{best_fam}",
            model_version=f"track_a_{best_fam}_v2.0.0",
            training_cutoffs=best_oof["cutoffs"],
            feature_version=cfg.FEATURE_VERSION,
            data_version=cfg.DATA_VERSION_V2,
            source_provenance="module0_v1.0.1_ohlcv_and_kse100->data_v2/track_a_technical_panel.parquet",
        )
        oof_contract.to_parquet(oof_contract_path, index=False)
        joblib.dump({"regression_results": regression_results, "best_reg_oof": best_reg_oof}, cp2_file)
        logger.info("  -> Step 2 completed and saved to checkpoint: %s", cp2_file.name)

    # 3. Expanding vs Rolling Window Comparison (3y, 5y, 10y) on common 2013-2026 evaluation years
    cp3_file = cfg.CHECKPOINTS_DIR / "track_a_step3.joblib"
    if cp3_file.exists():
        logger.info("Track A: Loading Step 3 checkpoint from %s...", cp3_file.name)
        window_comparison = joblib.load(cp3_file)
        logger.info("  -> Step 3 restored successfully (%d window modes)", len(window_comparison))
    else:
        logger.info("Track A: Running Expanding vs Rolling (3y, 5y, 10y) comparison on 2013-2026...")
        common_win_years = list(range(2013, 2027))
        window_comparison = {}
        for w_label, w_mode, r_yrs in [
            ("expanding", "expanding", None),
            ("rolling_3yr", "rolling", 3),
            ("rolling_5yr", "rolling", 5),
            ("rolling_10yr", "rolling", 10),
        ]:
            w_folds = build_annual_walk_forward_folds(
                base20, eval_years=common_win_years, horizon_sessions=20, embargo_sessions=cfg.EMBARGO_SESSIONS, window_mode=w_mode, rolling_years=r_yrs, min_train_rows=1000, min_eval_rows=200
            )
            w_res = _evaluate_model_across_folds(w_folds, TRACK_A_ALL_FEATURES, best_fam, n_tune_trials=1, seed=cfg.RANDOM_SEED)
            window_comparison[w_label] = {
                "eval_years": [f.eval_year for f in w_folds],
                "pooled_accuracy": w_res["pooled"]["accuracy"],
                "pooled_balanced_accuracy": w_res["pooled"]["balanced_accuracy"],
                "pooled_macro_f1": w_res["pooled"]["macro_f1"],
                "pooled_log_loss": w_res["pooled"]["log_loss"],
                "mean_year_macro_f1": w_res["mean_year_macro_f1"],
                "worst_year_macro_f1": w_res["worst_year_macro_f1"],
                "std_year_macro_f1": w_res["std_year_macro_f1"],
            }
        joblib.dump(window_comparison, cp3_file)
        logger.info("  -> Step 3 completed and saved to checkpoint: %s", cp3_file.name)

    # 4. Ex-Post Multi-Regime & Sector Performance Breakdown for Best Track A Model
    yr_rows = model_results[best_fam]["per_year"]
    regime_breakdown: Dict[str, Dict[str, List[float]]] = {"trend": {}, "volatility": {}, "drawdown": {}}
    per_year_with_regime = []
    for r in yr_rows:
        reg_info = regime_table.get(r["year"], {})
        tr = reg_info.get("trend_regime_ex_post", "UNKNOWN")
        vr = reg_info.get("vol_regime_ex_post", "UNKNOWN")
        dr = reg_info.get("drawdown_regime_ex_post", "UNKNOWN")
        regime_breakdown["trend"].setdefault(tr, []).append(r["macro_f1"])
        regime_breakdown["volatility"].setdefault(vr, []).append(r["macro_f1"])
        regime_breakdown["drawdown"].setdefault(dr, []).append(r["macro_f1"])
        per_year_with_regime.append({**r, **reg_info})

    regime_summary = {
        axis: {
            k: {"years": len(v), "mean_macro_f1": round(float(np.mean(v)), 4), "min_macro_f1": round(float(np.min(v)), 4), "max_macro_f1": round(float(np.max(v)), 4)}
            for k, v in grp.items()
        }
        for axis, grp in regime_breakdown.items()
    }

    # Sector breakdown across 2007-2026 OOF
    sector_breakdown = {}
    if "sector_canonical" in best_oof["df"].columns:
        for sec, g in best_oof["df"].groupby("sector_canonical"):
            if len(g) >= 1000:
                idx = g.index.to_numpy()
                sm = compute_classification_metrics(best_oof["y"][idx], best_oof["probs"][idx])
                sector_breakdown[str(sec)] = {"samples": sm["samples"], "accuracy": sm["accuracy"], "macro_f1": sm["macro_f1"], "log_loss": sm["log_loss"]}
    sector_breakdown = dict(sorted(sector_breakdown.items(), key=lambda kv: kv[1]["samples"], reverse=True))

    # Comparable 2023-2026 subset check (for fair reference alongside combined_v3 2023-2026 window)
    mask_23_26 = pd.to_datetime(best_oof["df"]["trading_date"]).dt.year >= 2023
    comp_23_26 = compute_classification_metrics(best_oof["y"][mask_23_26.to_numpy()], best_oof["probs"][mask_23_26.to_numpy()])

    # 5. Controlled Feature-Group Ablations (Part 12) on 2015-2026 expanding folds
    cp5_file = cfg.CHECKPOINTS_DIR / "track_a_step5.joblib"
    if cp5_file.exists():
        logger.info("Track A: Loading Step 5 checkpoint from %s...", cp5_file.name)
        ablation_results = joblib.load(cp5_file)
        logger.info("  -> Step 5 restored successfully (%d ablation groups)", len(ablation_results))
    else:
        logger.info("Track A: Running feature-group ablations (Stock-Only, Market-Only, Groups, All)...")
        abl_folds = [f for f in exp_folds if f.eval_year >= 2015]
        ablation_groups = {
            "1_stock_technical_only": TRACK_A_STOCK_ONLY_FEATURES,
            "2_market_context_only": TRACK_A_GROUPS["market_context"],
            "3_price_trend_only": TRACK_A_GROUPS["price_trend"],
            "4_momentum_only": TRACK_A_GROUPS["momentum"],
            "5_volatility_only": TRACK_A_GROUPS["volatility"],
            "6_volume_only": TRACK_A_GROUPS["volume"],
            "7_all_technical_plus_market": TRACK_A_ALL_FEATURES,
        }
        ablation_results = {}
        for gname, gcols in ablation_groups.items():
            ares = _evaluate_model_across_folds(abl_folds, gcols, best_fam, n_tune_trials=1, seed=cfg.RANDOM_SEED)
            ablation_results[gname] = {
                "feature_count": len(gcols),
                "pooled_accuracy": ares["pooled"]["accuracy"],
                "pooled_balanced_accuracy": ares["pooled"]["balanced_accuracy"],
                "pooled_macro_f1": ares["pooled"]["macro_f1"],
                "pooled_log_loss": ares["pooled"]["log_loss"],
                "mean_year_macro_f1": ares["mean_year_macro_f1"],
            }
        joblib.dump(ablation_results, cp5_file)
        logger.info("  -> Step 5 completed and saved to checkpoint: %s", cp5_file.name)

    # 6. Alternative Horizons (5d, 10d, 20d, 60d — horizon-specific purging!) & Alternative Targets (Part 6.2 & 6.3)
    cp6_file = cfg.CHECKPOINTS_DIR / "track_a_step6.joblib"
    if cp6_file.exists():
        logger.info("Track A: Loading Step 6 checkpoint from %s...", cp6_file.name)
        cp6_data = joblib.load(cp6_file)
        horizon_results = cp6_data["horizon_results"]
        alt_targets = cp6_data["alt_targets"]
        imp_stability = cp6_data["imp_stability"]
        logger.info("  -> Step 6 restored successfully (%d horizons, %d alt targets)", len(horizon_results), len(alt_targets))
    else:
        logger.info("Track A: Running alternative horizons (5d, 10d, 20d, 60d) and target formulations...")
        horizon_results = {}
        for h in [5, 10, 20, 60]:
            sub_h = tech_panel[tech_panel["is_warmup_200d_v2"] & tech_panel[f"target_clean_{h}d"]].copy().reset_index(drop=True)
            sub_h["target_end_date"] = sub_h[f"target_end_date_{h}d"]
            h_folds = build_annual_walk_forward_folds(
                sub_h, eval_years=list(range(2018, 2027)), horizon_sessions=h, embargo_sessions=cfg.EMBARGO_SESSIONS, window_mode="expanding", min_train_rows=1000, min_eval_rows=200
            )
            m_h = _evaluate_model_across_folds(h_folds, TRACK_A_ALL_FEATURES, best_fam, n_tune_trials=1, seed=cfg.RANDOM_SEED, horizon_sessions=h, target_cls_col=f"target_cls_{h}d")
            b_h = _evaluate_model_across_folds(h_folds, TRACK_A_ALL_FEATURES, "hist_freq", n_tune_trials=1, seed=cfg.RANDOM_SEED, horizon_sessions=h, target_cls_col=f"target_cls_{h}d")
            horizon_results[f"{h}d"] = {
                "horizon_sessions": h,
                "thresholds_pct": list(cfg.HORIZON_THRESHOLDS[h]),
                "purge_plus_embargo_sessions": h + cfg.EMBARGO_SESSIONS,
                "samples": m_h["pooled"]["samples"],
                "best_model_accuracy": m_h["pooled"]["accuracy"],
                "best_model_macro_f1": m_h["pooled"]["macro_f1"],
                "best_model_log_loss": m_h["pooled"]["log_loss"],
                "hist_freq_macro_f1": b_h["pooled"]["macro_f1"],
                "hist_freq_log_loss": b_h["pooled"]["log_loss"],
            }

        # Alternative 20d Target Formulations (Volatility-adjusted, KSE-100 Excess Return, Quantile Terciles) on 2018-2026
        alt_targets = {}
        sub20_alt = base20.copy()
        vol_band = (sub20_alt["vol_20d"] / np.sqrt(252.0 / 20.0)).clip(lower=1.5, upper=15.0) * 0.5
        sub20_alt["target_vol_adj"] = np.where(sub20_alt["target_ret_20d_pct"] < -vol_band, 0, np.where(sub20_alt["target_ret_20d_pct"] > vol_band, 2, 1))
        sub20_alt["target_excess_cls"] = np.where(sub20_alt["target_excess_20d_pct"] < -3.0, 0, np.where(sub20_alt["target_excess_20d_pct"] > 3.0, 2, 1))
        sub20_alt["target_quantile_cls"] = sub20_alt.groupby("trading_date")["target_ret_20d_pct"].transform(
            lambda s: pd.qcut(s.rank(method="first"), q=3, labels=[0, 1, 2]).astype(int) if len(s) >= 6 else 1
        )

        for tname, tcol, desc in [
            ("volatility_adjusted_20d", "target_vol_adj", "20d return vs +/- 0.5 * 20d trailing volatility"),
            ("kse100_excess_20d_pm3pct", "target_excess_cls", "stock_ret_20d - kse100_ret_20d vs +/-3%"),
            ("cross_sectional_terciles_20d", "target_quantile_cls", "Same-day cross-sectional bottom/middle/top tercile"),
        ]:
            t_df = sub20_alt.dropna(subset=[tcol]).copy()
            t_folds = build_annual_walk_forward_folds(t_df, eval_years=list(range(2018, 2027)), horizon_sessions=20, embargo_sessions=cfg.EMBARGO_SESSIONS, min_train_rows=1000, min_eval_rows=200)
            tm = _evaluate_model_across_folds(t_folds, TRACK_A_ALL_FEATURES, best_fam, n_tune_trials=1, seed=cfg.RANDOM_SEED, target_cls_col=tcol)
            tb = _evaluate_model_across_folds(t_folds, TRACK_A_ALL_FEATURES, "hist_freq", n_tune_trials=1, seed=cfg.RANDOM_SEED, target_cls_col=tcol)
            alt_targets[tname] = {
                "definition": desc,
                "samples": tm["pooled"]["samples"],
                "model_accuracy": tm["pooled"]["accuracy"],
                "model_macro_f1": tm["pooled"]["macro_f1"],
                "model_log_loss": tm["pooled"]["log_loss"],
                "hist_freq_macro_f1": tb["pooled"]["macro_f1"],
                "hist_freq_log_loss": tb["pooled"]["log_loss"],
            }

        # Feature importance stability summary (from XGBoost across all ~19 years)
        xgb_imps = model_results["xgboost"]["feature_importances_by_year"]
        imp_stability = {}
        if xgb_imps:
            imp_df = pd.DataFrame(xgb_imps).T.fillna(0.0)
            top_feats = imp_df.mean().sort_values(ascending=False).head(15)
            imp_stability = {
                f: {"mean_gain_share": round(float(imp_df[f].mean()), 4), "std_across_years": round(float(imp_df[f].std()), 4)}
                for f in top_feats.index
            }
        joblib.dump({"horizon_results": horizon_results, "alt_targets": alt_targets, "imp_stability": imp_stability}, cp6_file)
        logger.info("  -> Step 6 completed and saved to checkpoint: %s", cp6_file.name)

    return {
        "track": "Track A — Independent Technical-Only Forecasting",
        "forbidden_inputs_verified": "ZERO fundamentals, ZERO news, ZERO HMM",
        "primary_eval_years": [f.eval_year for f in exp_folds],
        "best_classification_family": best_fam,
        "best_model_20d_block_ci": {"macro_f1_ci95": best_f1_ci, "log_loss_ci95": best_ll_ci},
        "classification_models_2007_2026": model_results,
        "regression_models_2007_2026": regression_results,
        "expanding_vs_rolling_2013_2026": window_comparison,
        "per_year_with_ex_post_regimes": per_year_with_regime,
        "ex_post_regime_summary": regime_summary,
        "sector_breakdown_2007_2026": sector_breakdown,
        "comparable_2023_2026_subset_best_model": {
            "note": "Evaluated on full Track A universe (102 tickers) over 2023-2026; compare carefully against combined_v3 97-ticker common cohort (41.17% acc, 0.3864 F1).",
            **comp_23_26,
        },
        "feature_group_ablations_2015_2026": ablation_results,
        "alternative_horizons_2018_2026": horizon_results,
        "alternative_target_formulations_2018_2026": alt_targets,
        "xgb_feature_importance_stability_across_years": imp_stability,
        "oof_contract_parquet": str(oof_contract_path),
    }
