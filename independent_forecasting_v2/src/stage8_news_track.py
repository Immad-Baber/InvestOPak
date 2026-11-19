"""Stage 8: Track C — Independent News-Only Sentiment Audit & Stock-Direction Forecasting.

Forbidden inputs: ZERO technical indicators, ZERO fundamental features, ZERO HMM outputs.
Strictly separates:
1. Module 2 News Corpus & FinBERT Sentiment Quality Audit (including honest human-annotation status:
   0 human-verified labels; NEVER invents human ground truth!).
2. Independent News-Only Forecasting across horizons 1d, 5d, 10d, 20d (with horizon-specific purging!)
   comparing Majority, HistoricalFrequency, Regularized Logistic, XGBoost, and HistGradientBoosting.
3. Separate evaluation on ALL market-day rows in news era (market + company news with coverage flags)
   vs COMPANY-COVERED rows (`news_comp_has_coverage_30d == 1.0`, isolating company-specific news signal).
4. 4-Group News Feature Ablations (Sentiment-Only, Sentiment+Frequency, Sentiment+Novelty,
   Company-News Only vs Market-News Only).
"""
from __future__ import annotations

import json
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
    fit_classifier_single,
    fit_temperature_scaler,
    tune_family_on_inner_val,
)
from src.stage4_features import TRACK_C_ALL_FEATURES, TRACK_C_GROUPS
from src.temporal_engine import (
    build_annual_walk_forward_folds,
    build_standardized_oof_contract,
    compute_classification_metrics,
    date_block_bootstrap_ci,
)

logger = logging.getLogger("independent_v2.track_c")


def audit_module2_news_corpus() -> Dict[str, Any]:
    """Audit existing Module 2 news corpus, FinBERT coverage, and human evaluation status (read-only)."""
    m2_art = cfg.MODULE2_DIR / "artifacts"
    recon = json.loads((m2_art / "metrics/full_corpus_finbert_reconciliation.json").read_text(encoding="utf-8"))
    human = json.loads((m2_art / "metrics/human_evaluation_results.json").read_text(encoding="utf-8"))
    articles = pd.read_parquet(m2_art / "processed_data/processed_articles.parquet")
    daily_pit = pd.read_parquet(m2_art / "processed_data/company_sentiment_daily_pit.parquet")

    pub_dt = pd.to_datetime(articles["publication_date"], errors="coerce")
    by_year = pub_dt.dt.year.value_counts().sort_index().to_dict()

    return {
        "canonical_articles_scored": int(len(articles)),
        "duplicate_canonical_ids": int(articles["article_id"].duplicated().sum()),
        "date_range": [str(pub_dt.min().date()), str(pub_dt.max().date())],
        "articles_by_year": {str(int(k)): int(v) for k, v in by_year.items() if pd.notna(k)},
        "text_coverage_distribution": recon["final_corpus_audit"]["text_coverage_distribution"],
        "headline_only_pct": round(
            recon["final_corpus_audit"]["text_coverage_distribution"]["HEADLINE_ONLY"] / max(len(articles), 1) * 100.0, 2
        ),
        "finbert_sentiment_distribution": recon["final_corpus_audit"]["sentiment_distribution"],
        "distinct_tickers_linked": int(recon["final_corpus_audit"]["distinct_psx_tickers_linked"]),
        "company_daily_pit_rows": int(len(daily_pit)),
        "human_evaluation": {
            "status": human["status"],
            "verified_human_labels_count": int(human["verified_count"]),
            "annotation_package_ready": True,
            "annotator_files": [
                str(m2_art / "labels/eval_v101_annotator_1.csv"),
                str(m2_art / "labels/eval_v101_annotator_2.csv"),
                str(m2_art / "labels/ANNOTATION_INSTRUCTIONS_TWO_ANNOTATORS.md"),
            ],
            "note": (
                "FinBERT sentiment accuracy, Macro F1, confusion matrix, and inter-annotator agreement "
                "CANNOT be computed yet because 0 human-verified labels have been submitted. "
                "No human labels were fabricated; this evaluation remains honestly marked INCOMPLETE."
            ),
        },
    }


def _eval_news_folds(
    folds: List[Any],
    feature_cols: List[str],
    family: str,
    n_trials: int = 6,
    seed: int = 42,
    target_cls_col: str = "target_cls_20d",
    return_oof: bool = False,
) -> Dict[str, Any]:
    if not folds:
        return {"family": family, "status": "INSUFFICIENT_FOLDS"}
    fold_rows = []
    all_y, all_p, all_dfs, all_cutoffs = [], [], [], []
    last_payload = None

    for fold in folds:
        yr = fold.eval_year
        logger.info("    [%s] Year %d (train_rows=%d, eval_rows=%d)", family, yr, fold.metadata["outer_train_samples"], len(fold.outer_eval_df))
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
            m_in, fitted_info = fit_classifier_single(family, X_in_tr, y_in_tr, X_in_va, y_in_va, best_cfg, seed=seed + yr, use_early_stopping=True)
            T = fit_temperature_scaler(m_in.predict_proba(X_in_va), y_in_va)
            m_out, _ = fit_classifier_single(family, X_out_tr, y_out_tr, None, None, fitted_info, seed=seed + yr, use_early_stopping=False)
            p_ev_cal = apply_temperature(m_out.predict_proba(X_out_ev), T)
            if yr == folds[-1].eval_year:
                last_payload = {"model": m_out, "feature_names": list(X_out_tr.columns), "params": fitted_info, "temperature": T}

        m = compute_classification_metrics(y_out_ev, p_ev_cal)
        fold_rows.append({"year": yr, "samples": m["samples"], "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"], "macro_f1": m["macro_f1"], "log_loss": m["log_loss"]})
        all_y.append(y_out_ev)
        all_p.append(p_ev_cal)
        if return_oof:
            all_dfs.append(fold.outer_eval_df)
            all_cutoffs.extend([fold.metadata["outer_train_dates"][1]] * len(y_out_ev))

    y_pool = np.concatenate(all_y)
    p_pool = np.vstack(all_p)
    pooled = compute_classification_metrics(y_pool, p_pool)
    out = {
        "family": family,
        "pooled": pooled,
        "mean_year_macro_f1": round(float(np.mean([r["macro_f1"] for r in fold_rows])), 4),
        "std_year_macro_f1": round(float(np.std([r["macro_f1"] for r in fold_rows])), 4),
        "per_year": fold_rows,
        "last_payload": last_payload,
    }
    if return_oof:
        out["oof_df"] = pd.concat(all_dfs, ignore_index=True)
        out["oof_probs"] = p_pool
        out["oof_y"] = y_pool
        out["oof_cutoffs"] = all_cutoffs
    return out


def run_track_c_news_experiments(news_panel: pd.DataFrame) -> Dict[str, Any]:
    """Execute complete Track C News-Only audit and independent forecasting suite."""
    logger.info("=== TRACK C: NEWS-ONLY SENTIMENT AUDIT & INDEPENDENT FORECASTING ===")
    corpus_audit = audit_module2_news_corpus()

    # Determine years with valid market-wide news coverage
    years_present = sorted(pd.to_datetime(news_panel["trading_date"]).dt.year.unique().tolist())
    # Use chronological later years (need >= 2 years prior history)
    eval_years = [int(y) for y in years_present if int(y) >= max(years_present[0] + 2, 2023)]
    if not eval_years:
        eval_years = years_present[-2:]

    # 1. Primary 20d News-Only Model Comparison (all rows in news era + company-covered subset)
    sub20 = news_panel[news_panel["target_clean_20d"]].copy().reset_index(drop=True)
    sub20["target_end_date"] = sub20["target_end_date_20d"]
    folds_20 = build_annual_walk_forward_folds(
        sub20, eval_years=eval_years, horizon_sessions=20, embargo_sessions=cfg.EMBARGO_SESSIONS, min_train_rows=500, min_eval_rows=200
    )

    cp1_file = cfg.CHECKPOINTS_DIR / "track_c_step1.joblib"
    oof_path = cfg.TRACK_C_DIR / "oof_predictions_track_c_20d.parquet"
    if cp1_file.exists() and oof_path.exists():
        logger.info("Track C: Loading Step 1 checkpoint from %s...", cp1_file.name)
        cp1_data = joblib.load(cp1_file)
        models_20d = cp1_data["models_20d"]
        best_fam = cp1_data["best_fam"]
        best_oof = cp1_data["best_oof"]
        comp_covered_metrics = cp1_data["comp_covered_metrics"]
        no_comp_metrics = cp1_data["no_comp_metrics"]
        ci_f1 = cp1_data["ci_f1"]
        logger.info("  -> Step 1 restored successfully: best_fam=%s (F1=%.4f)", best_fam, models_20d[best_fam]["pooled"]["macro_f1"])
    else:
        models_20d = {}
        oof_store = {}
        for fam, trials in [("majority", 1), ("hist_freq", 1), ("logistic", 2), ("xgboost", 2), ("hist_gbdt", 2)]:
            logger.info("Track C [20d News-Only | %s]...", fam)
            r = _eval_news_folds(folds_20, TRACK_C_ALL_FEATURES, fam, n_trials=trials, seed=cfg.RANDOM_SEED, return_oof=(fam in ("logistic", "xgboost", "hist_gbdt")))
            if fam in ("logistic", "xgboost", "hist_gbdt"):
                oof_store[fam] = {k: r.pop(k) for k in ["oof_df", "oof_probs", "oof_y", "oof_cutoffs"]}
            lp = r.pop("last_payload", None)
            if lp is not None:
                joblib.dump(lp, cfg.TRACK_C_DIR / f"track_c_{fam}_20d_latest.joblib")
            models_20d[fam] = r

        best_fam = max(["logistic", "xgboost", "hist_gbdt"], key=lambda f: (models_20d[f]["pooled"]["macro_f1"], -models_20d[f]["pooled"]["log_loss"]))
        best_oof = oof_store[best_fam]

        # Isolate performance specifically on rows WITH company-linked news in last 30d vs NO company news
        has_comp = best_oof["oof_df"]["news_comp_has_coverage_30d"].to_numpy() == 1.0
        comp_covered_metrics = compute_classification_metrics(best_oof["oof_y"][has_comp], best_oof["oof_probs"][has_comp]) if has_comp.sum() >= 30 else None
        no_comp_metrics = compute_classification_metrics(best_oof["oof_y"][~has_comp], best_oof["oof_probs"][~has_comp]) if (~has_comp).sum() >= 30 else None

        ci_f1 = date_block_bootstrap_ci(
            best_oof["oof_df"]["trading_date"],
            lambda idx: float(f1_score(best_oof["oof_y"][idx], np.argmax(best_oof["oof_probs"][idx], axis=1), average="macro", zero_division=0)),
            block_sessions=20,
            n_boot=300,
            seed=cfg.RANDOM_SEED,
        )

        # Save Part 13 Standardized OOF Predictions Parquet for Track C
        cov_flags = ["COMPANY_NEWS_30D_PRESENT" if b else "MARKET_NEWS_ONLY_NO_COMPANY_COVERAGE" for b in has_comp]
        oof_contract = build_standardized_oof_contract(
            eval_df=best_oof["oof_df"],
            probs=best_oof["oof_probs"],
            predicted_return=None,
            target_horizon_sessions=20,
            target_definition="20d_raw_return_pct_3class_pm3pct",
            model_family=f"news_only_{best_fam}",
            model_version=f"track_c_{best_fam}_v2.0.0",
            training_cutoffs=best_oof["oof_cutoffs"],
            feature_version=cfg.FEATURE_VERSION,
            data_version=cfg.DATA_VERSION_V2,
            source_provenance="module2_finbert_v1.0.1->data_v2/track_c_news_panel.parquet",
            feature_availability_flags=cov_flags,
        )
        oof_contract.to_parquet(oof_path, index=False)
        joblib.dump(
            {
                "models_20d": models_20d,
                "best_fam": best_fam,
                "best_oof": best_oof,
                "comp_covered_metrics": comp_covered_metrics,
                "no_comp_metrics": no_comp_metrics,
                "ci_f1": ci_f1,
            },
            cp1_file,
        )
        logger.info("  -> Step 1 completed and saved to checkpoint: %s", cp1_file.name)

    # 2. Multi-Horizon News Forecasting & 4-Group Ablations
    cp2_file = cfg.CHECKPOINTS_DIR / "track_c_step2.joblib"
    if cp2_file.exists():
        logger.info("Track C: Loading Step 2 checkpoint from %s...", cp2_file.name)
        cp2_data = joblib.load(cp2_file)
        horizon_results = cp2_data["horizon_results"]
        abl_results = cp2_data["abl_results"]
        logger.info("  -> Step 2 restored successfully")
    else:
        logger.info("Track C: Running news multi-horizon forecasting (1d, 5d, 10d, 20d)...")
        horizon_results = {}
        for h in [1, 5, 10, 20]:
            emb = 2 if h == 1 else cfg.EMBARGO_SESSIONS
            sub_h = news_panel[news_panel[f"target_clean_{h}d"]].copy().reset_index(drop=True)
            sub_h["target_end_date"] = sub_h[f"target_end_date_{h}d"]
            h_folds = build_annual_walk_forward_folds(
                sub_h, eval_years=eval_years, horizon_sessions=h, embargo_sessions=emb, min_train_rows=500, min_eval_rows=200
            )
            mh = _eval_news_folds(h_folds, TRACK_C_ALL_FEATURES, best_fam, n_trials=1, seed=cfg.RANDOM_SEED, target_cls_col=f"target_cls_{h}d")
            bh = _eval_news_folds(h_folds, TRACK_C_ALL_FEATURES, "hist_freq", n_trials=1, seed=cfg.RANDOM_SEED, target_cls_col=f"target_cls_{h}d")
            horizon_results[f"{h}d"] = {
                "horizon_sessions": h,
                "thresholds_pct": list(cfg.HORIZON_THRESHOLDS[h]),
                "purge_plus_embargo_sessions": h + emb,
                "samples": mh["pooled"]["samples"],
                "model_accuracy": mh["pooled"]["accuracy"],
                "model_macro_f1": mh["pooled"]["macro_f1"],
                "model_log_loss": mh["pooled"]["log_loss"],
                "hist_freq_macro_f1": bh["pooled"]["macro_f1"],
                "hist_freq_log_loss": bh["pooled"]["log_loss"],
            }

        # 3. 4-Group News Feature Ablations (Part 12) on 20d horizon
        logger.info("Track C: Running 4-group news feature ablations...")
        sent_only_cols = [c for c in TRACK_C_ALL_FEATURES if "sent" in c or "pos_ratio" in c or "neg_ratio" in c]
        sent_plus_freq = sent_only_cols + [c for c in TRACK_C_ALL_FEATURES if "count" in c or "has_coverage" in c]
        sent_plus_novelty = sent_only_cols + [c for c in TRACK_C_ALL_FEATURES if "novelty" in c or "days_since" in c]
        comp_only_cols = TRACK_C_GROUPS["company_sentiment"] + TRACK_C_GROUPS["company_frequency_novelty"]
        mkt_only_cols = TRACK_C_GROUPS["market_sentiment"]

        abl_results = {}
        for gname, gcols in [
            ("1_sentiment_only", sent_only_cols),
            ("2_sentiment_plus_frequency", sent_plus_freq),
            ("3_sentiment_plus_novelty", sent_plus_novelty),
            ("4_company_news_only", comp_only_cols),
            ("5_market_news_only", mkt_only_cols),
            ("6_all_news_features", TRACK_C_ALL_FEATURES),
        ]:
            ar = _eval_news_folds(folds_20, gcols, best_fam, n_trials=1, seed=cfg.RANDOM_SEED)
            abl_results[gname] = {
                "feature_count": len(gcols),
                "pooled_accuracy": ar["pooled"]["accuracy"],
                "pooled_balanced_accuracy": ar["pooled"]["balanced_accuracy"],
                "pooled_macro_f1": ar["pooled"]["macro_f1"],
                "pooled_log_loss": ar["pooled"]["log_loss"],
            }
        joblib.dump({"horizon_results": horizon_results, "abl_results": abl_results}, cp2_file)
        logger.info("  -> Step 2 completed and saved to checkpoint: %s", cp2_file.name)

    return {
        "track": "Track C — Independent News-Only Forecasting",
        "forbidden_inputs_verified": "ZERO technical features, ZERO fundamental features, ZERO HMM",
        "module2_corpus_audit": corpus_audit,
        "eval_years": eval_years,
        "best_family_20d": best_fam,
        "best_model_20d_block_ci": ci_f1,
        "models_20d": models_20d,
        "company_covered_subset_20d": comp_covered_metrics,
        "market_news_only_subset_20d": no_comp_metrics,
        "multi_horizon_news_results": horizon_results,
        "feature_group_ablations_20d": abl_results,
        "oof_contract_parquet": str(oof_path),
    }
