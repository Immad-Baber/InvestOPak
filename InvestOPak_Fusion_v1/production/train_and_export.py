"""Train and Export Production Model Checkpoint for InvestOPak Technical Reference Engine.

Trains the M1 Technical Reference Model strictly on historical data up to 2024-12-31,
computes in-sample and out-of-sample metrics, and packages the versioned checkpoint
into InvestOPak_Fusion_v1/production/artifacts/model_v1.0.0/.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
import xgboost as xgb

from .config import (
    ARTIFACTS_DIR,
    CLASS_MAPPING,
    CONFIDENCE_THRESHOLD,
    FEATURE_NAMES,
    MODEL_NAME,
    MODEL_VERSION,
    PREDICTION_HORIZON_SESSIONS,
    REPO_ROOT,
    TARGET_NAME,
    TRAINING_CUTOFF_DATE,
    XGB_PARAMS,
)
from .model_artifact import ModelArtifact

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("production.export")


def train_and_export_production_model() -> ModelArtifact:
    """Train reference model and export production artifact."""
    data_path = REPO_ROOT / "InvestOPak_Fusion_v1" / "artifacts" / "unified_features_2021_2026.parquet"
    if not data_path.exists():
        raise FileNotFoundError(f"Unified dataset missing at {data_path}")

    logger.info("Loading unified dataset from %s...", data_path.name)
    df = pd.read_parquet(data_path)

    # Use the 20d target
    tgt_col = "target_raw_cls_20d" if "target_raw_cls_20d" in df.columns else TARGET_NAME
    valid_mask = df[tgt_col].notna()
    df_clean = df[valid_mask].copy().sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)

    # Training split strictly up to TRAINING_CUTOFF_DATE (2024-12-31)
    train_mask = df_clean["trading_date"] <= TRAINING_CUTOFF_DATE
    test_mask = df_clean["trading_date"] > TRAINING_CUTOFF_DATE

    X_train = df_clean.loc[train_mask, FEATURE_NAMES].fillna(0.0).values
    y_train = df_clean.loc[train_mask, tgt_col].astype(int).values

    X_test = df_clean.loc[test_mask, FEATURE_NAMES].fillna(0.0).values
    y_test = df_clean.loc[test_mask, tgt_col].astype(int).values
    test_dates = df_clean.loc[test_mask, "trading_date"].values
    test_fwd_ret = df_clean.loc[test_mask, "fwd_ret_20d"].values

    logger.info("Training set: %d samples (2021-01-01 to %s)", len(X_train), TRAINING_CUTOFF_DATE)
    logger.info("Evaluation holdout set: %d samples (> %s)", len(X_test), TRAINING_CUTOFF_DATE)

    # Instantiate and fit XGBoost classifier
    clf = xgb.XGBClassifier(**XGB_PARAMS)
    clf.fit(X_train, y_train)

    # Evaluate In-Sample
    p_tr = clf.predict_proba(X_train)
    tr_acc = float(accuracy_score(y_train, np.argmax(p_tr, axis=1)))
    tr_loss = float(log_loss(y_train, p_tr, labels=[0, 1, 2]))

    # Evaluate Holdout
    p_te = clf.predict_proba(X_test)
    te_preds = np.argmax(p_te, axis=1)
    te_acc = float(accuracy_score(y_test, te_preds))
    te_bal_acc = float(balanced_accuracy_score(y_test, te_preds))
    te_f1 = float(f1_score(y_test, te_preds, average="macro", zero_division=0))
    te_loss = float(log_loss(y_test, p_te, labels=[0, 1, 2]))

    # Confidence Thresholding at tau = 0.40
    confidences = np.max(p_te, axis=1)
    accept_mask = confidences >= CONFIDENCE_THRESHOLD
    coverage = float(np.mean(accept_mask))
    acc_cond = float(accuracy_score(y_test[accept_mask], te_preds[accept_mask])) if np.sum(accept_mask) > 0 else 0.0

    # Daily Cross-Sectional IC on Holdout
    score_te = p_te[:, 2] - p_te[:, 0]
    df_eval = pd.DataFrame({"date": test_dates, "score": score_te, "ret": test_fwd_ret})
    daily_ics = []
    for dt, grp in df_eval.groupby("date"):
        if len(grp) >= 10 and grp["score"].std() > 1e-6 and grp["ret"].std() > 1e-6:
            r, _ = stats.spearmanr(grp["score"], grp["ret"])
            if not np.isnan(r):
                daily_ics.append(r)
    daily_ic_mean = float(np.mean(daily_ics)) if daily_ics else 0.0

    logger.info("Holdout Evaluation Metrics:")
    logger.info("  Unconditional Accuracy: %.2f%% | Balanced Acc: %.2f%% | Macro-F1: %.4f", te_acc * 100, te_bal_acc * 100, te_f1)
    logger.info("  Log Loss: %.4f | Daily Cross-Sectional IC Mean: %+.4f", te_loss, daily_ic_mean)
    logger.info("  Selective Accuracy (tau=%.2f): %.2f%% (Coverage: %.1f%%)", CONFIDENCE_THRESHOLD, acc_cond * 100, coverage * 100)

    # Feature Importance
    importances = {col: float(imp) for col, imp in zip(FEATURE_NAMES, clf.feature_importances_)}
    sorted_importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

    metadata = {
        "model_name": MODEL_NAME,
        "version": MODEL_VERSION,
        "model_type": "XGBClassifier",
        "training_cutoff_date": TRAINING_CUTOFF_DATE,
        "target_definition": {
            "name": TARGET_NAME,
            "horizon_sessions": PREDICTION_HORIZON_SESSIONS,
            "class_mapping": CLASS_MAPPING,
            "bearish_cutoff_pct": -3.0,
            "bullish_cutoff_pct": 3.0,
        },
        "feature_schema": FEATURE_NAMES,
        "hyperparameters": XGB_PARAMS,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "training_samples": len(X_train),
        "holdout_samples": len(X_test),
        "metrics": {
            "train_accuracy": round(tr_acc, 4),
            "train_log_loss": round(tr_loss, 4),
            "holdout_accuracy": round(te_acc, 4),
            "holdout_balanced_accuracy": round(te_bal_acc, 4),
            "holdout_macro_f1": round(te_f1, 4),
            "holdout_log_loss": round(te_loss, 4),
            "holdout_daily_ic_mean": round(daily_ic_mean, 4),
            "holdout_selective_accuracy_tau_0_40": round(acc_cond, 4),
            "holdout_selective_coverage": round(coverage, 4),
        },
        "feature_importances": sorted_importances,
    }

    artifact = ModelArtifact(model=clf, metadata=metadata, feature_names=FEATURE_NAMES)
    artifact.save(ARTIFACTS_DIR)
    logger.info("Model export completed successfully.")
    return artifact


if __name__ == "__main__":
    train_and_export_production_model()
