"""Export and serialize the Final All-Three Combined Multimodal Model into .joblib and .pkl artifacts."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

# Ensure module directory is in sys.path for direct imports
_MODULE_DIR = Path(__file__).resolve().parent
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))

import joblib
import numpy as np
import pandas as pd

import config as cfg
from data_loader import load_and_audit_multimodal_data
from models import apply_temperature, fit_temperature_scaler, get_multimodal_classifier
from purged_walk_forward import StrictTrainPreprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("export_model")


def export_final_production_model():
    models_dir = cfg.ARTIFACTS_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading master multimodal panel...")
    eligible_df, _ = load_and_audit_multimodal_data()

    feature_cols = cfg.ALL_THREE_FEATURES  # 112 features
    logger.info("Total features in combined model: %d", len(feature_cols))

    # Split for calibration: train on all history up to 2024, calibrate on 2024/2025, final fit
    df_sorted = eligible_df.sort_values("trading_date").reset_index(drop=True)
    val_cutoff = int(len(df_sorted) * 0.85)
    train_df = df_sorted.iloc[:val_cutoff].copy()
    val_df = df_sorted.iloc[val_cutoff:].copy()

    # Preprocessor
    logger.info("Fitting strict preprocessor...")
    preprocessor = StrictTrainPreprocessor(feature_cols)
    X_train = preprocessor.fit_transform(train_df)
    X_val = preprocessor.transform(val_df)
    y_train = train_df["target_cls_20d"].astype(int).to_numpy()
    y_val = val_df["target_cls_20d"].astype(int).to_numpy()

    # Train model
    logger.info("Fitting multimodal HistGradientBoosting classifier...")
    clf = get_multimodal_classifier(seed=cfg.RANDOM_SEED)
    clf.fit(X_train, y_train)

    # Fit calibration temperature
    val_raw_probs = clf.predict_proba(X_val)
    optimal_temp = fit_temperature_scaler(val_raw_probs, y_val)
    logger.info("Optimal Platt temperature scaling parameter: T = %.2f", optimal_temp)

    # Package production bundle
    model_bundle = {
        "model_name": "INVESTOPAK_All_Three_Combined_Multimodal_Classifier",
        "version": "1.0.0",
        "classes": {0: "Bearish (<-3%)", 1: "Sideways ([-3%, +3%])", 2: "Bullish (>+3%)"},
        "horizon_sessions": 20,
        "feature_count": len(feature_cols),
        "feature_names": feature_cols,
        "classifier": clf,
        "preprocessor": preprocessor,
        "calibration_temperature": optimal_temp,
        "approach_a_conviction_threshold": 0.50,
        "expected_high_conviction_accuracy": 0.5091,
    }

    joblib_path = models_dir / "investopak_multimodal_model.joblib"
    pkl_path = models_dir / "investopak_multimodal_model.pkl"

    import pickle
    logger.info("Saving production model to %s...", joblib_path)
    joblib.dump(model_bundle, joblib_path)

    logger.info("Saving production model to %s...", pkl_path)
    with open(pkl_path, "wb") as f_pkl:
        pickle.dump(model_bundle, f_pkl, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info("Model files created successfully!")
    logger.info("Joblib size: %.2f MB", joblib_path.stat().st_size / (1024 * 1024))
    logger.info("PKL size: %.2f MB", pkl_path.stat().st_size / (1024 * 1024))


if __name__ == "__main__":
    export_final_production_model()
