"""Production Inference Service for InvestOPak Decision-Support Endpoints.

Provides:
1. get_rankings(as_of_date, view): Daily stock rankings based on P(Bullish) - P(Bearish).
2. predict(ticker, features, candles): Directional probabilistic classification with selective confidence thresholding (tau=0.40).
"""
from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from .config import (
    ARTIFACTS_DIR,
    CLASS_MAPPING,
    CONFIDENCE_THRESHOLD,
    FEATURE_NAMES,
    MODEL_NAME,
    MODEL_VERSION,
    PREDICTION_HORIZON_SESSIONS,
    QUINTILE_CUTOFF,
    REPO_ROOT,
)
from .feature_pipeline import (
    FeatureValidationError,
    compute_production_features_from_panel,
    extract_features_for_single_ticker,
)
from .model_artifact import ModelArtifact

logger = logging.getLogger("production.service")


class InferenceService:
    """Production decision-support inference engine singleton."""

    _instance: Optional["InferenceService"] = None

    def __init__(self, artifact_dir: Optional[Path] = None):
        self.artifact_dir = artifact_dir or ARTIFACTS_DIR
        self.artifact = ModelArtifact.load(self.artifact_dir)
        self.df_cache: Optional[pd.DataFrame] = None
        self._load_cached_features()

    @classmethod
    def get_instance(cls, artifact_dir: Optional[Path] = None) -> "InferenceService":
        if cls._instance is None:
            cls._instance = cls(artifact_dir)
        return cls._instance

    def _load_cached_features(self) -> None:
        """Pre-load unified dataset features for high-performance ranking queries."""
        backend_data = Path(__file__).resolve().parent.parent / "data" / "unified_features_2021_2026.parquet"
        data_path = backend_data if backend_data.exists() else (REPO_ROOT / "InvestOPak_Fusion_v1" / "artifacts" / "unified_features_2021_2026.parquet")
        if data_path.exists():
            try:
                self.df_cache = pd.read_parquet(data_path)
                logger.info("InferenceService pre-loaded %d feature records.", len(self.df_cache))
            except Exception as e:
                logger.warning("Could not pre-load feature cache: %s", e)

    def get_rankings(
        self,
        as_of_date: Optional[str] = None,
        view: str = "all",  # "all", "top", "bottom"
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compute daily stock rankings using score = P(Bullish) - P(Bearish)."""
        if self.df_cache is None:
            raise RuntimeError("Underlying stock panel data not available for rankings.")

        # Determine target date (select most recent date with full cross-sectional universe)
        counts_per_date = self.df_cache.groupby("trading_date").size()
        valid_dates = counts_per_date[counts_per_date >= 10].index.tolist()
        if as_of_date is not None and as_of_date in counts_per_date.index:
            target_date = as_of_date
        else:
            target_date = valid_dates[-1] if valid_dates else sorted(self.df_cache["trading_date"].unique())[-1]

        date_df = self.df_cache[self.df_cache["trading_date"] == target_date].copy().reset_index(drop=True)
        if len(date_df) == 0:
            return {
                "status": "NO_DATA",
                "as_of_date": target_date,
                "model_version": MODEL_VERSION,
                "rankings": [],
            }

        # Extract features and predict probabilities
        X = date_df[FEATURE_NAMES].fillna(0.0).values
        probs = self.artifact.predict_proba(X)  # shape (N, 3)

        p_bear = probs[:, 0]
        p_side = probs[:, 1]
        p_bull = probs[:, 2]
        scores = p_bull - p_bear

        date_df["score"] = scores
        date_df["p_bearish"] = p_bear
        date_df["p_sideways"] = p_side
        date_df["p_bullish"] = p_bull

        # Sort descending by ranking score
        ranked_df = date_df.sort_values("score", ascending=False).reset_index(drop=True)
        N = len(ranked_df)
        q_size = max(1, int(np.ceil(N * QUINTILE_CUTOFF)))

        # Assign quintiles (5 = Top Quintile, 1 = Bottom Quintile)
        ranked_df["quintile"] = 3
        if N >= 5:
            ranked_df.iloc[:q_size, ranked_df.columns.get_loc("quintile")] = 5
            ranked_df.iloc[N - q_size:, ranked_df.columns.get_loc("quintile")] = 1
        else:
            ranked_df.iloc[:1, ranked_df.columns.get_loc("quintile")] = 5

        # Filter by requested view
        if view == "top":
            filtered_df = ranked_df[ranked_df["quintile"] == 5].copy()
        elif view == "bottom":
            filtered_df = ranked_df[ranked_df["quintile"] == 1].copy()
        else:
            filtered_df = ranked_df.copy()

        if limit is not None and limit > 0:
            filtered_df = filtered_df.head(limit)

        records = []
        rec_counts = {"Buy": 0, "Hold": 0, "Avoid": 0}
        for idx, row in filtered_df.iterrows():
            # Check missingness status
            missing_indicators = []
            for feat in FEATURE_NAMES:
                val = row[feat]
                if pd.isna(val) or val == 0.0:
                    missing_indicators.append(feat)

            has_missing = len(missing_indicators) > 3
            score_val = float(row["score"])
            cls_label = "Bullish" if score_val > 0.05 else ("Bearish" if score_val < -0.05 else "Sideways")
            recommendation = "Buy" if cls_label == "Bullish" else ("Avoid" if cls_label == "Bearish" else "Hold")
            rec_counts[recommendation] += 1

            records.append({
                "rank": int(idx + 1),
                "ticker": str(row["effective_ticker"]),
                "ranking_score": round(score_val, 4),
                "quintile": int(row["quintile"]),
                "classification_label": cls_label,
                "recommendation": recommendation,
                "probability_distribution": {
                    "bearish": round(float(row["p_bearish"]), 4),
                    "sideways": round(float(row["p_sideways"]), 4),
                    "bullish": round(float(row["p_bullish"]), 4),
                },
                "data_as_of_date": str(target_date),
                "missing_data_status": "PARTIAL_IMPUTATION" if has_missing else "COMPLETE",
                "missing_features": missing_indicators if has_missing else [],
            })

        return {
            "status": "SUCCESS",
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "prediction_horizon_sessions": PREDICTION_HORIZON_SESSIONS,
            "as_of_date": str(target_date),
            "view": view,
            "total_universe_count": N,
            "returned_count": len(records),
            "recommendation_counts": rec_counts,
            "top_quintile_threshold_score": round(float(ranked_df.iloc[q_size - 1]["score"]), 4) if N > 0 else 0.0,
            "bottom_quintile_threshold_score": round(float(ranked_df.iloc[N - q_size]["score"]), 4) if N > 0 else 0.0,
            "rankings": records,
        }

    def predict(
        self,
        ticker: Optional[str] = None,
        features: Optional[Dict[str, float]] = None,
        candles: Optional[List[Dict[str, Any]]] = None,
        as_of_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Perform directional prediction with confidence thresholding for a single stock."""
        feat_vector: Optional[np.ndarray] = None
        data_date = as_of_date or datetime.now().strftime("%Y-%m-%d")

        # Option A: Features dictionary directly supplied
        if features is not None:
            missing_feats = [f for f in FEATURE_NAMES if f not in features]
            feat_vals = [float(features.get(f, 0.0)) for f in FEATURE_NAMES]
            feat_vector = np.array(feat_vals).reshape(1, -1)
            missing_status = "SUPPLIED_FEATURES" if not missing_feats else f"MISSING_{len(missing_feats)}_FEATURES"

        # Option B: Historical candles supplied
        elif candles is not None and len(candles) >= 5:
            cdf = pd.DataFrame(candles)
            extracted = extract_features_for_single_ticker(cdf)
            latest_row = extracted.iloc[-1]
            data_date = str(latest_row["trading_date"])
            feat_vector = latest_row[FEATURE_NAMES].fillna(0.0).values.reshape(1, -1)
            missing_status = "CALCULATED_FROM_CANDLES"

        # Option C: Ticker lookup from cache
        elif ticker is not None and self.df_cache is not None:
            tk_df = self.df_cache[self.df_cache["effective_ticker"] == ticker.upper()].copy()
            if tk_df.empty:
                raise ValueError(f"Ticker '{ticker}' not found in cached stock universe.")
            
            if as_of_date:
                sub = tk_df[tk_df["trading_date"] == as_of_date]
                if sub.empty:
                    sub = tk_df.tail(1)
            else:
                sub = tk_df.tail(1)

            latest_row = sub.iloc[-1]
            data_date = str(latest_row["trading_date"])
            feat_vector = pd.to_numeric(latest_row[FEATURE_NAMES], errors="coerce").fillna(0.0).values.astype(float).reshape(1, -1)
            missing_status = "DATABASE_RECORD"

        else:
            raise ValueError("Must provide either 'ticker', 'features' dict, or 'candles' list.")

        # Execute Model Inference
        probs = self.artifact.predict_proba(feat_vector)[0]
        p_bear = float(probs[0])
        p_side = float(probs[1])
        p_bull = float(probs[2])

        pred_class_idx = int(np.argmax(probs))
        pred_class_label = CLASS_MAPPING[pred_class_idx]
        max_conf = float(probs[pred_class_idx])

        # Evaluate Confidence Threshold (tau = 0.40)
        meets_threshold = bool(max_conf >= CONFIDENCE_THRESHOLD)
        if meets_threshold:
            confidence_assessment = "HIGH_CONFIDENCE"
            abstention_recommended = False
            decision_support_message = (
                f"Model prediction {pred_class_label} clears institutional confidence threshold "
                f"({max_conf*100:.1f}% >= {CONFIDENCE_THRESHOLD*100:.1f}%)."
            )
        else:
            confidence_assessment = "LOW_CONFIDENCE_ABSTAIN"
            abstention_recommended = True
            decision_support_message = (
                f"Prediction confidence {max_conf*100:.1f}% is below the selective threshold "
                f"({CONFIDENCE_THRESHOLD*100:.1f}%). Abstention or cash preservation recommended."
            )

        ranking_score = float(p_bull - p_bear)

        return {
            "status": "SUCCESS",
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "ticker": ticker.upper() if ticker else "CUSTOM",
            "data_as_of_timestamp": data_date,
            "prediction_horizon_sessions": PREDICTION_HORIZON_SESSIONS,
            "probabilities": {
                "bearish": round(p_bear, 4),
                "sideways": round(p_side, 4),
                "bullish": round(p_bull, 4),
            },
            "predicted_class_index": pred_class_idx,
            "predicted_class_label": pred_class_label,
            "maximum_class_confidence": round(max_conf, 4),
            "ranking_score": round(ranking_score, 4),
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "meets_confidence_threshold": meets_threshold,
            "confidence_assessment": confidence_assessment,
            "abstention_recommended": abstention_recommended,
            "decision_support_message": decision_support_message,
            "feature_data_status": missing_status,
            "disclaimer": "This system provides decision support and risk assessment, not automated trade execution.",
        }
