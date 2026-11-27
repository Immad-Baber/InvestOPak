"""Model Artifact Manager for InvestOPak Technical Reference Model.

Handles model serialization, checksum verification, metadata encapsulation,
and deterministic probability inference.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import xgboost as xgb

from .config import (
    CLASS_MAPPING,
    FEATURE_NAMES,
    MODEL_NAME,
    MODEL_VERSION,
    PREDICTION_HORIZON_SESSIONS,
    TARGET_NAME,
    TRAINING_CUTOFF_DATE,
)

logger = logging.getLogger("production.artifact")


def compute_file_sha256(filepath: Path) -> str:
    """Compute SHA256 checksum of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


class ModelArtifact:
    """Encapsulates the trained production model and its provenance metadata."""

    def __init__(
        self,
        model: xgb.XGBClassifier,
        metadata: Dict[str, Any],
        feature_names: List[str] = FEATURE_NAMES,
    ):
        self.model = model
        self.metadata = metadata
        self.feature_names = feature_names

    @classmethod
    def load(cls, artifact_dir: Path) -> "ModelArtifact":
        """Load versioned model checkpoint and verify integrity."""
        model_path = artifact_dir / "model.joblib"
        metadata_path = artifact_dir / "metadata.json"

        if not model_path.exists():
            raise FileNotFoundError(f"Production model checkpoint missing at {model_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Production model metadata missing at {metadata_path}")

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        # Verify checksum if present
        expected_sha = metadata.get("model_sha256")
        if expected_sha:
            actual_sha = compute_file_sha256(model_path)
            if actual_sha != expected_sha:
                raise ValueError(f"Checksum mismatch for {model_path}: expected {expected_sha}, got {actual_sha}")

        model = joblib.load(model_path)
        logger.info("Loaded production model %s (v%s) from %s", metadata.get("model_name"), metadata.get("version"), artifact_dir)
        return cls(model=model, metadata=metadata, feature_names=metadata.get("feature_schema", FEATURE_NAMES))

    def save(self, artifact_dir: Path) -> None:
        """Save model checkpoint, schema, and metadata with SHA256 integrity hash."""
        artifact_dir.mkdir(parents=True, exist_ok=True)
        model_path = artifact_dir / "model.joblib"
        metadata_path = artifact_dir / "metadata.json"

        # Save model
        joblib.dump(self.model, model_path, compress=3)

        # Compute checksum
        sha = compute_file_sha256(model_path)
        self.metadata["model_sha256"] = sha
        self.metadata["feature_schema"] = self.feature_names
        self.metadata["n_features"] = len(self.feature_names)

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

        logger.info("Saved production model checkpoint to %s (SHA256=%s...)", artifact_dir, sha[:12])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Generate strictly calibrated probabilities with shape (N, 3).
        
        Guarantees that row sums equal 1.0.
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != len(self.feature_names):
            raise ValueError(f"Input feature count mismatch: expected {len(self.feature_names)}, got {X.shape[1]}")

        raw_probs = self.model.predict_proba(X)
        # Normalize to strictly ensure sum=1.0 avoiding float precision artifacts
        row_sums = raw_probs.sum(axis=1, keepdims=True)
        norm_probs = np.divide(raw_probs, row_sums, out=np.ones_like(raw_probs) / 3.0, where=row_sums > 0)
        return norm_probs
