"""Automated Test: Inference Determinism, Probability Normalization, and Threshold Behavior."""
import numpy as np
import pytest

from InvestOPak_Fusion_v1.production.config import ARTIFACTS_DIR, CONFIDENCE_THRESHOLD, FEATURE_NAMES
from InvestOPak_Fusion_v1.production.model_artifact import ModelArtifact
from InvestOPak_Fusion_v1.production.service import InferenceService


def test_model_artifact_loading_and_metadata():
    """Verify production model loads and metadata is valid."""
    artifact = ModelArtifact.load(ARTIFACTS_DIR)
    assert artifact.model is not None
    assert artifact.metadata["version"] == "v1.0.0-tech-ref"
    assert artifact.metadata["n_features"] == len(FEATURE_NAMES)
    assert "model_sha256" in artifact.metadata


def test_probability_sums_and_determinism():
    """Verify that predictions are strictly deterministic and probabilities sum to 1.0."""
    artifact = ModelArtifact.load(ARTIFACTS_DIR)
    np.random.seed(123)
    X = np.random.randn(50, len(FEATURE_NAMES))

    p1 = artifact.predict_proba(X)
    p2 = artifact.predict_proba(X)

    # Determinism
    np.testing.assert_array_equal(p1, p2)

    # Shape
    assert p1.shape == (50, 3)

    # Probabilities in [0, 1]
    assert np.all(p1 >= 0.0)
    assert np.all(p1 <= 1.0)

    # Row sums equal 1.0 within 1e-6
    row_sums = p1.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)


def test_confidence_threshold_abstention_behavior():
    """Verify service correctly applies selective confidence thresholding (tau=0.40)."""
    service = InferenceService.get_instance()
    
    # 1. High confidence synthetic input
    features_high = {f: 0.0 for f in FEATURE_NAMES}
    res_high = service.predict(features=features_high)
    assert res_high["status"] == "SUCCESS"
    assert "meets_confidence_threshold" in res_high
    assert "abstention_recommended" in res_high
    assert res_high["confidence_threshold"] == CONFIDENCE_THRESHOLD

    # Verify probability normalization
    probs = res_high["probabilities"]
    total_p = probs["bearish"] + probs["sideways"] + probs["bullish"]
    assert abs(total_p - 1.0) < 1e-4

    # Verify abstention flag matches threshold comparison
    max_c = res_high["maximum_class_confidence"]
    if max_c >= CONFIDENCE_THRESHOLD:
        assert res_high["meets_confidence_threshold"] is True
        assert res_high["abstention_recommended"] is False
    else:
        assert res_high["meets_confidence_threshold"] is False
        assert res_high["abstention_recommended"] is True
