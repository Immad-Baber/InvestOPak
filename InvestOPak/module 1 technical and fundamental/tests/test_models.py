"""Unit tests for XGBoost Models & Model Registry (Module 1)."""
from __future__ import annotations

import unittest
import numpy as np
import pandas as pd
try:
    from ..models.classifier import XGBoostDirectionClassifier
    from ..models.model_registry import ModelBundle, ModelRegistry
    from ..models.regressor import XGBoostReturnRegressor
except (ImportError, ValueError):
    from models.classifier import XGBoostDirectionClassifier
    from models.model_registry import ModelBundle, ModelRegistry
    from models.regressor import XGBoostReturnRegressor


class TestModels(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n = 100
        self.feature_names = ["feat1", "feat2", "feat3"]
        self.X = pd.DataFrame(np.random.randn(n, 3), columns=self.feature_names)
        self.y_cls = pd.Series(np.random.choice([0, 1, 2], size=n))
        self.y_reg = pd.Series(np.random.randn(n) * 4.0)

    def test_classifier_fit_predict(self):
        """Verify classifier fits, predicts classes, and probabilities sum to 1.0."""
        clf = XGBoostDirectionClassifier()
        clf.fit(self.X, self.y_cls)

        preds = clf.predict(self.X)
        probs = clf.predict_proba(self.X)

        self.assertEqual(len(preds), len(self.X))
        self.assertEqual(probs.shape, (len(self.X), 3))
        # Probabilities row-sum must be 1.0
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)

    def test_regressor_fit_predict(self):
        """Verify regressor fits and outputs continuous float predictions."""
        reg = XGBoostReturnRegressor()
        reg.fit(self.X, self.y_reg)

        preds = reg.predict(self.X)
        self.assertEqual(len(preds), len(self.X))
        self.assertTrue(np.issubdtype(preds.dtype, np.floating))

    def test_model_bundle_registry(self):
        """Verify model bundle serialization and deserialization."""
        clf = XGBoostDirectionClassifier()
        clf.fit(self.X, self.y_cls)
        reg = XGBoostReturnRegressor()
        reg.fit(self.X, self.y_reg)

        bundle = ModelBundle(
            classifier=clf,
            regressor=reg,
            feature_names=self.feature_names,
            metadata={"test": "unit_test"}
        )

        registry = ModelRegistry()
        bundle_path = registry.save_bundle(bundle, "test_bundle")
        self.assertTrue(bundle_path.exists())

        loaded_bundle = registry.load_bundle("test_bundle")
        self.assertEqual(loaded_bundle.feature_names, self.feature_names)
        self.assertEqual(loaded_bundle.metadata["test"], "unit_test")

        # Predictions match loaded
        preds_orig = clf.predict(self.X)
        preds_loaded = loaded_bundle.classifier.predict(self.X)
        np.testing.assert_array_equal(preds_orig, preds_loaded)


if __name__ == "__main__":
    unittest.main()
