"""Model Registry & Artifact Persistence Manager for Module 1.

Saves and loads versioned Classifier + Regressor estimator pairs along with:
- Exact feature schema
- Train-only preprocessor parameters (sector mapping, medians, OOD bounds)
- Validation-fitted probability calibrator (temperature scaling)
- Validation-grounded confidence reliability table
- Complete experiment manifest (Section 14)
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_MODULE_DIR = Path(__file__).resolve().parent.parent
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))

from config import settings
from models.classifier import XGBoostDirectionClassifier
from models.regressor import XGBoostReturnRegressor

logger = logging.getLogger("investopak.module1.registry")


class ModelBundle:
    """Encapsulates a paired Classifier + Regressor, preprocessor, calibrator, and metadata."""

    def __init__(
        self,
        classifier: Any,
        regressor: XGBoostReturnRegressor,
        feature_names: List[str],
        metadata: Dict[str, Any],
        preprocessor: Optional[Any] = None,
        calibrator: Optional[Any] = None,
        confidence_table: Optional[Dict[str, Any]] = None,
    ):
        self.classifier = classifier
        self.regressor = regressor
        self.feature_names = list(feature_names)
        self.metadata = dict(metadata)
        self.preprocessor = preprocessor
        self.calibrator = calibrator
        self.confidence_table = confidence_table

    @property
    def version(self) -> str:
        return self.metadata.get("version", settings.MODEL_VERSION)


class ModelRegistry:
    """Manages serialization and versioning of trained estimator artifacts."""

    def __init__(self, artifacts_dir: Optional[Path] = None):
        self.artifacts_dir = artifacts_dir or settings.TRAINED_MODELS_DIR
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def save_bundle(
        self,
        bundle: ModelBundle,
        bundle_name: str,
        manifest_dir: Optional[Path] = None,
    ) -> Path:
        """Save a complete model bundle to a dedicated versioned subfolder."""
        bundle_dir = self.artifacts_dir / bundle_name
        bundle_dir.mkdir(parents=True, exist_ok=True)

        clf_filename = getattr(bundle.classifier, "artifact_filename", "classifier.json")
        clf_path = bundle_dir / clf_filename
        reg_path = bundle_dir / "regressor.json"
        meta_path = bundle_dir / "metadata.json"

        bundle.classifier.save(str(clf_path))
        alt_clf = bundle_dir / ("classifier.json" if clf_filename != "classifier.json" else "classifier.joblib")
        if alt_clf.exists():
            alt_clf.unlink()
        bundle.regressor.save(str(reg_path))

        meta = bundle.metadata.copy()
        meta["bundle_name"] = bundle_name
        meta["feature_names"] = bundle.feature_names
        meta["feature_count"] = len(bundle.feature_names)
        meta["classifier_path"] = str(clf_path.name)
        meta["regressor_path"] = str(reg_path.name)

        if bundle.preprocessor is not None and hasattr(bundle.preprocessor, "to_dict"):
            prep_path = bundle_dir / "preprocessor.json"
            with open(prep_path, "w", encoding="utf-8") as f:
                json.dump(bundle.preprocessor.to_dict(), f, indent=2, default=str)
            meta["preprocessor_path"] = prep_path.name

        if bundle.calibrator is not None and hasattr(bundle.calibrator, "to_dict"):
            cal_path = bundle_dir / "calibrator.json"
            with open(cal_path, "w", encoding="utf-8") as f:
                json.dump(bundle.calibrator.to_dict(), f, indent=2, default=str)
            meta["calibrator_path"] = cal_path.name

        if bundle.confidence_table is not None:
            conf_path = bundle_dir / "confidence_table.json"
            with open(conf_path, "w", encoding="utf-8") as f:
                json.dump(bundle.confidence_table, f, indent=2, default=str)
            meta["confidence_table_path"] = conf_path.name

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)

        if manifest_dir is not None:
            manifest_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = manifest_dir / f"{bundle_name}_manifest.json"
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, default=str)

        logger.info("Saved ModelBundle '%s' to %s", bundle_name, bundle_dir)
        return bundle_dir

    def load_bundle(self, bundle_name: str) -> ModelBundle:
        """Load a paired ModelBundle (and optional preprocessor/calibrator) from disk."""
        bundle_dir = self.artifacts_dir / bundle_name
        if not bundle_dir.exists():
            raise FileNotFoundError(f"Model bundle '{bundle_name}' not found at {bundle_dir}")

        meta_path = bundle_dir / "metadata.json"
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        clf_filename = meta.get("classifier_path", "classifier.json")
        clf_path = bundle_dir / clf_filename
        reg_path = bundle_dir / "regressor.json"

        features = meta["feature_names"]

        if clf_filename.endswith(".joblib"):
            import joblib

            clf = joblib.load(clf_path)
        else:
            clf = XGBoostDirectionClassifier()
            clf.load(str(clf_path), features)

        reg = XGBoostReturnRegressor()
        reg.load(str(reg_path), features)

        preprocessor = None
        prep_path = bundle_dir / "preprocessor.json"
        if prep_path.exists():
            from features.dataset_builder_v101 import TrainOnlyPreprocessor
            with open(prep_path, "r", encoding="utf-8") as f:
                preprocessor = TrainOnlyPreprocessor.from_dict(json.load(f))

        calibrator = None
        cal_path = bundle_dir / "calibrator.json"
        if cal_path.exists():
            from evaluation.metrics import TemperatureScalingCalibrator
            with open(cal_path, "r", encoding="utf-8") as f:
                calibrator = TemperatureScalingCalibrator.from_dict(json.load(f))

        confidence_table = None
        conf_path = bundle_dir / "confidence_table.json"
        if conf_path.exists():
            with open(conf_path, "r", encoding="utf-8") as f:
                confidence_table = json.load(f)

        return ModelBundle(
            classifier=clf,
            regressor=reg,
            feature_names=features,
            metadata=meta,
            preprocessor=preprocessor,
            calibrator=calibrator,
            confidence_table=confidence_table,
        )

    def list_bundles(self) -> List[Dict[str, Any]]:
        """List all available model bundles in artifacts."""
        bundles = []
        for p in sorted(self.artifacts_dir.glob("*/metadata.json")):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    bundles.append(
                        {
                            "name": p.parent.name,
                            "version": meta.get("version"),
                            "experiment": meta.get("experiment"),
                            "data_version": meta.get("data_version"),
                            "training_date": meta.get("training_date") or meta.get("created_at"),
                            "feature_count": meta.get("feature_count"),
                            "tickers_count": meta.get("company_universe_count")
                            or (len(meta.get("tickers", [])) if isinstance(meta.get("tickers"), list) else None),
                        }
                    )
            except Exception:
                pass
        return bundles
