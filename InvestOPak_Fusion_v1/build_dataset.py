"""Build script for InvestOPak_Fusion_v1 Unified Dataset.

Executes:
1. End-to-end dataset generation from the 5 component streams.
2. Comprehensive data trust and leakage validation.
3. Artifact serialization to InvestOPak_Fusion_v1/artifacts/.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fusion.build")

# Auto-resolve repository paths
CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "InvestOPak_Fusion_v1" else CURRENT_DIR

# Ensure InvestOPak_Fusion_v1 is on pythonpath
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from InvestOPak_Fusion_v1.src.unify_dataset import build_unified_fusion_dataset
from InvestOPak_Fusion_v1.src.validation import validate_unified_dataset


def main():
    logger.info("Initializing InvestOPak_Fusion_v1 dataset construction...")
    logger.info("Repo root resolved to: %s", REPO_ROOT)

    artifacts_dir = CURRENT_DIR / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    out_parquet = artifacts_dir / "unified_features_2021_2026.parquet"
    out_manifest = artifacts_dir / "unified_feature_manifest.json"
    out_validation = artifacts_dir / "dataset_validation_report.json"

    # Step 1: Build dataset
    df, manifest = build_unified_fusion_dataset(
        repo_root=REPO_ROOT,
        output_parquet_path=out_parquet,
        output_manifest_path=out_manifest,
        start_year=2021,
    )

    # Step 2: Validate dataset
    logger.info("Running comprehensive data trust & leakage validation...")
    val_results = validate_unified_dataset(df, manifest)

    with open(out_validation, "w", encoding="utf-8") as f:
        json.dump(val_results, f, indent=2)

    logger.info("Validation status: %s", val_results["status"])
    if val_results["errors"]:
        logger.error("Validation errors encountered:")
        for err in val_results["errors"]:
            logger.error("  - %s", err)
        sys.exit(1)

    if val_results["warnings"]:
        logger.warning("Validation warnings noted:")
        for w in val_results["warnings"]:
            logger.warning("  - %s", w)

    logger.info("==================================================================")
    logger.info("   DATASET BUILD COMPLETE & VERIFIED                             ")
    logger.info("==================================================================")
    logger.info("Total Rows: %d", val_results["metrics"]["row_count"])
    logger.info("Unique Tickers: %d", val_results["metrics"]["ticker_count"])
    logger.info("Date Range: %s (%d sessions)", val_results["metrics"]["date_range"], val_results["metrics"]["date_count"])
    logger.info("Total Active Features: %d across 5 streams", manifest["feature_count"])
    logger.info("Target Distribution: %s", val_results["metrics"]["target_distribution"])
    logger.info("Verified PIT Fundamentals Coverage: %.2f%%", val_results["metrics"].get("has_verified_pit_fundamental_rate", 0) * 100)
    logger.info("News 7d Company Coverage: %.2f%%", val_results["metrics"].get("news_comp_has_coverage_7d_rate", 0) * 100)
    logger.info("News 30d Company Coverage: %.2f%%", val_results["metrics"].get("news_comp_has_coverage_30d_rate", 0) * 100)
    logger.info("Parquet: %s (%.2f MB)", out_parquet.name, out_parquet.stat().st_size / (1024 * 1024))
    logger.info("==================================================================")


if __name__ == "__main__":
    main()
