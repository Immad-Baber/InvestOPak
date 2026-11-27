"""Production Training Pipeline for InvestOPak Module 1.

Builds the point-in-time combined feature dataset from the InvestOPak PostgreSQL database,
executes walk-forward purged splits, runs Experiments A, B, and C, generates SHAP explainability
artifacts, and registers production model bundles in artifacts/trained_models/.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
import pandas as pd

try:
    from ..config import settings
    from ..data_sources.database_connector import DatabaseConnector
    from ..evaluation.compare_models import compare_all_experiments
    from ..explainability.shap_explainer import ShapExplainerEngine
    from ..features.combined_dataset import CombinedDatasetBuilder
    from ..models.model_registry import ModelRegistry
except (ImportError, ValueError):
    from config import settings
    from data_sources.database_connector import DatabaseConnector
    from evaluation.compare_models import compare_all_experiments
    from explainability.shap_explainer import ShapExplainerEngine
    from features.combined_dataset import CombinedDatasetBuilder
    from models.model_registry import ModelRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("investopak.module1.train")


def train_production_pipeline(tickers: list[str] | None = None) -> dict:
    """Execute complete end-to-end training and comparison pipeline."""
    if tickers is None:
        tickers = settings.DEFAULT_TRAINING_UNIVERSE

    logger.info("Initializing Point-in-Time Dataset Builder for universe: %s", tickers)
    builder = CombinedDatasetBuilder()
    df, tech_cols, fund_cols, combined_cols = builder.build_universe_dataset(tickers)

    if df.empty:
        raise RuntimeError("Dataset building failed. No historical data found.")

    logger.info("Dataset built successfully: %d observations, %d combined features.", len(df), len(combined_cols))

    # Run side-by-side benchmark comparison of Exp A, B, and C
    comparison_results = compare_all_experiments(
        df=df,
        technical_features=tech_cols,
        fundamental_features=fund_cols,
        combined_features=combined_cols,
        output_dir=settings.METRICS_DIR
    )

    # Load trained combined bundle and generate global SHAP importance plots
    registry = ModelRegistry()
    combined_bundle = registry.load_bundle("combined_v1")

    logger.info("Generating global SHAP explainability plots...")
    explainer = ShapExplainerEngine(combined_bundle)
    sample_eval = df.tail(min(300, len(df)))
    plot_paths = explainer.generate_global_importance_plots(sample_eval, settings.PLOTS_DIR)

    logger.info("Training pipeline finished successfully.")
    logger.info("Artifacts saved:")
    logger.info("  - Trained Models: %s", settings.TRAINED_MODELS_DIR)
    logger.info("  - Metrics & Reports: %s", settings.METRICS_DIR)
    logger.info("  - Explainability Plots: %s", settings.PLOTS_DIR)

    return {
        "status": "success",
        "dataset_rows": len(df),
        "features_count": len(combined_cols),
        "comparison": comparison_results,
        "plots": plot_paths
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train InvestOPak Module 1 Models")
    parser.add_argument("--tickers", nargs="+", default=None, help="Tickers to include in training")
    args = parser.parse_args()

    train_production_pipeline(tickers=args.tickers)
