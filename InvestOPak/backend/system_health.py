"""InvestOPak Cross-Machine Portability & System Health Subsystem
=============================================================
Provides a comprehensive diagnostic endpoint (/api/system/health)
reporting database connectivity, datasets, model checkpoints,
feature schemas, preprocessors, and forecasting API availability.
"""
from __future__ import annotations

import hashlib
import logging
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Response

logger = logging.getLogger("investopak.system_health")

system_health_router = APIRouter(prefix="/api/system", tags=["System Health & Diagnostics"])

# Dynamic path resolution
_THIS_FILE = Path(__file__).resolve()
_BACKEND_DIR = _THIS_FILE.parent
_INVESTOPAK_DIR = _BACKEND_DIR.parent
_REPO_DIR = _INVESTOPAK_DIR.parent
_PARENT_ROOT = _REPO_DIR.parent

REPO_ROOT = _REPO_DIR if (_REPO_DIR / "investopak_fusion_research").exists() else _PARENT_ROOT
MODELS_DIR = (_BACKEND_DIR / "models") if (_BACKEND_DIR / "models" / "candidate_5d_tn.joblib").exists() else (_REPO_DIR / "investopak_fusion_research" / "models" if (_REPO_DIR / "investopak_fusion_research" / "models").exists() else (_PARENT_ROOT / "investopak_fusion_research" / "models"))
DATA_V2_DIR = (_BACKEND_DIR / "data") if (_BACKEND_DIR / "data" / "track_a_technical_panel.parquet").exists() else (_REPO_DIR / "independent_forecasting_v2" / "data_v2" if (_REPO_DIR / "independent_forecasting_v2" / "data_v2").exists() else (_PARENT_ROOT / "PSX-prototype-" / "independent_forecasting_v2" / "data_v2"))
PROD_MODEL_PATH = _BACKEND_DIR / "models" / "investopak_production_models.pkl"


def _compute_sha256(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def get_system_diagnostic_report(router_status: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute complete end-to-end diagnostic checks across all subsystems."""
    start_time = time.time()
    errors: List[str] = []
    warnings: List[str] = []

    # 1. Environment & Paths
    env_info = {
        "os": platform.system(),
        "os_release": platform.release(),
        "python_version": sys.version.split()[0],
        "machine_node": platform.node(),
        "repo_root": str(REPO_ROOT),
        "backend_dir": str(_BACKEND_DIR),
        "models_dir": str(MODELS_DIR),
        "data_v2_dir": str(DATA_V2_DIR),
        "sys_path_entries_count": len(sys.path),
    }

    # 2. Database & Fundamentals Connectivity
    db_info: Dict[str, Any] = {
        "engine": "unknown",
        "connected": False,
        "statements_count": 0,
        "stocks_count": 0,
        "mode": "standalone",
    }
    try:
        from backend.db.database import engine
        from sqlalchemy import text
        with engine.connect() as conn:
            cnt = conn.execute(text("SELECT COUNT(*) FROM market.financial_statements")).scalar()
            stk_cnt = conn.execute(text("SELECT COUNT(DISTINCT stock_id) FROM market.financial_statements")).scalar()
            db_info["engine"] = "postgresql"
            db_info["connected"] = True
            db_info["statements_count"] = int(cnt or 0)
            db_info["stocks_count"] = int(stk_cnt or 0)
            db_info["mode"] = "postgresql_live"
    except Exception as exc:
        db_info["connected"] = False
        db_info["engine"] = "local_parquet_fallback"
        db_info["mode"] = "local_parquet_pit_fallback"
        db_info["db_error"] = str(exc)
        # Check parquet fallback availability
        try:
            from backend.db.seed_all_fundamentals import build_unified_fundamentals_panel
            panel = build_unified_fundamentals_panel()
            db_info["statements_count"] = len(panel)
            db_info["stocks_count"] = int(panel["symbol"].nunique()) if not panel.empty else 0
            db_info["fallback_operational"] = True
        except Exception as p_exc:
            warnings.append(f"PostgreSQL unavailable and local parquet fallback notice: {p_exc}")

    # 3. Datasets
    stocks_dir = _BACKEND_DIR / "data" / "stocks"
    stock_csv_count = len(list(stocks_dir.glob("*.csv"))) if stocks_dir.exists() else 0
    
    clean_stmts_parquet = _BACKEND_DIR / "data" / "fundamentals_statements_cleaned.parquet"
    if not clean_stmts_parquet.exists():
        clean_stmts_parquet = _REPO_DIR / "module 0 data preparation and quality" / "artifacts" / "cleaned" / "v1.0.1" / "fundamentals_statements_cleaned.parquet"
    if not clean_stmts_parquet.exists():
        clean_stmts_parquet = _PARENT_ROOT / "PSX-prototype-" / "module 0 data preparation and quality" / "artifacts" / "cleaned" / "v1.0.1" / "fundamentals_statements_cleaned.parquet"

    news_corpus_parquet = _BACKEND_DIR / "data" / "master_news_corpus.parquet"
    if not news_corpus_parquet.exists():
        news_corpus_parquet = _INVESTOPAK_DIR / "news data" / "processed" / "master_news_corpus.parquet"
    if not news_corpus_parquet.exists():
        news_corpus_parquet = _PARENT_ROOT / "PSX-prototype-" / "InvestOPak" / "news data" / "processed" / "master_news_corpus.parquet"

    data_info = {
        "eod_stocks_csv_count": stock_csv_count,
        "eod_stocks_directory_exists": stocks_dir.exists(),
        "clean_statements_parquet_exists": clean_stmts_parquet.exists(),
        "clean_statements_parquet_path": str(clean_stmts_parquet) if clean_stmts_parquet.exists() else None,
        "master_news_corpus_exists": news_corpus_parquet.exists(),
        "data_v2_panel_exists": (DATA_V2_DIR / "track_a_technical_panel.parquet").exists(),
    }
    if stock_csv_count < 100:
        warnings.append(f"Low stock CSV count ({stock_csv_count}) in {stocks_dir}")

    # 4. Model Checkpoints & Preprocessors
    models_info: Dict[str, Any] = {}
    candidate_checkpoints = {
        "candidate_5d_tn": MODELS_DIR / "candidate_5d_tn.joblib",
        "candidate_10d_tnh": MODELS_DIR / "candidate_10d_tnh.joblib",
        "candidate_20d_tfn": MODELS_DIR / "candidate_20d_tfn.joblib",
    }
    for m_name, m_path in candidate_checkpoints.items():
        exists = m_path.exists()
        size_bytes = m_path.stat().st_size if exists else 0
        sha = _compute_sha256(m_path) if exists else None
        models_info[m_name] = {
            "path": str(m_path),
            "exists": exists,
            "size_bytes": size_bytes,
            "sha256": sha,
        }
        if not exists:
            errors.append(f"Required candidate model checkpoint missing: {m_path.name}")

    # Production baseline model
    prod_exists = PROD_MODEL_PATH.exists()
    prod_sha = _compute_sha256(PROD_MODEL_PATH) if prod_exists else None
    models_info["investopak_production_baseline"] = {
        "path": str(PROD_MODEL_PATH),
        "exists": prod_exists,
        "size_bytes": PROD_MODEL_PATH.stat().st_size if prod_exists else 0,
        "sha256": prod_sha,
        "verified_hash": (prod_sha == "703a64b1b31f923a045e60f604be0e26c4080321b9f1ac3f609e5426609ddb7c") if prod_sha else False
    }

    # Verify StrictTrainPreprocessor import
    try:
        from .preprocessor import StrictTrainPreprocessor
        models_info["preprocessor_importable"] = True
    except Exception:
        try:
            from investopak_fusion_research.preprocessor import StrictTrainPreprocessor
            models_info["preprocessor_importable"] = True
        except Exception as prep_exc:
            models_info["preprocessor_importable"] = False
            models_info["preprocessor_error"] = str(prep_exc)
            errors.append(f"StrictTrainPreprocessor could not be imported: {prep_exc}")

    # 5. Forecasting Router Status
    api_info = {
        "candidate_router": router_status.get("candidate_router", {"mounted": True}) if router_status else {"mounted": True},
        "production_router": router_status.get("production_router", {"mounted": True}) if router_status else {"mounted": True},
        "active_forecasting_routes": [
            "/api/v2/forecasting-lab/tickers",
            "/api/v2/forecasting-lab/analysis",
            "/api/v2/forecasting-lab/research-metrics",
            "/api/v2/forecasting-lab/assessment",
            "/api/v2/forecasting-lab/assessments",
            "/api/v2/forecasting-lab/export-pdf/{ticker}",
        ],
    }

    # Overall Verdict
    elapsed_ms = round((time.time() - start_time) * 1000, 2)
    overall_status = "HEALTHY"
    if errors:
        overall_status = "CRITICAL"
    elif db_info["mode"] == "local_parquet_pit_fallback" or warnings:
        overall_status = "DEGRADED"

    return {
        "status": overall_status,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "latency_ms": elapsed_ms,
        "errors": errors,
        "warnings": warnings,
        "environment": env_info,
        "database": db_info,
        "datasets": data_info,
        "models": models_info,
        "forecasting_apis": api_info,
    }


@system_health_router.get("/health")
@system_health_router.get("/portability-health")
def system_health_endpoint() -> Dict[str, Any]:
    """Return complete portability and deployment health assessment."""
    from backend.main import ROUTER_STARTUP_STATUS  # dynamically read latest startup status
    return get_system_diagnostic_report(ROUTER_STARTUP_STATUS)
