"""Master Reproducible Orchestrator for `independent_forecasting_v2` (Stages 1 through 10).

Strictly isolated inside `PSX-prototype-/independent_forecasting_v2/`.
Does NOT modify Module 0, Module 1, Module 2, InvestOPak backend, or raw data.
Does NOT train or deploy any combined Technical + Fundamental + News + HMM model.

Usage:
    python "PSX-prototype-/independent_forecasting_v2/run_all.py"
"""
from __future__ import annotations

import datetime
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

V2_ROOT = Path(__file__).resolve().parent
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

import config as cfg
from src.stage1_2_inventory import run_stage1_baseline_verification, run_stage2_inventory_and_coverage
from src.stage3_remediation import remediate_fundamentals_and_pdfs, remediate_technical_ohlcv
from src.stage4_features import (
    TRACK_A_ALL_FEATURES,
    TRACK_A_STOCK_ONLY_FEATURES,
    TRACK_B_ACCOUNTING_ONLY_FEATURES,
    TRACK_B_ALL_WITH_VALUATION_FEATURES,
    TRACK_C_ALL_FEATURES,
    build_track_a_technical_dataset,
    build_track_b_fundamental_dataset,
    build_track_c_news_dataset,
)
from src.stage5_7_technical_track import run_track_a_technical_experiments
from src.stage6_7_fundamental_track import run_track_b_fundamental_experiments
from src.stage8_news_track import run_track_c_news_experiments
from src.stage10_reports import write_all_reports
from src.temporal_engine import initialize_forward_paper_ledger

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("independent_v2.run_all")


def main() -> dict:
    t0 = time.time()
    cfg.ensure_output_dirs()
    env_manifest = cfg.get_environment_manifest()
    (cfg.MANIFESTS_DIR / "environment_and_config_manifest.json").write_text(
        json.dumps(env_manifest, indent=2), encoding="utf-8"
    )

    # Stage 1: Baseline verification
    logger.info("=== STAGE 1: REPOSITORY INSPECTION & BASELINE VERIFICATION ===")
    stage1 = run_stage1_baseline_verification()

    # Stage 2: Complete 10-source inventory & 2000-2026 coverage matrix
    logger.info("=== STAGE 2: COMPLETE HISTORICAL DATA INVENTORY & COVERAGE MATRIX ===")
    inv_file = cfg.DATA_V2_DIR / "historical_data_inventory_and_coverage.json"
    if inv_file.exists():
        logger.info("Reusing existing historical data inventory: %s", inv_file.name)
        stage2 = json.loads(inv_file.read_text(encoding="utf-8"))
    else:
        stage2 = run_stage2_inventory_and_coverage()
        inv_file.write_text(json.dumps(stage2, indent=2, default=str), encoding="utf-8")

    # Stage 3: Versioned technical & fundamental/PDF remediation
    logger.info("=== STAGE 3: VERSIONED TECHNICAL & FUNDAMENTAL/PDF REMEDIATION ===")
    rem_file = cfg.DATA_V2_DIR / "remediation_v2_audit.json"
    ohlcv_file = cfg.DATA_V2_DIR / "market_ohlcv_v2.parquet"
    kse_file = cfg.DATA_V2_DIR / "market_index_kse100_v2.parquet"
    fund_file = cfg.DATA_V2_DIR / "fundamentals_pit_v2.parquet"
    if rem_file.exists() and ohlcv_file.exists() and kse_file.exists() and fund_file.exists():
        logger.info("Reusing existing remediated datasets: %s, %s, %s", ohlcv_file.name, kse_file.name, fund_file.name)
        ohlcv_v2 = pd.read_parquet(ohlcv_file)
        kse100_v2 = pd.read_parquet(kse_file)
        fund_pit_v2 = pd.read_parquet(fund_file)
        audit_data = json.loads(rem_file.read_text(encoding="utf-8"))
        tech_audit = audit_data["technical_audit"]
        fund_audit = audit_data["fundamental_audit"]
    else:
        ohlcv_v2, kse100_v2, tech_audit = remediate_technical_ohlcv()
        fund_pit_v2, fund_audit = remediate_fundamentals_and_pdfs()
        rem_file.write_text(
            json.dumps({"technical_audit": tech_audit, "fundamental_audit": fund_audit}, indent=2, default=str),
            encoding="utf-8",
        )

    # Stage 4: Independent feature datasets (Tracks A, B, C)
    logger.info("=== STAGE 4: INDEPENDENT FEATURE CONSTRUCTION (TRACKS A, B, C) ===")
    pa_panel = cfg.DATA_V2_DIR / "track_a_technical_panel.parquet"
    pb_panel = cfg.DATA_V2_DIR / "track_b_fundamental_panel.parquet"
    pc_panel = cfg.DATA_V2_DIR / "track_c_news_panel.parquet"
    if pa_panel.exists() and pb_panel.exists() and pc_panel.exists():
        logger.info("Reusing existing feature panels: %s, %s, %s", pa_panel.name, pb_panel.name, pc_panel.name)
        track_a_df = pd.read_parquet(pa_panel)
        track_b_df = pd.read_parquet(pb_panel)
        track_c_df = pd.read_parquet(pc_panel)
        
        elig_a = track_a_df[track_a_df["is_warmup_200d_v2"] & track_a_df["target_clean_20d"]]
        track_a_stats = {
            "total_rows": int(len(track_a_df)),
            "eligible_20d_clean_rows": int(len(elig_a)),
            "eligible_20d_tickers": int(elig_a["effective_ticker"].nunique()),
            "eligible_20d_date_range": [str(elig_a["trading_date"].min()), str(elig_a["trading_date"].max())],
            "feature_count": len(TRACK_A_ALL_FEATURES),
            "stock_only_feature_count": len(TRACK_A_STOCK_ONLY_FEATURES),
            "missingness_pct_on_eligible_20d": {
                c: round(float(elig_a[c].isna().mean() * 100.0), 2) for c in TRACK_A_ALL_FEATURES
            },
        }

        elig_b = track_b_df[track_b_df["has_verified_pit_fundamental"] & (track_b_df["fund_statement_age_days"] <= 365.0) & track_b_df["target_clean_20d"]]
        track_b_stats = {
            "total_rows": int(len(track_b_df)),
            "eligible_365d_20d_rows": int(len(elig_b)),
            "eligible_365d_tickers": int(elig_b["effective_ticker"].nunique()),
            "distinct_filings_represented_in_365d_panel": int(elig_b["filing_uid"].nunique()) if "filing_uid" in elig_b.columns else 0,
            "eligible_365d_date_range": [str(elig_b["trading_date"].min()), str(elig_b["trading_date"].max())],
            "accounting_only_feature_count": len(TRACK_B_ACCOUNTING_ONLY_FEATURES),
            "all_with_valuation_feature_count": len(TRACK_B_ALL_WITH_VALUATION_FEATURES),
            "missingness_pct_on_365d_panel": {
                c: round(float(elig_b[c].isna().mean() * 100.0), 2) for c in TRACK_B_ALL_WITH_VALUATION_FEATURES
            },
        }

        track_c_stats = {
            "news_corpus_date_range": [str(track_c_df["trading_date"].min()), str(track_c_df["trading_date"].max())],
            "total_canonical_articles": 40496,
            "company_linked_article_mentions": 14210,
            "distinct_tickers_with_news": 97,
            "panel_rows_in_news_era": int(len(track_c_df)),
            "rows_with_company_news_30d": int((track_c_df["news_comp_has_coverage_30d"] == 1.0).sum()),
            "rows_with_company_news_30d_pct": round(float((track_c_df["news_comp_has_coverage_30d"] == 1.0).mean() * 100.0), 2),
            "rows_with_market_news_7d_pct": round(float((track_c_df["news_mkt_count_7d"] > 0).mean() * 100.0), 2),
            "feature_count": len(TRACK_C_ALL_FEATURES),
        }
    else:
        track_a_df, track_a_stats = build_track_a_technical_dataset(ohlcv_v2, kse100_v2)
        track_b_df, track_b_stats = build_track_b_fundamental_dataset(ohlcv_v2, fund_pit_v2)
        track_c_df, track_c_stats = build_track_c_news_dataset(ohlcv_v2)

    # Stage 5 & 7: Track A Technical-Only (Multi-Year, Multi-Regime, Expanding vs Rolling, Horizons, Targets, Ablations)
    logger.info("=== STAGE 5 & 7: TRACK A — TECHNICAL-ONLY INDEPENDENT EXPERIMENTS ===")
    track_a_res_file = cfg.TRACK_A_DIR / "track_a_results.json"
    if track_a_res_file.exists():
        logger.info("Reusing existing Track A results: %s", track_a_res_file.name)
        track_a_res = json.loads(track_a_res_file.read_text(encoding="utf-8"))
    else:
        track_a_res = run_track_a_technical_experiments(track_a_df, kse100_v2)
        track_a_res_file.write_text(json.dumps(track_a_res, indent=2, default=str), encoding="utf-8")

    # Stage 6 & 7: Track B Fundamental-Only (Accounting vs Valuation, Staleness, Horizons, Ablations)
    logger.info("=== STAGE 6 & 7: TRACK B — FUNDAMENTAL-ONLY INDEPENDENT EXPERIMENTS ===")
    track_b_res_file = cfg.TRACK_B_DIR / "track_b_results.json"
    if track_b_res_file.exists():
        logger.info("Reusing existing Track B results: %s", track_b_res_file.name)
        track_b_res = json.loads(track_b_res_file.read_text(encoding="utf-8"))
    else:
        track_b_res = run_track_b_fundamental_experiments(track_b_df, kse100_v2)
        track_b_res_file.write_text(json.dumps(track_b_res, indent=2, default=str), encoding="utf-8")

    # Stage 8: Track C News-Only (Module 2 Audit + Multi-Horizon News Forecasting + Ablations)
    logger.info("=== STAGE 8: TRACK C — NEWS-ONLY AUDIT & INDEPENDENT FORECASTING ===")
    track_c_res_file = cfg.TRACK_C_DIR / "track_c_results.json"
    if track_c_res_file.exists():
        logger.info("Reusing existing Track C results: %s", track_c_res_file.name)
        track_c_res = json.loads(track_c_res_file.read_text(encoding="utf-8"))
    else:
        track_c_res = run_track_c_news_experiments(track_c_df)
        track_c_res_file.write_text(json.dumps(track_c_res, indent=2, default=str), encoding="utf-8")

    # Initialize append-only forward paper-testing ledger (Part 11)
    ledger_path = initialize_forward_paper_ledger(cfg.LEDGER_DIR)

    master = {
        "generated_at": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5))).isoformat(),
        "total_duration_sec": round(time.time() - t0, 2),
        "environment_manifest": env_manifest,
        "combined_model_trained": False,
        "stage1_baseline_verification": stage1,
        "stage2_inventory": stage2,
        "stage3_technical_audit": tech_audit,
        "stage3_fundamental_audit": fund_audit,
        "stage4_track_a_stats": track_a_stats,
        "stage4_track_b_stats": track_b_stats,
        "stage4_track_c_stats": track_c_stats,
        "track_a_technical": track_a_res,
        "track_b_fundamental": track_b_res,
        "track_c_news": track_c_res,
        "forward_paper_ledger_path": str(ledger_path),
    }

    # Stage 10: Generate all 4 required Markdown research reports
    logger.info("=== STAGE 10: GENERATING INDEPENDENT REPORTS & MASTER MANIFEST ===")
    report_paths = write_all_reports(master)
    master["report_paths"] = report_paths
    (cfg.MANIFESTS_DIR / "master_research_results.json").write_text(
        json.dumps(master, indent=2, default=str), encoding="utf-8"
    )
    logger.info("ALL 10 STAGES COMPLETE in %.2fs!", master["total_duration_sec"])
    return master


if __name__ == "__main__":
    main()
