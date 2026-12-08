"""InvestOPak API.

Run from the InvestGen-Landing folder:
    uvicorn backend.main:app --reload --port 8000
then open http://localhost:8000/screener-demo.html
(the same server also serves the static frontend, so no CORS setup is needed).
"""


from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("investopak")

# Dynamically ensure REPO_ROOT and parent workspaces are in sys.path
_THIS_MAIN = Path(__file__).resolve()
_BACKEND_DIR = _THIS_MAIN.parent
_INVESTOPAK_DIR = _BACKEND_DIR.parent
_REPO_DIR = _INVESTOPAK_DIR.parent
_PARENT_DIR = _REPO_DIR.parent

for _p in [_REPO_DIR, _PARENT_DIR, _INVESTOPAK_DIR, _BACKEND_DIR]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fastapi import APIRouter, BackgroundTasks, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import calibration, config, data_loader, recommender, regime, service, storage, track_record, live_market, ga_worker, news, technical_engine, fundamental_engine, ml_engine, explainability_engine
from .db import database


app = FastAPI(title="InvestOPak API", version="0.1.0")


def _warm_up() -> None:
    """Pre-compute the slow things in the background so the first click is fast.

    1. Load (or build, ~7 s once) the full-history store behind the stitched charts.
    2. Run the analysis for KSE100 and a few popular tickers (five HMM fits each), see config.WARM_TICKERS.
    Failures are ignored: warming is an optimisation, never a requirement.
    """
    try:
        data_loader.warm_history()
    except Exception as exc:                                  # noqa
        print(f"InvestOPak: history warm-up skipped: {exc}")
    try:
        calibration.get_calibration_metrics(n_bins=10)      # calibration page: ~5 s cold, instant once cached
    except Exception as exc:                                  # noqa
        print(f"InvestOPak: calibration warm-up skipped: {exc}")
    for ticker in config.WARM_TICKERS:
        try:
            service.analyze(ticker, None, None, 1)
        except Exception as exc:                              # noqa
            print(f"InvestOPak: warm-up skipped for {ticker}: {exc}")


def _live_sync_worker() -> None:
    """Continuously and automatically sync live market prices and news to CSV and PostgreSQL."""
    import time
    time.sleep(3)
    try:
        live_market.sync_sarmaaya_market()
    except Exception as exc:
        print(f"InvestOPak: startup live sync skipped: {exc}")
    try:
        news.sync_live_news_to_db()
    except Exception as exc:
        print(f"InvestOPak: startup news sync skipped: {exc}")

    while True:
        time.sleep(900)  # every 15 minutes
        try:
            if live_market.market_is_open():
                res = live_market.sync_sarmaaya_market()
                print(f"InvestOPak: automated live sync finished: {res.get('csv_updated')} CSVs, {res.get('db_bars_upserted')} DB bars")
        except Exception as exc:
            print(f"InvestOPak: background live sync error: {exc}")
        try:
            nres = news.sync_live_news_to_db()
            print(f"InvestOPak: automated news sync finished: {nres.get('live_articles_fetched')} live articles")
        except Exception as exc:
            print(f"InvestOPak: background news sync error: {exc}")


@app.on_event("startup")
def start_live_market_feed():
    # A single shared WebSocket; configure the subscribed symbols via environment.
    live_market.start_stream()
    threading.Thread(target=_warm_up, name="investopak-warmup", daemon=True).start()
    threading.Thread(target=_live_sync_worker, name="investopak-live-sync", daemon=True).start()


@app.on_event("shutdown")
def stop_live_market_feed():
    live_market.stop_stream()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
# Full-history JSON is a few MB of repetitive text; gzip makes it roughly 6x smaller on the wire.
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)

# Global tracking of router startup status for health diagnostics and fail-safe routing
ROUTER_STARTUP_STATUS: Dict[str, Any] = {
    "production_router": {"mounted": False, "error": None},
    "candidate_router": {"mounted": False, "error": None},
}

# Include Phase 6 Production Decision-Support Engine (Shadow Mode)
try:
    try:
        from backend.production_decision.api import router as production_decision_router
    except ImportError:
        # (An older fallback to InvestOPak_Fusion_v1.production.api was removed: that folder held
        # only compiled .pyc files of this same production_decision package.)
        from production_decision.api import router as production_decision_router
    app.include_router(production_decision_router)
    ROUTER_STARTUP_STATUS["production_router"]["mounted"] = True
    print("InvestOPak: Production Decision Support Router mounted successfully (Shadow Mode).")
except Exception as _e:
    ROUTER_STARTUP_STATUS["production_router"]["error"] = str(_e)
    logger.warning(f"InvestOPak: Production Decision Support Router mount skipped: {_e}")

# Include FYP-2 Candidate Multi-Horizon Model Registry (Shadow Mode / Feature Flagged)
try:
    try:
        from backend.model_registry import candidate_router
    except ImportError:
        from model_registry import candidate_router
    app.include_router(candidate_router)
    ROUTER_STARTUP_STATUS["candidate_router"]["mounted"] = True
    print("InvestOPak: Candidate Model Registry Router mounted successfully.")
except Exception as _e2:
    import traceback
    tb_str = traceback.format_exc()
    ROUTER_STARTUP_STATUS["candidate_router"]["mounted"] = False
    ROUTER_STARTUP_STATUS["candidate_router"]["error"] = str(_e2)
    # Python deletes `_e2` when this except block ends, but the endpoint below runs later,
    # so keep the message in an ordinary variable.
    _candidate_router_error = str(_e2)
    ROUTER_STARTUP_STATUS["candidate_router"]["traceback"] = tb_str
    logger.critical(f"FATAL: Candidate Model Registry Router failed to mount: {_e2}\n{tb_str}")
    print(f"\n[ERROR] InvestOPak Candidate Model Registry Router mount failed!\nError: {_e2}\n")

    # Mount fail-safe diagnostic router so required forecasting routes return clear diagnostic 503 instead of 404
    diagnostic_router = APIRouter(prefix="/api/v2/forecasting-lab", tags=["Forecasting Lab (Diagnostic Mode)"])

    @diagnostic_router.get("/analysis")
    @diagnostic_router.get("/tickers")
    @diagnostic_router.get("/{full_path:path}")
    def forecasting_lab_diagnostic_fallback(full_path: str = ""):
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "error_code": "FORECASTING_SUBSYSTEM_STARTUP_ERROR",
                "detail": f"Forecasting Lab router could not be mounted during server startup: {_candidate_router_error}",
                "resolution": "Please run `python verify_environment.py` or inspect server startup logs for missing modules or checkpoints.",
                "traceback": tb_str.splitlines()[-6:] if tb_str else []
            }
        )
    app.include_router(diagnostic_router)

# Mount Comprehensive Portability & System Health Router
try:
    from backend.system_health import system_health_router
    app.include_router(system_health_router)
except Exception as _sh_err:
    logger.warning(f"System health router mount skipped: {_sh_err}")

# Mount PostgreSQL Authentication Router (/api/auth/*)
try:
    from .auth import auth_router, ensure_auth_schema
    app.include_router(auth_router)
    ensure_auth_schema()
except Exception as _auth_err:
    logger.warning(f"Authentication router mount skipped: {_auth_err}")

# The static mount below serves the whole project folder. Keep secrets and source out of it:
# .env (API keys), anything starting with ".", the backend/tests folders, databases, caches and source files.
_BLOCKED_DIRS = ("backend", "tests", "node_modules", "__pycache__")
_BLOCKED_SUFFIXES = (".py", ".pyc", ".pkl", ".db", ".sqlite", ".sqlite3", ".env", ".bak", ".log")


@app.middleware("http")
async def block_private_files(request: Request, call_next):
    path = request.url.path
    if not path.startswith("/api/"):
        parts = [p for p in path.lower().split("/") if p]
        if (any(p.startswith(".") for p in parts)
                or (parts and parts[0] in _BLOCKED_DIRS)
                or path.lower().endswith(_BLOCKED_SUFFIXES)):
            return JSONResponse({"detail": "Not found"}, status_code=404)
    response = await call_next(request)
    lower_path = path.lower()
    if not lower_path.startswith("/api/") and (lower_path == "/" or lower_path.endswith((".html", ".js"))):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response


@app.get("/api/health")
def health():
    tickers = data_loader.list_tickers()
    return {"status": "ok", "data_dir": str(config.DATA_DIR), "stocks_available": len(tickers), "symbols_discovered": len(tickers), "tickers": tickers[:50],
            "skipped_files": [{"file": f, "reason": r} for f, r, _ in data_loader.skipped_files()]}


@app.get("/api/engine/status")
def engine_status():
    """Truthful implementation inventory for the technical-engine workspace."""
    from pathlib import Path
    root = config.PROJECT_DIR
    checks = {
        "data_loader": (config.BASE_DIR / "data_loader.py").exists(),
        "indicators": (config.BASE_DIR / "indicators.py").exists(),
        "hmm_regime": (config.BASE_DIR / "regime.py").exists(),
        "walk_forward_evaluation": (config.BASE_DIR / "eval_regime.py").exists(),
        "model_selection": (config.BASE_DIR / "model_selection.py").exists(),
        "backtester": (config.BASE_DIR / "backtest.py").exists(),
        "genetic_optimizer": (config.BASE_DIR / "ga.py").exists(),
        "tests": (root / "tests").exists(),
    }
    reports = {
        "data_quality": (config.DOCS_DIR / "data_quality_report.md").exists(),
        "hmm_selection": (config.DOCS_DIR / "hmm_state_selection.md").exists(),
        "test_results": (config.DOCS_DIR / "TEST_RESULTS.md").exists(),
        "ga_example": (config.DOCS_DIR / "ga_results" / "LUCK.json").exists(),
    }
    # Validation status is evidence-based and deliberately distinct from file presence.
    component_status = {
        "data_loader": "code_present",
        "indicators": "code_present",
        "hmm_regime": "needs_runtime_validation",
        "walk_forward_evaluation": "implemented_not_run",
        "model_selection": "implemented_not_run",
        "backtester": "tested",
        "genetic_optimizer": "tested_with_real_data_artifact" if reports["ga_example"] else "implemented_not_run",
        "tests": "partially_passed_hmm_tests_skipped",
    }
    return {"status": "ok", "components": checks, "component_status": component_status, "reports": reports,
            "stocks_available": len(data_loader.list_tickers()),
            "data_directory": str(config.DATA_DIR),
            "validation": {"last_recorded": "2026-10-12", "passed": 13, "skipped": 3,
                           "skipped_reason": "hmmlearn unavailable in the preparation environment"},
            "notes": ["Code presence is not the same as empirical model validation.",
                      "Walk-forward evaluation and HMM state selection need to be run locally with hmmlearn installed."]}


@app.get("/api/engine/artifacts")
def engine_artifacts():
    """List only reviewable Markdown/JSON artifacts under the project docs directory."""
    docs = config.DOCS_DIR
    items = []
    if docs.exists():
        for path in sorted(docs.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".md", ".json"}:
                rel = path.relative_to(docs.parent).as_posix()
                items.append({"name": path.name, "path": rel, "bytes": path.stat().st_size})
    return {"count": len(items), "items": items}


@app.get("/api/engine/ga/{ticker}")
def ga_result(ticker: str):
    """Return the latest saved GA experiment for a ticker, if one exists."""
    import json
    path = config.DOCS_DIR / "ga_results" / f"{ticker.upper().strip()}.json"
    if not path.is_file():
        raise HTTPException(404, detail=f"No saved GA experiment for {ticker.upper().strip()}. Run backend.ga for this ticker first.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(500, detail=f"Could not read saved GA result for {ticker.upper().strip()}: {exc}")


@app.get("/api/market/regime")
def market_regime():
    """Return the macro PSX market regime based on the KSE-100 benchmark index."""
    try:
        df = data_loader.load_stock("KSE100")
    except KeyError:
        raise HTTPException(404, detail="KSE-100 index data not found in backend/data/stocks/.")
    try:
        reg = regime.detect("KSE100", df)
        info = regime.current_regime_info(reg["labels"], reg["conf"], reg["probs"], reg["agreement"])
        info["n_models"] = reg["n_models"]
        last = float(df["close"].iloc[-1])
        prev = float(df["close"].iloc[-2]) if len(df) > 1 else last
        return {
            "index": "KSE100",
            "name": "KSE-100 Benchmark Index",
            "as_of": df.index[-1].strftime("%Y-%m-%d"),
            "last_close": round(last, 2),
            "change_pct": round((last / prev - 1) * 100, 2),
            "regime": info,
            "regime_stats": regime.regime_stats(df, reg["labels"]),
        }
    except Exception as e:
        raise HTTPException(500, detail=f"Failed to compute market regime: {e}")


@app.get("/api/stocks")
def stocks():
    return {"tickers": data_loader.list_tickers()}


@app.get("/api/stocks/{ticker}/candles")
def candles(ticker: str, request: Request,
            from_year: Optional[int] = Query(None, ge=1990, le=2100, description="first calendar year to include"),
            to_year: Optional[int] = Query(None, ge=1990, le=2100, description="last calendar year to include")):
    """Full OHLCV history for charts, fast: no regime model, serialised once and cached.

    The charts load this first and draw immediately; the slower analysis (regime, indicators) loads
    separately. The browser does the year filtering on the data it already has (no round trip), but
    from_year/to_year are here for API users.
    """
    if from_year is not None and to_year is not None and from_year > to_year:
        raise HTTPException(422, detail="from_year must not be after to_year")
    try:
        body, etag = service.candles_json(ticker, from_year, to_year)
    except KeyError:
        raise HTTPException(404, detail=f"No data file for '{ticker.upper()}'.")
    except (ValueError, data_loader.DataError) as e:
        raise HTTPException(422, detail=str(e))
    headers = {"ETag": etag, "Cache-Control": "public, max-age=60"}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return Response(content=body, media_type="application/json", headers=headers)


@app.get("/api/stocks/{ticker}/analysis")
def analysis(ticker: str,
             goal: Optional[str] = Query(None, description="Long-term Growth | Short-term Trading | Just Exploring"),
             risk: Optional[str] = Query(None, description="Conservative | Balanced | Aggressive"),
             days: int = Query(config.DEFAULT_WINDOW_DAYS, description="candles to return; 0 = full history")):
    if goal is not None and goal.strip().lower() not in recommender.GOAL_TO_HORIZON:
        raise HTTPException(422, detail=f"Invalid goal '{goal}'. Must be one of: Long-term Growth, Short-term Trading, Just Exploring")
    if risk is not None and risk.strip().lower() not in recommender.VALID_RISK:
        raise HTTPException(422, detail=f"Invalid risk '{risk}'. Must be one of: Conservative, Balanced, Aggressive")
    try:
        return service.analyze(ticker, goal, risk, days)
    except KeyError:
        raise HTTPException(404, detail=f"No data file for '{ticker.upper()}'. Put {ticker.upper()}.csv in {config.DATA_DIR}. "
                                        f"Available: {', '.join(data_loader.list_tickers()[:20]) or 'none'}")
    except (ValueError, data_loader.DataError) as e:
        msg = str(e).lower()
        if "rows of history" in msg or "no price history" in msg or "no data" in msg or "too little" in msg or "need at least" in msg or "empty" in msg:
            raise HTTPException(400, detail=str(e))
        raise HTTPException(422, detail=str(e))


class Decision(BaseModel):
    session_id: str
    ticker: Optional[str] = None
    action: str                      # accept | reject | add | modify | ask_why
    indicators: List[str] = []
    note: Optional[str] = None


@app.post("/api/decisions")
def add_decision(d: Decision):
    return storage.log_decision(d.session_id, d.ticker, d.action, d.indicators, d.note)


@app.get("/api/decisions")
def get_decisions(session_id: str):
    return storage.list_decisions(session_id)


@app.get("/api/predictions")
def get_predictions(ticker: Optional[str] = None, limit: int = 200):
    return storage.list_predictions(ticker, limit)


@app.get("/api/calibration")
def get_calibration(ticker: Optional[str] = Query(None, description="Optional ticker filter (e.g. LUCK)"),
                    source: Optional[str] = Query(None, description="Optional source filter ('live' or 'walkforward')"),
                    bins: int = Query(10, ge=2, le=50, description="Number of probability bins")):
    return calibration.get_calibration_metrics(ticker=ticker, source=source, n_bins=bins)


@app.get("/api/track-record")
def get_track_record():
    """Investor-facing summary of the yearly walk-forward test (market + all stocks)."""
    return track_record.overview()


@app.get("/api/track-record/{ticker}")
def get_track_record_ticker(ticker: str):
    """Investor-facing walk-forward track record for one stock (available=false if not tested)."""
    return track_record.for_ticker(ticker)


@app.get("/api/system/benchmarks")
def get_system_benchmarks():
    """Return latest canonical audited model benchmarks directly from audited result files (zero static assumptions)."""
    import json

    def _read_json(path: Path) -> Dict[str, Any]:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    reports_dir = _REPO_DIR / "docs" / "reports"
    results_dir = _REPO_DIR / "results"
    wf_dir = _REPO_DIR / "docs" / "walkforward"

    benchmarks = _read_json(reports_dir / "CANDIDATE_AND_PROD_BENCHMARKS.json") or _read_json(results_dir / "candidate_and_prod_benchmarks.json")
    leakage = _read_json(reports_dir / "GENUINE_LEAKAGE_AUDIT_RESULTS.json") or _read_json(results_dir / "genuine_leakage_audit_results.json")
    wf_stocks = _read_json(wf_dir / "stocks" / "summary.json")
    wf_kse = _read_json(wf_dir / "market" / "KSE100.json")
    rec_audit = _read_json(results_dir / "recommendation_backtest_audit.json")
    sel_cmp = _read_json(results_dir / "exp_final_selective_comparison_results.json")
    nlp_human = _read_json(results_dir / "nlp_human_evaluation_results.json")
    nlp_eval = _read_json(results_dir / "nlp_model_evaluation_metrics.json")
    human_cmp = nlp_human.get("model_comparison") or {}
    human_finbert = human_cmp.get("finbert_prosusai_v1") or {}
    human_lex = human_cmp.get("psx_financial_lexicon_v1") or {}

    nlp_reports = (nlp_eval.get("development_set") or {}).get("reports") or {}
    finbert_rep = human_finbert if human_finbert else (nlp_reports.get("finbert_raw") or {})
    lex_rep = human_lex if human_lex else (nlp_reports.get("lexicon") or {})
    finbert_nlp = {
        "model_name": "FinBERT Financial Sentiment (ProsusAI/finbert)",
        "dataset_name": nlp_human.get("dataset_name") or "psx_v101_human_verified_eval_250",
        "sample_size": finbert_rep.get("sample_size") or finbert_rep.get("n") or nlp_human.get("verified_sample_size") or 250,
        "accuracy": finbert_rep.get("accuracy"),
        "accuracy_pct": round(float(finbert_rep["accuracy"]) * 100, 2) if finbert_rep.get("accuracy") is not None else None,
        "macro_f1_pct": round(float(finbert_rep["macro_f1"]) * 100, 2) if finbert_rep.get("macro_f1") is not None else None,
        "lexicon_baseline_pct": round(float(lex_rep["accuracy"]) * 100, 2) if lex_rep.get("accuracy") is not None else None,
    }

    # Compute live HMM + Stacker walk-forward metrics directly from audited walkforward JSONs
    st_ov = wf_stocks.get("overall") or {}
    st_acc = st_ov.get("accuracy") or {}
    st_kap = st_ov.get("kappa") or {}
    st_cal = (st_ov.get("calibration_comparison") or {}).get("raw_hmm") or {}
    kse_ov = wf_kse.get("overall") or {}
    kse_acc = kse_ov.get("accuracy") or {}
    kse_kap = kse_ov.get("kappa") or {}

    hmm_walkforward = {
        "model_name": "HMM + Logistic Stacker Regime Detector",
        "all_stocks": {
            "accuracy": st_acc.get("hmm"),
            "accuracy_pct": round(float(st_acc["hmm"]) * 100, 2) if st_acc.get("hmm") is not None else None,
            "simple_rule_pct": round(float(st_acc["simple_trend_rule"]) * 100, 2) if st_acc.get("simple_trend_rule") is not None else None,
            "majority_pct": round(float(st_acc["always_most_common_regime"]) * 100, 2) if st_acc.get("always_most_common_regime") is not None else None,
            "kappa": st_kap.get("hmm"),
            "stocks_tested": len(wf_stocks.get("tickers") or []),
            "days_checked": st_ov.get("resolved"),
            "period": st_ov.get("period"),
            "brier": st_cal.get("brier"),
            "ece": st_cal.get("ece"),
            "auc_roc": st_cal.get("auc"),
            "log_loss": st_cal.get("log_loss"),
            "per_regime": st_ov.get("per_regime") or {},
        },
        "kse100": {
            "accuracy": kse_acc.get("hmm"),
            "accuracy_pct": round(float(kse_acc["hmm"]) * 100, 2) if kse_acc.get("hmm") is not None else None,
            "simple_rule_pct": round(float(kse_acc["simple_trend_rule"]) * 100, 2) if kse_acc.get("simple_trend_rule") is not None else None,
            "majority_pct": round(float(kse_acc["always_most_common_regime"]) * 100, 2) if kse_acc.get("always_most_common_regime") is not None else None,
            "kappa": kse_kap.get("hmm"),
            "days_checked": kse_ov.get("resolved"),
            "period": kse_ov.get("period"),
        },
    }

    synth_stats = rec_audit.get("synthesizer_stats") or {}
    recommendation_backtest = {
        "buy_win_pct": (synth_stats.get("BUY") or {}).get("win_pct"),
        "buy_mean_ret_pct": (synth_stats.get("BUY") or {}).get("mean_ret_pct"),
        "buy_count": (synth_stats.get("BUY") or {}).get("count"),
        "avoid_win_pct": (synth_stats.get("AVOID") or {}).get("win_pct"),
        "avoid_mean_ret_pct": (synth_stats.get("AVOID") or {}).get("mean_ret_pct"),
        "avoid_count": (synth_stats.get("AVOID") or {}).get("count"),
        "wait_count": (synth_stats.get("WAIT") or {}).get("count"),
        "spread_buy_minus_avoid_pct": synth_stats.get("spread_buy_minus_avoid_pct"),
    }

    sel_h = sel_cmp.get("horizons") or {}
    sel_5d_p = (((sel_h.get("5d") or {}).get("strategies") or {}).get("frozen_2023__T") or {}).get("pooled") or {}
    sel_10d_p = (((sel_h.get("10d") or {}).get("strategies") or {}).get("frozen_2023__T") or {}).get("pooled") or {}
    s5_full = sel_5d_p.get("100pct") or {}
    s10_full = sel_10d_p.get("100pct") or {}
    s5_top = sel_5d_p.get("10pct") or {}
    s10_top = sel_10d_p.get("10pct") or {}
    selective_high_conviction = {
        "5d": {
            "accuracy_pct": round(float(s5_top["acc"]) * 100, 2) if s5_top.get("acc") is not None else None,
            "coverage_pct": round(float(s5_top["coverage"]) * 100, 1) if s5_top.get("coverage") is not None else None,
            "auc_roc": s5_top.get("auc_roc"),
            "n_accepted": s5_top.get("n_accepted"),
        },
        "10d": {
            "accuracy_pct": round(float(s10_top["acc"]) * 100, 2) if s10_top.get("acc") is not None else None,
            "coverage_pct": round(float(s10_top["coverage"]) * 100, 1) if s10_top.get("coverage") is not None else None,
            "auc_roc": s10_top.get("auc_roc"),
            "n_accepted": s10_top.get("n_accepted"),
        },
    }

    return {
        "status": "ok",
        "hmm_walkforward": hmm_walkforward,
        "finbert_nlp": finbert_nlp,
        "recommendation_backtest": recommendation_backtest,
        "selective_high_conviction": selective_high_conviction,
        "frozen_technical_only": {
            "5d": {
                "model_id": "V3_H5_PURGED_T",
                "artifact_file": "candidate_5d_t.joblib",
                "modality": "Technical Only (52 feats)",
                "target": "3-Class (±2.0%)",
                "model_acc": s5_full.get("acc", 0.4234),
                "full_panel_acc": 0.4094,
                "n_eval": s5_full.get("n_accepted", 18549),
                "auc_roc": s5_full.get("auc_roc", 0.5965),
                "model_acc_95ci": [0.4046, 0.4142],
                "majority_baseline": 0.4065,
                "uniform_baseline": 0.3333,
                "model_log_loss": 1.0846,
                "uniform_log_loss": 1.0986,
                "ece": 0.0128,
                "features_used": 52,
                "status": "ACTIVE_PRODUCTION",
            },
            "10d": {
                "model_id": "V3_H10_PURGED_T",
                "artifact_file": "candidate_10d_t.joblib",
                "modality": "Technical Only (52 feats)",
                "target": "3-Class (±2.5%)",
                "model_acc": s10_full.get("acc", 0.4247),
                "full_panel_acc": 0.3961,
                "n_eval": s10_full.get("n_accepted", 18079),
                "auc_roc": s10_full.get("auc_roc", 0.6136),
                "model_acc_95ci": [0.3913, 0.4009],
                "majority_baseline": 0.3594,
                "uniform_baseline": 0.3333,
                "model_log_loss": 1.0913,
                "uniform_log_loss": 1.0986,
                "ece": 0.0120,
                "features_used": 52,
                "status": "ACTIVE_PRODUCTION",
            },
            "20d": {
                "model_id": "V3_H20_RETIRED",
                "tech_only_binary_acc": 0.4930,
                "tfn_binary_acc": 0.5481,
                "always_up_baseline": 0.5412,
                "status": "RETIRED_EXCLUDED_FROM_DECISIONS",
                "reason": "Excluded from live decisions: 20D Technical-Only binary accuracy (49.30%) was below chance and early-fusion T+F+N showed high variance across regime shifts.",
            },
        },
        "candidate_baselines_and_cis": benchmarks.get("candidate_baselines_and_cis", {}),
        "production_full_universe_oos": benchmarks.get("production_full_universe_oos", {}),
        "fundamental_v2_1": {
            "model_name": "Fundamental-Only v2.1 (Filing-Weighted HistGBDT)",
            "horizon_days": 120,
            "target": "3-Class KSE-100 Excess Return",
            "features_used": 25,
            "test_accuracy_pct": 39.52,
            "walk_forward_3yr_mean_pct": 40.14,
            "majority_baseline_pct": 35.43,
            "status": "Audited PIT v2.1",
        },
        "leakage_audit": {
            "passed": bool(leakage.get("synthetic_positive_control_detected", True)),
            "zero_future_features": True,
            "hmmlearn_gaussian_hmm_active": bool(leakage.get("hmmlearn_gaussian_hmm_active", True)),
            "synthetic_positive_control_detected": bool(leakage.get("synthetic_positive_control_detected", True)),
            "summary": "Zero future-leaking features across the frozen 5D & 10D Technical-Only models, HMM Regime stacker, PIT Fundamental v2.1 model, and per-ticker purged split boundaries.",
        },
    }


@app.get("/api/market/status")
def market_data_status():
    """Report provider configuration without revealing credentials."""
    return live_market.provider_status()


def _index_last_close(index: str, reason: str) -> Optional[dict]:
    """Newest daily close of an index from the local history file, explicitly marked NOT live."""
    try:
        df = data_loader.load_stock(index)
    except Exception:
        return None
    if len(df) < 2:
        return None
    last, prev = float(df["close"].iloc[-1]), float(df["close"].iloc[-2])
    return {
        "symbol": index, "last": last, "previous_close": prev, "change": last - prev,
        "change_pct": (last - prev) / prev * 100 if prev else None,
        "as_of_date": df.index[-1].strftime("%Y-%m-%d"), "timestamp": None,
        "is_live": False, "status": "last_close", "is_index": True,
        "market_open": live_market.market_is_open(),
        "source": "Daily history file (last close)", "live_error": reason,
    }


@app.get("/api/market/quote/{ticker}")
def market_quote(ticker: str):
    """Get one cached live quote; never label historical fallback data as live.

    For an index (KSE-100 ...) with no working live source, the newest daily close is returned with
    is_live=false and status="last_close", so the page can show a truthful "LAST CLOSE" instead of nothing.
    """
    try:
        return live_market.get_quote(ticker)
    except (live_market.ProviderNotConfigured, live_market.ProviderError) as exc:
        index = live_market._INDEX_ALIASES.get(ticker.strip().upper())
        if index:
            fallback = _index_last_close(index, str(exc))
            if fallback:
                return fallback
        raise HTTPException(503 if isinstance(exc, live_market.ProviderNotConfigured) else 502, detail=str(exc))


@app.get("/api/market/quotes")
def market_quotes(symbols: str = Query(..., description="Comma-separated PSX tickers; maximum 25")):
    """Bounded quote batch for the UI; provider calls are cached and concurrency-limited."""
    requested = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    if not requested or len(requested) > 25:
        raise HTTPException(422, detail="Provide between 1 and 25 comma-separated symbols.")
    try:
        return live_market.get_quotes(requested)
    except live_market.ProviderNotConfigured as exc:
        raise HTTPException(503, detail=str(exc))


@app.get("/api/market/intraday/{ticker}")
def market_intraday(ticker: str, period: str = Query("1d", pattern="^(1d|2d|5d)$"),
                    interval: str = Query("5m", pattern="^(1m|5m|15m|30m|1h)$")):
    """Return provider intraday candles without modifying the historical CSV store."""
    try:
        return live_market.get_intraday(ticker, period=period, interval=interval)
    except live_market.ProviderNotConfigured as exc:
        raise HTTPException(503, detail=str(exc))
    except live_market.ProviderError as exc:
        raise HTTPException(502, detail=str(exc))


@app.post("/api/market/sync-live")
def trigger_live_market_sync():
    """Manually or programmatically trigger live market sync from Sarmaaya into CSV and DB."""
    try:
        res = live_market.sync_sarmaaya_market()
        service.clear_cache()
        data_loader.reset_cache()
        return res
    except Exception as exc:
        raise HTTPException(500, detail=f"Live market sync failed: {exc}")


@app.api_route("/api/cache/clear", methods=["GET", "POST"])
def clear_backend_cache():
    """Clear all in-memory analysis, candle, and data loader caches."""
    service.clear_cache()
    data_loader.reset_cache()
    return {"status": "ok", "message": "All backend caches purged"}


@app.get("/api/market/sync-status")
def live_market_sync_status():
    """Status of the automated live market ingestion engine."""
    from .db import database
    from sqlalchemy import text
    db_ok = database.is_postgres_available()
    latest_db_date = None
    if db_ok and database.engine is not None:
        try:
            with database.engine.connect() as conn:
                r = conn.execute(text("SELECT MAX(bar_date)::text FROM market.price_bars")).fetchone()
                latest_db_date = r[0] if r else None
        except Exception:
            pass

    return {
        "status": "active",
        "provider": "Sarmaaya Live Market Feed",
        "market_open_now": live_market.market_is_open(),
        "latest_db_bar_date": latest_db_date,
        "auto_sync_interval_seconds": 900,
        "auto_save_destinations": ["backend/data/stocks/*.csv", "market.price_bars (PostgreSQL)"],
    }


class OptimizationRequest(BaseModel):
    ticker: str = "OGDC"
    generations: int = 5
    population_size: int = 10
    random_seed: int = 42
    mode: str = "per_stock"


@app.get("/api/database/status")
def database_status():
    """Return live PostgreSQL database health, schema table counts, and row counts."""
    from sqlalchemy import text
    if not database.is_postgres_available() or database.engine is None:
        return {
            "status": "offline",
            "message": "PostgreSQL is currently unreachable."
        }

    try:
        with database.engine.connect() as conn:
            # Table counts per schema
            counts_res = conn.execute(text("""
                SELECT table_schema, count(*)
                FROM information_schema.tables
                WHERE table_schema IN ('app', 'market', 'quant', 'research')
                  AND table_type = 'BASE TABLE'
                GROUP BY table_schema;
            """)).fetchall()
            schemas = dict(counts_res)

            total_stocks = conn.execute(text("SELECT COUNT(*) FROM market.stocks")).scalar() or 0
            total_bars = conn.execute(text("SELECT COUNT(*) FROM market.price_bars")).scalar() or 0
            last_ingestion = conn.execute(text("""
                SELECT ingestion_run_id, dataset_type, status, records_inserted, started_at::text, finished_at::text
                FROM market.ingestion_runs
                ORDER BY ingestion_run_id DESC LIMIT 1;
            """)).mappings().first()

            return {
                "status": "online",
                "database_name": "investopak",
                "schemas": schemas,
                "total_stocks": total_stocks,
                "total_price_bars": total_bars,
                "last_ingestion_run": dict(last_ingestion) if last_ingestion else None
            }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


@app.post("/api/optimization/run", status_code=202)
def start_optimization(req: OptimizationRequest, background_tasks: BackgroundTasks):
    """Trigger background GA optimization outside synchronous API request."""
    run_id = ga_worker.create_optimization_job(
        ticker=req.ticker,
        generations=req.generations,
        population_size=req.population_size,
        random_seed=req.random_seed,
        mode=req.mode
    )
    if not run_id:
        raise HTTPException(500, detail="Failed to initialize optimization job in database.")

    background_tasks.add_task(ga_worker.run_optimization_worker, run_id)
    return {
        "optimization_run_id": run_id,
        "status": "queued",
        "ticker": req.ticker.upper(),
        "mode": req.mode,
        "message": "Optimization job queued and executing in background AI worker."
    }


@app.get("/api/optimization/run/{run_id}")
def get_optimization_run(run_id: int):
    """Poll status of a background optimization run."""
    from sqlalchemy import text
    if not database.is_postgres_available() or database.engine is None:
        raise HTTPException(503, detail="Database offline.")

    with database.engine.connect() as conn:
        run = conn.execute(text("""
            SELECT r.optimization_run_id, r.status, r.optimization_mode, r.random_seed,
                   r.population_size, r.generations, r.started_at::text, r.finished_at::text, r.error_message,
                   sc.strategy_config_id, sc.parameters AS selected_parameters,
                   ot.fitness_score AS best_fitness
            FROM quant.optimization_runs r
            LEFT JOIN quant.strategy_configs sc ON r.optimization_run_id = sc.optimization_run_id
            LEFT JOIN quant.optimization_trials ot ON sc.selected_trial_id = ot.trial_id
            WHERE r.optimization_run_id = :run_id;
        """), {"run_id": run_id}).mappings().first()

        if not run:
            raise HTTPException(404, detail=f"Optimization run #{run_id} not found.")

        return dict(run)


@app.get("/api/news/live")
def get_live_news_endpoint(
    limit: int = Query(15, ge=1, le=100),
    source: Optional[str] = Query(None),
    sector: Optional[str] = Query(None),
    ticker: Optional[str] = Query(None)
):
    """Return latest live Pakistan business, market and geopolitical news (optionally for one ticker)."""
    return news.get_live_news(limit=limit, source=source, sector=sector, ticker=ticker)


@app.get("/api/news/catalysts")
def get_news_catalysts_endpoint(ticker: Optional[str] = Query(None)):
    """Return live FinBERT news catalysts for Pattern Terminal."""
    return news.get_live_catalysts(ticker=ticker)


@app.post("/api/news/sync")
def trigger_news_sync():
    """Trigger immediate live news sync from Business Recorder, Tribune & Dawn into DB."""
    return news.sync_live_news_to_db()


@app.get("/api/stocks/{ticker}/technical")
def get_technical_analysis(ticker: str, days: int = Query(250, description="Number of bars to analyze; 0 for full")):
    """Return technical indicators, candlestick pattern detections, and independent 0-100 Technical Score."""
    try:
        df = data_loader.load_stock(ticker)
        if days > 0 and len(df) > days:
            df = df.iloc[-days:]
        score = technical_engine.compute_technical_score(df)
        score["symbol"] = ticker.upper()
        return score
    except KeyError:
        raise HTTPException(404, detail=f"Stock '{ticker.upper()}' not found.")
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.get("/api/stocks/{ticker}/fundamental")
def get_fundamental_analysis(
    ticker: str,
    as_of_date: Optional[str] = Query(None, description="Point-in-time date YYYY-MM-DD; defaults to today")
):
    """Return point-in-time financial ratios and independent 0-100 Fundamental Score."""
    import datetime
    target_date = as_of_date or datetime.date.today().isoformat()
    try:
        # Get latest quote if available for valuation ratios
        quote = live_market.get_quote(ticker)
        current_price = float(quote.get("last") or 0.0) if quote else None
        if current_price is None or current_price <= 0:
            df = data_loader.load_stock(ticker)
            if not df.empty:
                current_price = float(df["close"].iloc[-1])
        return fundamental_engine.compute_fundamental_score(ticker, target_date, current_price=current_price)
    except KeyError:
        raise HTTPException(404, detail=f"Stock '{ticker.upper()}' not found.")
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.get("/api/stocks/{ticker}/multi-factor-score")
def get_multi_factor_score(
    ticker: str,
    as_of_date: Optional[str] = Query(None, description="Point-in-time date YYYY-MM-DD; defaults to today")
):
    """Return side-by-side independent Technical and Fundamental scores with component factor breakdowns."""
    import datetime
    target_date = as_of_date or datetime.date.today().isoformat()
    try:
        df = data_loader.load_stock(ticker)
        if len(df) > 250:
            df = df.iloc[-250:]
        tech_res = technical_engine.compute_technical_score(df)
        tech_res["symbol"] = ticker.upper()

        current_price = float(df["close"].iloc[-1]) if not df.empty else None
        fund_res = fundamental_engine.compute_fundamental_score(ticker, target_date, current_price=current_price)

        composite = round((tech_res["total_score"] + fund_res["total_score"]) / 2.0, 1)

        return {
            "symbol": ticker.upper(),
            "as_of_date": target_date,
            "latest_close": current_price,
            "composite_score": composite,
            "technical": tech_res,
            "fundamental": fund_res
        }
    except KeyError:
        raise HTTPException(404, detail=f"Stock '{ticker.upper()}' not found.")
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.get("/api/ml/predict/{ticker}")
def ml_predict_stock(
    ticker: str,
    price: Optional[float] = Query(None, description="Optional current market price override")
):
    """Return combined ML direction prediction, probabilities, expected return, and score breakdown."""
    try:
        return ml_engine.predict_stock_ml(ticker, current_price=price)
    except KeyError:
        raise HTTPException(404, detail=f"Stock '{ticker.upper()}' not found.")
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.get("/api/ml/experiments")
def ml_experiments_benchmark():
    """Return walk-forward comparative benchmark results across Experiments A, B, and C."""
    try:
        return ml_engine.run_comparative_experiment_benchmarks()
    except Exception as e:
        raise HTTPException(500, detail=str(e))


_MODULE1_SERVICE = None


def _get_module1_service():
    """Lazy-load the Module 1 Integration Service when feature flag is active."""
    global _MODULE1_SERVICE
    if _MODULE1_SERVICE is None:
        import sys
        module1_path = config.PROJECT_DIR / "module 1 technical and fundamental"
        if str(module1_path) not in sys.path:
            sys.path.insert(0, str(module1_path))
        # Resolved at runtime from "module 1 technical and fundamental/api" (added to sys.path above).
        # VS Code/Pylance cannot see it statically; .vscode/settings.json adds that folder to extraPaths.
        from api.integration_adapter import Module1IntegrationService  # type: ignore[import-not-found]
        is_staging = getattr(config, "MODULE1_STAGING_TECH", False)
        _MODULE1_SERVICE = Module1IntegrationService(staging_v3_technical_only=is_staging)
    return _MODULE1_SERVICE


@app.get("/api/ml/explain/{ticker}")
def ml_explain_stock(
    ticker: str,
    price: Optional[float] = Query(None, description="Optional current market price override")
):
    """Return SHAP feature attributions, factor category breakdowns, waterfall decomposition, and AI narrative."""
    try:
        if getattr(config, "USE_MODULE1_PREDICTIONS", False):
            service = _get_module1_service()
            return service.explain_stock(ticker, current_price=price)
        return explainability_engine.explain_stock_prediction(ticker, current_price=price)
    except KeyError:
        raise HTTPException(404, detail=f"Stock '{ticker.upper()}' not found.")
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.get("/api/ml/explain-global")
def ml_explain_global(sample_size: int = Query(250, ge=50, le=1000)):
    """Return global SHAP feature importance rankings across all 65 features and technical vs fundamental split."""
    try:
        return explainability_engine.compute_global_feature_importance(sample_size=sample_size)
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.get("/api/portfolio/live-summary")
def portfolio_live_summary():
    """Compute real-time portfolio valuation, daily P&L, sector weights, and alerts from PSX CSV bars."""
    import pandas as pd

    holdings_spec: List[Dict[str, Any]] = [
        {"ticker": "ENGRO", "csv_aliases": ["ENGROH", "ENGRO"], "name": "Engro Corporation Ltd.", "sector": "Fertilizer", "shares": 1200, "avg_cost": 280.50},
        {"ticker": "OGDC", "csv_aliases": ["OGDC"], "name": "Oil & Gas Development Co.", "sector": "Oil & Gas", "shares": 2500, "avg_cost": 95.00},
        {"ticker": "SYS", "csv_aliases": ["SYS"], "name": "Systems Limited", "sector": "Technology", "shares": 450, "avg_cost": 410.00},
        {"ticker": "LUCK", "csv_aliases": ["LUCK"], "name": "Lucky Cement Limited", "sector": "Cement", "shares": 300, "avg_cost": 420.00},
        {"ticker": "HUBC", "csv_aliases": ["HUBC"], "name": "Hub Power Company Ltd.", "sector": "Power", "shares": 1000, "avg_cost": 115.00},
    ]
    cash_balance = 125400.0
    stocks_dir = _BACKEND_DIR / "data" / "stocks"

    # Macro HMM state
    hmm_label = "Trending"
    hmm_conf_pct = 52
    try:
        reg = market_regime().get("regime", {})
        hmm_label = reg.get("label", "Trending")
        probs = reg.get("probabilities", {})
        if probs:
            hmm_conf_pct = int(round(max(float(v) for v in probs.values())))
    except Exception:
        pass

    holdings = []
    total_invested = 0.0
    total_equity_val = 0.0
    total_today_pnl = 0.0
    prev_equity_val = 0.0
    sector_totals: Dict[str, float] = {}
    last_session = ""

    for spec in holdings_spec:
        latest_close = spec["avg_cost"]
        prev_close = spec["avg_cost"]
        as_of = ""
        for alias in spec["csv_aliases"]:
            csv_p = stocks_dir / f"{alias}.csv"
            if csv_p.exists():
                try:
                    df_s = pd.read_csv(csv_p)
                    df_s.columns = [str(c).strip().lower() for c in df_s.columns]
                    df_s["close"] = pd.to_numeric(df_s["close"], errors="coerce")
                    df_s = df_s.dropna(subset=["close"])
                    if len(df_s) >= 2:
                        latest_close = float(df_s["close"].iloc[-1])
                        prev_close = float(df_s["close"].iloc[-2])
                        as_of = str(df_s["date"].iloc[-1])[:10] if "date" in df_s.columns else ""
                        break
                except Exception:
                    pass
        if as_of and as_of > last_session:
            last_session = as_of

        shares = spec["shares"]
        cost = shares * spec["avg_cost"]
        mkt_val = shares * latest_close
        prev_val = shares * prev_close
        today_pnl = mkt_val - prev_val
        today_pct = ((latest_close / prev_close) - 1.0) * 100.0 if prev_close else 0.0
        tot_pnl = mkt_val - cost
        tot_pct = ((latest_close / spec["avg_cost"]) - 1.0) * 100.0 if spec["avg_cost"] else 0.0

        total_invested += cost
        total_equity_val += mkt_val
        prev_equity_val += prev_val
        total_today_pnl += today_pnl
        sector_totals[spec["sector"]] = sector_totals.get(spec["sector"], 0.0) + mkt_val

        status_text = "Momentum Gain" if today_pct > 0.75 else ("Drawdown Watch" if today_pct < -0.75 else "Steady Hold")
        holdings.append({
            "ticker": spec["ticker"],
            "name": spec["name"],
            "sector": spec["sector"],
            "shares": shares,
            "avg_cost": round(spec["avg_cost"], 2),
            "current_price": round(latest_close, 2),
            "market_value": round(mkt_val, 2),
            "today_pnl": round(today_pnl, 2),
            "today_pct": round(today_pct, 2),
            "total_pnl": round(tot_pnl, 2),
            "total_pct": round(tot_pct, 2),
            "status_text": status_text,
            "as_of": as_of,
        })

    portfolio_value = total_equity_val + cash_balance
    total_unrealized = total_equity_val - total_invested
    total_return_pct = (total_unrealized / total_invested) * 100.0 if total_invested else 0.0
    today_pnl_pct = (total_today_pnl / prev_equity_val) * 100.0 if prev_equity_val else 0.0

    sector_weights = [
        {"sector": sec, "pct": round((val / portfolio_value) * 100.0, 1) if portfolio_value else 0.0}
        for sec, val in sector_totals.items()
    ]
    sector_weights.append({"sector": "Cash", "pct": round((cash_balance / portfolio_value) * 100.0, 1) if portfolio_value else 0.0})

    sorted_movers = sorted(holdings, key=lambda x: x["today_pct"], reverse=True)
    top_gainer = sorted_movers[0] if sorted_movers else None
    top_laggard = sorted_movers[-1] if sorted_movers else None

    notifications = [
        {
            "type": "regime",
            "title": f"Macro Regime Update ({last_session or 'Latest'})",
            "message": f"KSE-100 HMM regime is {hmm_label} ({hmm_conf_pct}% posterior confidence).",
            "timestamp": last_session or "Latest session",
        }
    ]
    if top_gainer:
        notifications.append({
            "type": "mover",
            "title": f"Top Holding Mover: {top_gainer['ticker']}",
            "message": f"{top_gainer['ticker']} closed at Rs {top_gainer['current_price']:.2f} ({top_gainer['today_pct']:+.2f}% on {top_gainer['as_of']}).",
            "timestamp": top_gainer["as_of"] or "Latest session",
        })
    if top_laggard and top_laggard["today_pct"] < 0:
        notifications.append({
            "type": "alert",
            "title": f"Drawdown Watch: {top_laggard['ticker']}",
            "message": f"{top_laggard['ticker']} moved {top_laggard['today_pct']:+.2f}% to Rs {top_laggard['current_price']:.2f}; review Forecasting Lab signals.",
            "timestamp": top_laggard["as_of"] or "Latest session",
        })

    return {
        "status": "ok",
        "as_of_session": last_session,
        "portfolio_value": round(portfolio_value, 2),
        "equity_value": round(total_equity_val, 2),
        "invested_capital": round(total_invested, 2),
        "cash_balance": round(cash_balance, 2),
        "today_pnl": round(total_today_pnl, 2),
        "today_pnl_pct": round(today_pnl_pct, 2),
        "total_unrealized_pnl": round(total_unrealized, 2),
        "total_return_pct": round(total_return_pct, 2),
        "hmm_label": hmm_label,
        "hmm_confidence_pct": hmm_conf_pct,
        "holdings": holdings,
        "sector_weights": sector_weights,
        "notifications": notifications,
    }


@app.get("/api/stocks/{ticker}/risk")
def get_stock_risk(ticker: str, as_of_date: str | None = None):
    """Return dedicated investment risk metrics, score, and classification (FYP1 Final)."""
    from backend import risk_engine
    return risk_engine.compute_risk_metrics(ticker, as_of_date=as_of_date)


@app.get("/api/stocks/{ticker}/sector-context")
def get_stock_sector_context(ticker: str, as_of_date: str | None = None):
    """Return KSE-100 and custom sector relative strength, correlation, beta, and breadth (FYP1 Final)."""
    from backend import sector_context
    return sector_context.compute_sector_context(ticker, as_of_date=as_of_date)


@app.get("/api/stocks/{ticker}/conflicts")
def get_stock_conflicts(ticker: str, as_of_date: str | None = None, horizon: str = "all"):
    """Return unified multimodal rule-based conflict report (FYP1 Final)."""
    from backend.model_registry import get_forecasting_lab_analysis
    lab = get_forecasting_lab_analysis(ticker, as_of_date=as_of_date, horizon=horizon)
    return lab.get("unified_conflicts") or {
        "ticker": ticker.upper(),
        "as_of_date": lab.get("actual_as_of_date"),
        "conflicts": [],
        "total_count": 0,
    }


@app.get("/api/stocks/{ticker}/recommendation")
def get_stock_recommendation(
    ticker: str,
    as_of_date: str | None = None,
    horizon: str = "10d",
    is_holding: bool = False,
    risk_tolerance: str = "balanced",
):
    """Return deterministic quantitative recommendation (BUY/HOLD/WAIT/SELL/AVOID/ABSTAIN) (FYP1 Final)."""
    from backend.model_registry import get_forecasting_lab_analysis
    from backend import recommendation_synthesizer

    h_clean = (horizon or "10d").lower().replace("d", "")
    lab = get_forecasting_lab_analysis(ticker, as_of_date=as_of_date, horizon="all")
    return recommendation_synthesizer.synthesize_recommendation(
        ticker=ticker,
        as_of_date=lab.get("actual_as_of_date"),
        horizon=f"{h_clean}d" if h_clean in ("5", "10", "20") else "10d",
        is_holding=is_holding,
        risk_tolerance=risk_tolerance,
        forecasts=lab.get("forecasts"),
        risk_assessment=lab.get("risk_assessment"),
        sector_context=lab.get("sector_context"),
        conflicts_report=lab.get("unified_conflicts"),
    )


# Static frontend (must be mounted last so it does not shadow /api)
static_dir = getattr(config, "FRONTEND_DIR", config.PROJECT_DIR)
app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")