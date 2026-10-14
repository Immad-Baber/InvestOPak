"""InvestOPak API.

Run from the InvestGen-Landing folder:
    uvicorn backend.main:app --reload --port 8000
then open http://localhost:8000/screener-demo.html
(the same server also serves the static frontend, so no CORS setup is needed).
"""
from __future__ import annotations

from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import calibration, config, data_loader, recommender, regime, service, storage


app = FastAPI(title="InvestOPak API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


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
        "data_quality": (root / "docs" / "data_quality_report.md").exists(),
        "hmm_selection": (root / "docs" / "hmm_state_selection.md").exists(),
        "test_results": (root / "docs" / "TEST_RESULTS.md").exists(),
        "ga_example": (root / "docs" / "ga_results" / "LUCK.json").exists(),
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
    from pathlib import Path
    docs = config.PROJECT_DIR / "docs"
    items = []
    if docs.exists():
        for path in sorted(docs.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".md", ".json"}:
                rel = path.relative_to(config.PROJECT_DIR).as_posix()
                items.append({"name": path.name, "path": rel, "bytes": path.stat().st_size})
    return {"count": len(items), "items": items}


@app.get("/api/engine/ga/{ticker}")
def ga_result(ticker: str):
    """Return the latest saved GA experiment for a ticker, if one exists."""
    import json
    path = config.PROJECT_DIR / "docs" / "ga_results" / f"{ticker.upper().strip()}.json"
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


# Static frontend (must be mounted last so it does not shadow /api)

app.mount("/", StaticFiles(directory=config.PROJECT_DIR, html=True), name="frontend")
