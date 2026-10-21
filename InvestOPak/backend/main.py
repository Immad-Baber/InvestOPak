"""InvestOPak API.

Run from the InvestGen-Landing folder:
    uvicorn backend.main:app --reload --port 8000
then open http://localhost:8000/screener-demo.html
(the same server also serves the static frontend, so no CORS setup is needed).
"""


from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

import threading
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import calibration, config, data_loader, recommender, regime, service, storage, track_record, live_market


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


@app.on_event("startup")
def start_live_market_feed():
    # A single shared WebSocket; configure the subscribed symbols via environment.
    live_market.start_stream()
    threading.Thread(target=_warm_up, name="investopak-warmup", daemon=True).start()


@app.on_event("shutdown")
def stop_live_market_feed():
    live_market.stop_stream()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
# Full-history JSON is a few MB of repetitive text; gzip makes it roughly 6x smaller on the wire.
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)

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
    return await call_next(request)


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


# Static frontend (must be mounted last so it does not shadow /api)
static_dir = getattr(config, "FRONTEND_DIR", config.PROJECT_DIR)
app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")
