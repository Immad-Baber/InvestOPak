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

from . import config, data_loader, service, storage

app = FastAPI(title="InvestOPak API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health():
    tickers = data_loader.list_tickers()
    return {"status": "ok", "data_dir": str(config.DATA_DIR), "stocks_available": len(tickers), "tickers": tickers[:50],
            "skipped_files": [{"file": f, "reason": r} for f, r, _ in data_loader.skipped_files()]}


@app.get("/api/stocks")
def stocks():
    return {"tickers": data_loader.list_tickers()}


@app.get("/api/stocks/{ticker}/analysis")
def analysis(ticker: str,
             goal: Optional[str] = Query(None, description="Long-term Growth | Short-term Trading | Just Exploring"),
             risk: Optional[str] = Query(None, description="Conservative | Balanced | Aggressive"),
             days: int = Query(config.DEFAULT_WINDOW_DAYS, description="candles to return; 0 = full history")):
    try:
        return service.analyze(ticker, goal, risk, days)
    except KeyError:
        raise HTTPException(404, detail=f"No data file for '{ticker.upper()}'. Put {ticker.upper()}.csv in {config.DATA_DIR}. "
                                        f"Available: {', '.join(data_loader.list_tickers()[:20]) or 'none'}")
    except (ValueError, data_loader.DataError) as e:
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


# Static frontend (must be mounted last so it does not shadow /api)
app.mount("/", StaticFiles(directory=config.PROJECT_DIR, html=True), name="frontend")
