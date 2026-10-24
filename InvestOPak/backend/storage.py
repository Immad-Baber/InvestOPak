"""PostgreSQL Prediction and Human Decision Storage with Enterprise Audit Trail.

Eliminates SQLite completely; records decisions in `app.user_decisions` and
predictions in `quant.predictions_log`.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone, date
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
try:
    from sqlalchemy import text
except ImportError:
    text = None

from . import config
from .db.database import engine, is_postgres_available

logger = logging.getLogger("investopak.storage")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    as_of TEXT NOT NULL,
    regime TEXT NOT NULL,
    confidence REAL NOT NULL,
    created_at TEXT NOT NULL,
    fwd_return_20d REAL,
    resolved INTEGER NOT NULL DEFAULT 0,
    hit INTEGER,
    source TEXT NOT NULL DEFAULT 'live',
    UNIQUE(ticker, as_of, source)
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    ticker TEXT,
    action TEXT NOT NULL,
    indicators TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL
);
"""


@contextmanager
def _sqlite_conn():
    db_p = Path(config.DB_PATH)
    db_p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_p))
    con.row_factory = sqlite3.Row
    try:
        con.executescript(SQLITE_SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def _ensure_tables_exist() -> None:
    """Ensure app.user_decisions and quant.predictions_log exist in Postgres."""
    if not is_postgres_available() or engine is None or text is None:
        return
    ddl = """
    CREATE SCHEMA IF NOT EXISTS app;
    CREATE SCHEMA IF NOT EXISTS quant;

    CREATE TABLE IF NOT EXISTS app.user_decisions (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        session_id TEXT NOT NULL,
        ticker VARCHAR(30),
        action VARCHAR(50) NOT NULL,
        indicators JSONB NOT NULL DEFAULT '[]'::JSONB,
        note TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    CREATE INDEX IF NOT EXISTS idx_user_decisions_session ON app.user_decisions (session_id, created_at DESC);

    CREATE TABLE IF NOT EXISTS quant.predictions_log (
        id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        ticker VARCHAR(30) NOT NULL,
        as_of DATE NOT NULL,
        regime VARCHAR(50) NOT NULL,
        confidence DOUBLE PRECISION NOT NULL,
        fwd_return_20d DOUBLE PRECISION,
        resolved SMALLINT NOT NULL DEFAULT 0,
        hit SMALLINT,
        source VARCHAR(50) NOT NULL DEFAULT 'live',
        created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
        CONSTRAINT uq_predictions_log_ticker_asof_source UNIQUE (ticker, as_of, source)
    );
    CREATE INDEX IF NOT EXISTS idx_predictions_log_resolved ON quant.predictions_log (resolved, hit);
    """
    try:
        with engine.begin() as conn:
            conn.execute(text(ddl))
    except Exception as exc:
        logger.warning("Could not auto-verify storage tables: %s", exc)


def log_prediction(
    ticker: str,
    as_of: Any,
    regime: str,
    confidence: float,
    fwd_return_20d: Optional[float] = None,
    hit: Optional[int] = None,
    resolved: int = 0,
    source: str = "live"
) -> None:
    """Upsert a regime prediction into quant.predictions_log or SQLite fallback."""
    # Parse as_of to standard date
    if isinstance(as_of, (datetime, pd.Timestamp)):
        as_of_date = as_of.date()
    elif isinstance(as_of, str):
        as_of_date = pd.to_datetime(as_of).date()
    elif isinstance(as_of, date):
        as_of_date = as_of
    else:
        as_of_date = pd.to_datetime(str(as_of)).date()

    if is_postgres_available() and engine is not None and text is not None:
        try:
            upsert_sql = text("""
                INSERT INTO quant.predictions_log (
                    ticker, as_of, regime, confidence, fwd_return_20d, resolved, hit, source, created_at
                )
                VALUES (
                    :ticker, :as_of, :regime, :confidence, :fwd_return_20d, :resolved, :hit, :source, CURRENT_TIMESTAMP
                )
                ON CONFLICT (ticker, as_of, source) DO UPDATE SET
                    regime = EXCLUDED.regime,
                    confidence = EXCLUDED.confidence,
                    fwd_return_20d = COALESCE(EXCLUDED.fwd_return_20d, quant.predictions_log.fwd_return_20d),
                    resolved = GREATEST(quant.predictions_log.resolved, EXCLUDED.resolved),
                    hit = COALESCE(EXCLUDED.hit, quant.predictions_log.hit),
                    created_at = CURRENT_TIMESTAMP;
            """)

            with engine.begin() as conn:
                conn.execute(
                    upsert_sql,
                    {
                        "ticker": ticker.upper().strip(),
                        "as_of": as_of_date,
                        "regime": str(regime),
                        "confidence": float(confidence),
                        "fwd_return_20d": float(fwd_return_20d) if fwd_return_20d is not None else None,
                        "resolved": int(resolved),
                        "hit": int(hit) if hit is not None else None,
                        "source": str(source),
                    }
                )
            return
        except Exception as exc:
            logger.warning("Postgres log_prediction failed, falling back to SQLite: %s", exc)

    # SQLite fallback
    try:
        with _sqlite_conn() as con:
            con.execute(
                """INSERT INTO predictions (ticker, as_of, regime, confidence, created_at, fwd_return_20d, resolved, hit, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, as_of, source) DO UPDATE SET
                regime=excluded.regime, confidence=excluded.confidence,
                fwd_return_20d=COALESCE(excluded.fwd_return_20d, predictions.fwd_return_20d),
                resolved=MAX(predictions.resolved, excluded.resolved),
                hit=COALESCE(excluded.hit, predictions.hit)""",
                (
                    ticker.upper().strip(),
                    str(as_of_date),
                    str(regime),
                    float(confidence),
                    _now(),
                    float(fwd_return_20d) if fwd_return_20d is not None else None,
                    int(resolved),
                    int(hit) if hit is not None else None,
                    str(source),
                )
            )
    except Exception as exc:
        logger.error("Failed to log prediction to SQLite fallback: %s", exc)


def list_predictions(ticker: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
    """List recent predictions from quant.predictions_log or SQLite fallback."""
    limit = max(1, min(int(limit), 5000))
    if is_postgres_available() and engine is not None and text is not None:
        try:
            query = """
                SELECT id, ticker, as_of::text, regime, confidence,
                       created_at::text, fwd_return_20d, resolved, hit, source
                FROM quant.predictions_log
            """
            params: Dict[str, Any] = {"limit": limit}

            if ticker:
                query += " WHERE ticker = :ticker"
                params["ticker"] = ticker.upper().strip()

            query += " ORDER BY id DESC LIMIT :limit"

            with engine.connect() as conn:
                rows = conn.execute(text(query), params).mappings().all()
                return [dict(r) for r in rows]
        except Exception as exc:
            logger.warning("Postgres list_predictions failed, falling back to SQLite: %s", exc)

    # SQLite fallback
    try:
        with _sqlite_conn() as con:
            if ticker:
                rows = con.execute("SELECT * FROM predictions WHERE ticker=? ORDER BY id DESC LIMIT ?", (ticker.upper().strip(), limit)).fetchall()
            else:
                rows = con.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]
    except Exception:
        return []


def list_resolved_predictions(
    ticker: Optional[str] = None,
    source: Optional[str] = None,
    limit: int = 10000
) -> List[Dict[str, Any]]:
    """List resolved predictions with known outcome."""
    limit = max(1, min(int(limit), 50000))
    if is_postgres_available() and engine is not None and text is not None:
        try:
            query = """
                SELECT id, ticker, as_of::text, regime, confidence,
                       created_at::text, fwd_return_20d, resolved, hit, source
                FROM quant.predictions_log
                WHERE resolved = 1 AND hit IS NOT NULL
            """
            params: Dict[str, Any] = {"limit": limit}

            if ticker:
                query += " AND ticker = :ticker"
                params["ticker"] = ticker.upper().strip()
            if source:
                query += " AND source = :source"
                params["source"] = source

            query += " ORDER BY as_of ASC, id ASC LIMIT :limit"

            with engine.connect() as conn:
                rows = conn.execute(text(query), params).mappings().all()
                return [dict(r) for r in rows]
        except Exception as exc:
            logger.warning("Postgres list_resolved_predictions failed, falling back to SQLite: %s", exc)

    # SQLite fallback
    try:
        with _sqlite_conn() as con:
            query = "SELECT * FROM predictions WHERE resolved=1 AND hit IS NOT NULL"
            params = []
            if ticker:
                query += " AND ticker=?"
                params.append(ticker.upper().strip())
            if source:
                query += " AND source=?"
                params.append(source)
            query += " ORDER BY as_of ASC, id ASC LIMIT ?"
            params.append(limit)
            rows = con.execute(query, params).fetchall()
            return [dict(r) for r in rows]
    except Exception:
        return []


def resolve_predictions(load_stock_fn=None, horizon: int = 20) -> Dict[str, int]:
    """Scan unresolved predictions and resolve any with available future prices."""
    import numpy as np
    from .eval_regime import is_hit

    if load_stock_fn is None:
        from . import data_loader
        load_stock_fn = data_loader.load_stock

    if is_postgres_available() and engine is not None and text is not None:
        try:
            query = """
                SELECT id, ticker, as_of::text, regime, confidence, source
                FROM quant.predictions_log
                WHERE resolved = 0
            """
            with engine.connect() as conn:
                pending = conn.execute(text(query)).mappings().all()

            resolved_count = 0
            cache: Dict[str, pd.DataFrame] = {}

            for p in pending:
                t = p["ticker"]
                try:
                    if t not in cache:
                        cache[t] = load_stock_fn(t)
                    df = cache[t]
                    if df is None or len(df) == 0:
                        continue

                    as_of_ts = pd.Timestamp(p["as_of"])
                    locs = np.flatnonzero(df.index == as_of_ts)
                    if len(locs) == 0:
                        locs = np.flatnonzero(df.index <= as_of_ts)
                        if len(locs) == 0:
                            continue
                        idx = locs[-1]
                    else:
                        idx = locs[0]

                    if idx + horizon < len(df):
                        fwd = float(df.close.iloc[idx + horizon] / df.close.iloc[idx] - 1)
                        hit = int(is_hit(p["regime"], fwd))
                        log_prediction(
                            ticker=t,
                            as_of=p["as_of"],
                            regime=p["regime"],
                            confidence=p["confidence"],
                            fwd_return_20d=fwd,
                            hit=hit,
                            resolved=1,
                            source=p.get("source", "live")
                        )
                        resolved_count += 1
                except Exception as exc:
                    logger.debug("Error resolving prediction for %s: %s", t, exc)
                    continue

            return {"pending_checked": len(pending), "resolved": resolved_count}
        except Exception as exc:
            logger.warning("Postgres resolve_predictions failed, falling back to SQLite: %s", exc)

    # SQLite fallback
    try:
        with _sqlite_conn() as con:
            pending = [dict(r) for r in con.execute("SELECT * FROM predictions WHERE resolved=0").fetchall()]
        resolved_count = 0
        cache: Dict[str, pd.DataFrame] = {}
        for p in pending:
            t = p["ticker"]
            try:
                if t not in cache:
                    cache[t] = load_stock_fn(t)
                df = cache[t]
                if df is None or len(df) == 0:
                    continue
                as_of_ts = pd.Timestamp(p["as_of"])
                locs = np.flatnonzero(df.index == as_of_ts)
                if len(locs) == 0:
                    locs = np.flatnonzero(df.index <= as_of_ts)
                    if len(locs) == 0:
                        continue
                    idx = locs[-1]
                else:
                    idx = locs[0]

                if idx + horizon < len(df):
                    fwd = float(df.close.iloc[idx + horizon] / df.close.iloc[idx] - 1)
                    hit = int(is_hit(p["regime"], fwd))
                    log_prediction(
                        ticker=t,
                        as_of=p["as_of"],
                        regime=p["regime"],
                        confidence=p["confidence"],
                        fwd_return_20d=fwd,
                        hit=hit,
                        resolved=1,
                        source=p.get("source", "live")
                    )
                    resolved_count += 1
            except Exception:
                continue
        return {"pending_checked": len(pending), "resolved": resolved_count}
    except Exception:
        return {"pending_checked": 0, "resolved": 0}


def log_decision(
    session_id: str,
    ticker: Optional[str],
    action: str,
    indicators: Any,
    note: Optional[str] = None
) -> Dict[str, Any]:
    """Log user investment decision to app.user_decisions or SQLite fallback."""
    ind_json = json.dumps(indicators) if not isinstance(indicators, str) else indicators

    if is_postgres_available() and engine is not None and text is not None:
        try:
            insert_sql = text("""
                INSERT INTO app.user_decisions (session_id, ticker, action, indicators, note, created_at)
                VALUES (:session_id, :ticker, :action, CAST(:indicators AS jsonb), :note, CURRENT_TIMESTAMP)
                RETURNING id;
            """)

            with engine.begin() as conn:
                res = conn.execute(
                    insert_sql,
                    {
                        "session_id": session_id,
                        "ticker": ticker.upper().strip() if ticker else None,
                        "action": action,
                        "indicators": ind_json,
                        "note": note,
                    }
                ).fetchone()
                return {"id": res[0] if res else None}
        except Exception as exc:
            logger.warning("Postgres log_decision failed, falling back to SQLite: %s", exc)

    # SQLite fallback
    try:
        with _sqlite_conn() as con:
            cur = con.execute(
                "INSERT INTO decisions (session_id, ticker, action, indicators, note, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, ticker.upper().strip() if ticker else None, action, ind_json, note, _now())
            )
            return {"id": cur.lastrowid}
    except Exception as exc:
        logger.error("Failed to log decision to SQLite fallback: %s", exc)
        return {"id": None}


def list_decisions(session_id: str) -> List[Dict[str, Any]]:
    """List decisions for a given session from app.user_decisions or SQLite fallback."""
    if is_postgres_available() and engine is not None and text is not None:
        try:
            query = text("""
                SELECT id, session_id, ticker, action, indicators, note, created_at::text
                FROM app.user_decisions
                WHERE session_id = :session_id
                ORDER BY id ASC;
            """)

            with engine.connect() as conn:
                rows = conn.execute(query, {"session_id": session_id}).mappings().all()
                out = []
                for r in rows:
                    d = dict(r)
                    if isinstance(d.get("indicators"), str):
                        try:
                            d["indicators"] = json.loads(d["indicators"])
                        except Exception:
                            pass
                    out.append(d)
                return out
        except Exception as exc:
            logger.warning("Postgres list_decisions failed, falling back to SQLite: %s", exc)

    # SQLite fallback
    try:
        with _sqlite_conn() as con:
            rows = con.execute("SELECT * FROM decisions WHERE session_id = ? ORDER BY id ASC", (session_id,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                if isinstance(d.get("indicators"), str):
                    try:
                        d["indicators"] = json.loads(d["indicators"])
                    except Exception:
                        pass
                out.append(d)
            return out
    except Exception as exc:
        logger.error("Failed to list decisions from SQLite fallback: %s", exc)
        return []

