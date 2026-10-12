"""Tiny SQLite store.

* predictions : every regime call the system makes is logged with a timestamp. The calibration
                loop (Brier score / ECE, Phase 3) needs this history, and it cannot be created
                retroactively, so we start logging now. fwd_return_20d / resolved are filled later.
* decisions   : the user's accept / reject / modify choices (the human-in-the-loop decision trail).
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    as_of TEXT NOT NULL,
    regime TEXT NOT NULL,
    confidence REAL NOT NULL,
    created_at TEXT NOT NULL,
    fwd_return_20d REAL,
    resolved INTEGER NOT NULL DEFAULT 0,
    UNIQUE (ticker, as_of)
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
def _conn():
    con = sqlite3.connect(config.DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        con.executescript(SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_prediction(ticker: str, as_of: str, regime: str, confidence: float) -> None:
    with _conn() as con:
        con.execute("INSERT OR IGNORE INTO predictions (ticker, as_of, regime, confidence, created_at) VALUES (?,?,?,?,?)",
                    (ticker, as_of, regime, confidence, _now()))


def list_predictions(ticker: str | None = None, limit: int = 200) -> list[dict]:
    with _conn() as con:
        if ticker:
            rows = con.execute("SELECT * FROM predictions WHERE ticker=? ORDER BY id DESC LIMIT ?", (ticker.upper(), limit))
        else:
            rows = con.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows.fetchall()]


def log_decision(session_id: str, ticker: str | None, action: str, indicators: list[str], note: str | None) -> dict:
    with _conn() as con:
        cur = con.execute("INSERT INTO decisions (session_id, ticker, action, indicators, note, created_at) VALUES (?,?,?,?,?,?)",
                          (session_id, ticker, action, json.dumps(indicators), note, _now()))
        return {"id": cur.lastrowid}


def list_decisions(session_id: str) -> list[dict]:
    with _conn() as con:
        rows = con.execute("SELECT * FROM decisions WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["indicators"] = json.loads(d["indicators"])
            out.append(d)
        return out
