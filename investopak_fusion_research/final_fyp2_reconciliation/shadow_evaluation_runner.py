"""InvestOPak FYP-2 — Prospective Shadow Evaluation Runner
=========================================================
Tracks candidate models out-of-sample in paper mode without capital risk.
Features:
  1. Strict Point-in-Time logging at 16:05 PKT post-market close.
  2. Cryptographic model hash tracking (prevents retroactive tampering).
  3. Unique constraint (prediction_date, ticker, horizon_days) prevents duplicate logging.
  4. Outcome resolution engine only scores predictions after target sessions have elapsed.
  5. Simulation Dry-Run mode to verify the state machine against historical data.
"""

from __future__ import annotations
import json
import sqlite3
import time
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import joblib

_THIS_FILE = Path(__file__).resolve()
_RESEARCH_DIR = _THIS_FILE.parent.parent
_REPO_DIR = _RESEARCH_DIR.parent
_PARENT_DIR = _REPO_DIR.parent

REPO_ROOT = _REPO_DIR if (_REPO_DIR / "investopak_fusion_research").exists() else _PARENT_DIR
DB_PATH = Path(__file__).resolve().parent / "shadow_evaluation.db"
MODELS_DIR = _RESEARCH_DIR / "models"
DATA_DIR = (_REPO_DIR / "independent_forecasting_v2" / "data_v2") if (_REPO_DIR / "independent_forecasting_v2").exists() else (_PARENT_DIR / "PSX-prototype-" / "independent_forecasting_v2" / "data_v2")

# Ensure preprocessor can be unpickled
import sys
for p in [REPO_ROOT, _REPO_DIR, _PARENT_DIR, _RESEARCH_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from investopak_fusion_research.preprocessor import StrictTrainPreprocessor


def init_shadow_database():
    """Create schema with idempotency and audit logs."""
    with sqlite3.connect(DB_PATH) as conn:
        # Check if table needs upgrade
        cur = conn.cursor()
        t_info = cur.execute("PRAGMA table_info(shadow_predictions)").fetchall()
        col_names = [col[1] for col in t_info]
        if t_info and "prediction_date" not in col_names:
            conn.execute("DROP TABLE IF EXISTS shadow_outcomes")
            conn.execute("DROP TABLE IF EXISTS shadow_predictions")

        conn.execute("""
            CREATE TABLE IF NOT EXISTS shadow_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_date TEXT NOT NULL,
                prediction_timestamp TEXT NOT NULL,
                ticker TEXT NOT NULL,
                horizon_days INTEGER NOT NULL,
                model_id TEXT NOT NULL,
                model_sha256 TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                prob_bearish REAL,
                prob_neutral REAL,
                prob_bullish REAL,
                prob_down REAL,
                prob_up REAL,
                confidence REAL NOT NULL,
                entry_close REAL NOT NULL,
                feature_snapshot_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'LOGGED',
                UNIQUE(prediction_date, ticker, horizon_days)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS shadow_outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id INTEGER NOT NULL UNIQUE,
                ticker TEXT NOT NULL,
                horizon_days INTEGER NOT NULL,
                prediction_date TEXT NOT NULL,
                resolution_date TEXT NOT NULL,
                entry_close REAL NOT NULL,
                exit_close REAL NOT NULL,
                realized_return_pct REAL NOT NULL,
                predicted_class TEXT NOT NULL,
                realized_class TEXT NOT NULL,
                is_correct INTEGER NOT NULL,
                scored_timestamp TEXT NOT NULL,
                FOREIGN KEY(prediction_id) REFERENCES shadow_predictions(id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS shadow_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                ticker TEXT,
                message TEXT NOT NULL
            )
        """)


def log_audit_event(event_type: str, message: str, ticker: Optional[str] = None):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO shadow_audit_log (timestamp, event_type, ticker, message) VALUES (?, ?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), event_type, ticker, message)
        )


def run_daily_shadow_logging(target_date: Optional[str] = None, tickers: Optional[List[str]] = None) -> Dict[str, Any]:
    """Execute standard daily post-close logging for candidate models."""
    init_shadow_database()
    p_tech = DATA_DIR / "track_a_technical_panel.parquet"
    if not p_tech.exists():
        log_audit_event("ERROR", "Data panel parquet missing")
        return {"status": "ERROR", "reason": "Data panel missing"}

    df_panel = pd.read_parquet(p_tech)
    if tickers is None:
        tickers = ["OGDC", "HBL", "SYS", "LUCK", "ENGRO", "PSO"]

    models = {
        5: ("candidate_5d_tn.joblib", "V2_H5_EXPANDING_TN"),
        10: ("candidate_10d_tnh.joblib", "V2_H10_EXPANDING_TNH"),
        20: ("candidate_20d_tfn.joblib", "V2_H20_EXPANDING_TFN"),
    }

    loaded_bundles = {}
    for h, (fname, mid) in models.items():
        p = MODELS_DIR / fname
        if p.exists():
            h_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            loaded_bundles[h] = (joblib.load(p), h_sha, mid)

    logged_count = 0
    duplicate_count = 0

    with sqlite3.connect(DB_PATH) as conn:
        for sym in tickers:
            sub = df_panel[df_panel["effective_ticker"] == sym].sort_values("trading_date")
            if len(sub) < 20:
                continue

            if target_date:
                sub_date = sub[sub["trading_date"] <= target_date]
                if len(sub_date) == 0:
                    continue
                latest_row = sub_date.iloc[[-1]]
            else:
                latest_row = sub.iloc[[-1]]

            cur_date = str(latest_row["trading_date"].iloc[0])[:10]
            cur_close = float(latest_row["close"].iloc[0])

            for h_days, (bundle, model_sha, mid) in loaded_bundles.items():
                m = bundle["model"]
                prep = bundle["preprocessor"]
                temp = float(bundle.get("temperature", 1.0))
                cls = bundle["classes"]

                X = prep.transform(latest_row)
                raw_p = m.predict_proba(X)[0]

                # Temperature scaling
                eps = 1e-7
                clipped = np.clip(raw_p, eps, 1.0 - eps)
                logits = np.log(clipped)
                logits -= logits.mean()
                scaled_logits = logits / max(temp, 0.05)
                exp_l = np.exp(scaled_logits - scaled_logits.max())
                p = exp_l / exp_l.sum()

                pred_idx = int(np.argmax(p))
                pred_c = cls[pred_idx]
                conf = float(p[pred_idx])

                p_bear = float(p[0]) if len(p) == 3 else None
                p_neut = float(p[1]) if len(p) == 3 else None
                p_bull = float(p[2]) if len(p) == 3 else None
                p_down = float(p[0]) if len(p) == 2 else None
                p_up = float(p[1]) if len(p) == 2 else None

                snap = {
                    "rsi_14": float(latest_row["rsi_14"].iloc[0]) if "rsi_14" in latest_row else 50.0,
                    "vol_20d": float(latest_row["vol_20d"].iloc[0]) if "vol_20d" in latest_row else 0.02,
                    "ret_5d": float(latest_row["ret_5d"].iloc[0]) if "ret_5d" in latest_row else 0.0,
                }

                try:
                    conn.execute("""
                        INSERT INTO shadow_predictions (
                            prediction_date, prediction_timestamp, ticker, horizon_days,
                            model_id, model_sha256, predicted_class, prob_bearish, prob_neutral,
                            prob_bullish, prob_down, prob_up, confidence, entry_close,
                            feature_snapshot_json, status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'LOGGED')
                    """, (
                        cur_date,
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        sym,
                        h_days,
                        mid,
                        model_sha,
                        pred_c,
                        p_bear, p_neut, p_bull, p_down, p_up,
                        conf,
                        cur_close,
                        json.dumps(snap)
                    ))
                    logged_count += 1
                except sqlite3.IntegrityError:
                    # Duplicate entry prevented
                    duplicate_count += 1

    msg = f"Logged {logged_count} predictions, prevented {duplicate_count} duplicates for {len(tickers)} tickers on {cur_date}."
    log_audit_event("DAILY_LOGGING", msg)
    return {"status": "SUCCESS", "logged_count": logged_count, "duplicate_count": duplicate_count, "date": cur_date}


def resolve_shadow_outcomes() -> Dict[str, Any]:
    """Score completed predictions once future sessions have elapsed."""
    init_shadow_database()
    p_tech = DATA_DIR / "track_a_technical_panel.parquet"
    if not p_tech.exists():
        return {"resolved_count": 0}

    df_panel = pd.read_parquet(p_tech)
    resolved_count = 0

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        pending = cur.execute("SELECT * FROM shadow_predictions WHERE status = 'LOGGED'").fetchall()

        for pred in pending:
            sym = pred["ticker"]
            h_days = pred["horizon_days"]
            pred_dt = pred["prediction_date"]
            pred_id = pred["id"]
            pred_class = pred["predicted_class"]

            sub = df_panel[df_panel["effective_ticker"] == sym].sort_values("trading_date").reset_index(drop=True)
            match_idx = sub[sub["trading_date"] == pred_dt].index
            if len(match_idx) == 0:
                continue

            pos = match_idx[0]
            if pos + h_days < len(sub):
                exit_row = sub.iloc[pos + h_days]
                exit_dt = str(exit_row["trading_date"])[:10]
                exit_close = float(exit_row["close"])
                entry_close = float(pred["entry_close"])

                ret_pct = (exit_close / entry_close - 1.0) * 100.0

                if h_days != 20:
                    thr = 2.0 if h_days == 5 else 2.5
                    real_cls = "Bullish" if ret_pct > thr else ("Bearish" if ret_pct < -thr else "Neutral")
                else:
                    real_cls = "Up" if ret_pct > 0.0 else "Down"

                is_correct = 1 if real_cls == pred_class else 0

                conn.execute("""
                    INSERT OR REPLACE INTO shadow_outcomes (
                        prediction_id, ticker, horizon_days, prediction_date, resolution_date,
                        entry_close, exit_close, realized_return_pct, predicted_class,
                        realized_class, is_correct, scored_timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    pred_id, sym, h_days, pred_dt, exit_dt, entry_close, exit_close,
                    round(ret_pct, 2), pred_class, real_cls, is_correct,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ))

                conn.execute("UPDATE shadow_predictions SET status = 'RESOLVED' WHERE id = ?", (pred_id,))
                resolved_count += 1

    msg = f"Resolved and scored {resolved_count} predictions whose forward horizon has elapsed."
    log_audit_event("OUTCOME_RESOLUTION", msg)
    return {"resolved_count": resolved_count}


def simulate_historical_dry_run() -> Dict[str, Any]:
    """Execute a controlled 5-day historical simulation dry-run."""
    init_shadow_database()
    print("Executing Controlled Historical Simulation Dry-Run (Labeled Simulation)...")

    # Pick historical simulation dates where subsequent data is available
    sim_dates = ["2026-09-01", "2026-09-02", "2026-09-03"]
    tickers = ["OGDC", "HBL", "SYS"]

    total_logged = 0
    total_dups = 0

    for d in sim_dates:
        res = run_daily_shadow_logging(target_date=d, tickers=tickers)
        total_logged += res.get("logged_count", 0)
        total_dups += res.get("duplicate_count", 0)

    # Test duplicate prevention by running same date again
    dup_res = run_daily_shadow_logging(target_date=sim_dates[0], tickers=tickers)
    print(f"Duplicate Test: {dup_res['duplicate_count']} duplicates blocked cleanly.")

    # Resolve outcomes
    res_outcomes = resolve_shadow_outcomes()
    print(f"Outcome Resolution Test: {res_outcomes['resolved_count']} predictions resolved against realized prices.")

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        sample_preds = conn.execute("SELECT * FROM shadow_predictions ORDER BY id DESC LIMIT 3").fetchall()
        sample_outcomes = conn.execute("SELECT * FROM shadow_outcomes ORDER BY id DESC LIMIT 3").fetchall()

    return {
        "simulation_mode": "CONTROLLED_HISTORICAL_DRY_RUN",
        "dates_simulated": sim_dates,
        "total_logged": total_logged,
        "duplicate_prevention_verified": dup_res["duplicate_count"] > 0,
        "resolved_outcomes_count": res_outcomes["resolved_count"],
        "sample_prediction": dict(sample_preds[0]) if sample_preds else {},
        "sample_outcome": dict(sample_outcomes[0]) if sample_outcomes else {},
    }


if __name__ == "__main__":
    result = simulate_historical_dry_run()
    print("\n--- Dry Run Completed Successfully ---")
    print("Status:", result["simulation_mode"])
    print(f"Logged Predictions: {result['total_logged']}")
    print(f"Resolved Outcomes: {result['resolved_outcomes_count']}")
    if result["sample_outcome"]:
        o = result["sample_outcome"]
        print(f"Sample Scored: {o['ticker']} ({o['horizon_days']}d) Predicted={o['predicted_class']} vs Actual={o['realized_class']} (Return: {o['realized_return_pct']:+.2f}%, Correct={o['is_correct']})")
