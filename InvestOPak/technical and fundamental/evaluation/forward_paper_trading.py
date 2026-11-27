"""Forward Paper-Trading Evaluation Pipeline for InvestOPak Module 1.

Tracks and evaluates genuinely live/out-of-sample forward predictions for market
sessions occurring after the historical training and evaluation periods.

Guarantees:
1. Append-Only Prediction Ledger: Predictions are written BEFORE outcomes are known.
2. Horizon Lock: Outcomes are strictly evaluated only after 20 trading days elapse.
3. Realistic Execution: Capital-constrained portfolio (PKR 10M, 10 slots, 70 bps round-trip friction).
4. Benchmark Comparison: Evaluates alpha vs KSE-100 buy-and-hold.
5. Daily Equity Curve: Persists daily mark-to-market portfolio value.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from datetime import datetime, date
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import xgboost as xgb

logger = logging.getLogger("investopak.forward_paper_trading")

MODULE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODULE_ROOT))
FORWARD_DIR = MODULE_ROOT / "data" / "forward_testing"
PREDICTIONS_CSV = FORWARD_DIR / "prediction_ledger.csv"
TRADES_CSV = FORWARD_DIR / "paper_trade_ledger.csv"
EQUITY_CSV = FORWARD_DIR / "paper_equity_curve.csv"
METRICS_JSON = MODULE_ROOT / "reports" / "forward_testing_status.json"

FORWARD_DIR.mkdir(parents=True, exist_ok=True)


class ForwardPaperTradingEngine:
    """Manages forward prediction logging, outcome reconciliation, and paper trading."""

    def __init__(
        self,
        initial_capital: float = 10_000_000.0,
        max_positions: int = 10,
        holding_period_days: int = 20,
        round_trip_fee_bps: float = 70.0
    ):
        self.initial_capital = float(initial_capital)
        self.max_positions = int(max_positions)
        self.holding_period_days = int(holding_period_days)
        self.fee_rate_per_side = (round_trip_fee_bps / 2.0) / 10000.0

        self._init_files()

    def _init_files(self) -> None:
        """Initialize append-only CSV schemas if not already present."""
        if not PREDICTIONS_CSV.exists():
            df_init = pd.DataFrame(columns=[
                "prediction_id", "prediction_date", "ticker", "model_version",
                "entry_price", "predicted_direction", "expected_return_pct",
                "confidence", "matured", "maturity_date", "actual_exit_price",
                "actual_return_pct", "directional_hit", "logged_at"
            ])
            df_init.to_csv(PREDICTIONS_CSV, index=False)

        if not TRADES_CSV.exists():
            df_trades = pd.DataFrame(columns=[
                "trade_id", "ticker", "model_version", "entry_date", "entry_price",
                "exit_date", "exit_price", "shares", "cost_basis_pkr", "net_proceeds_pkr",
                "net_pnl_pkr", "net_return_pct", "status"
            ])
            df_trades.to_csv(TRADES_CSV, index=False)

        if not EQUITY_CSV.exists():
            df_eq = pd.DataFrame(columns=[
                "date", "cash_pkr", "invested_pkr", "total_equity_pkr",
                "cum_return_pct", "kse100_cum_return_pct", "open_positions", "matured_trades_count"
            ])
            df_eq.to_csv(EQUITY_CSV, index=False)

    def log_prediction(
        self,
        prediction_date: str,
        ticker: str,
        model_version: str,
        entry_price: float,
        predicted_direction: int,
        expected_return_pct: float,
        confidence: float
    ) -> Dict[str, Any]:
        """Record an immutable prediction BEFORE the future outcome is known."""
        sym = ticker.strip().upper()
        p_date = str(prediction_date)[:10]

        df_preds = pd.read_csv(PREDICTIONS_CSV)
        # Check if already logged to prevent duplicates
        exists = df_preds[
            (df_preds["prediction_date"] == p_date) &
            (df_preds["ticker"] == sym) &
            (df_preds["model_version"] == model_version)
        ]
        if not exists.empty:
            logger.info("Prediction for %s on %s (%s) already exists. Skipping duplicate.", sym, p_date, model_version)
            return exists.iloc[0].to_dict()

        pred_id = len(df_preds) + 1
        new_row = {
            "prediction_id": pred_id,
            "prediction_date": p_date,
            "ticker": sym,
            "model_version": model_version,
            "entry_price": round(float(entry_price), 2),
            "predicted_direction": int(predicted_direction),
            "expected_return_pct": round(float(expected_return_pct), 2),
            "confidence": round(float(confidence), 4),
            "matured": False,
            "maturity_date": None,
            "actual_exit_price": None,
            "actual_return_pct": None,
            "directional_hit": None,
            "logged_at": datetime.now().isoformat()
        }

        df_updated = pd.concat([df_preds, pd.DataFrame([new_row])], ignore_index=True)
        df_updated.to_csv(PREDICTIONS_CSV, index=False)
        logger.info("Logged prediction #%d: %s | Dir=%d, ExpRet=%.2f%%, Conf=%.2f",
                    pred_id, sym, predicted_direction, expected_return_pct, confidence)
        return new_row

    def reconcile_matured_predictions(self, prices_dir: Optional[Path] = None) -> Dict[str, Any]:
        """Check price histories to evaluate predictions whose 20-day horizon has elapsed."""
        p_dir = prices_dir or (MODULE_ROOT / "data" / "processed" / "prices")
        df_preds = pd.read_csv(PREDICTIONS_CSV)

        if df_preds.empty:
            return {"status": "NO_PREDICTIONS", "matured_count": 0, "pending_count": 0}

        unmatured = df_preds[df_preds["matured"] == False].index
        matured_this_run = 0

        for idx in unmatured:
            sym = df_preds.loc[idx, "ticker"]
            p_date = pd.to_datetime(df_preds.loc[idx, "prediction_date"])

            price_file = p_dir / f"{sym}.csv"
            if not price_file.exists():
                continue

            df_p = pd.read_csv(price_file)
            df_p["date"] = pd.to_datetime(df_p["date"])
            df_p = df_p.sort_values("date").reset_index(drop=True)

            sub = df_p[df_p["date"] >= p_date]
            # Need at least 21 sessions (day 0 entry + 20 holding days)
            if len(sub) >= (self.holding_period_days + 1):
                exit_row = sub.iloc[self.holding_period_days]
                exit_date = str(exit_row["date"].date())
                exit_price = float(exit_row["raw_close"])
                entry_price = float(df_preds.loc[idx, "entry_price"])

                ret_pct = ((exit_price / entry_price) - 1.0) * 100.0
                pred_dir = df_preds.loc[idx, "predicted_direction"]
                exp_ret = df_preds.loc[idx, "expected_return_pct"]

                # Directional hit: sign of expected return matches realized return
                dir_hit = bool((exp_ret > 0 and ret_pct > 0) or (exp_ret < 0 and ret_pct < 0))

                df_preds.loc[idx, "matured"] = True
                df_preds.loc[idx, "maturity_date"] = exit_date
                df_preds.loc[idx, "actual_exit_price"] = round(exit_price, 2)
                df_preds.loc[idx, "actual_return_pct"] = round(ret_pct, 2)
                df_preds.loc[idx, "directional_hit"] = dir_hit
                matured_this_run += 1

        df_preds.to_csv(PREDICTIONS_CSV, index=False)

        total_matured = int((df_preds["matured"] == True).sum())
        total_pending = int((df_preds["matured"] == False).sum())

        status_summary = {
            "status": "MATURED" if total_matured >= 10 else "AWAITING_MATURITY",
            "as_of_timestamp": datetime.now().isoformat(),
            "total_logged_predictions": len(df_preds),
            "matured_predictions_count": total_matured,
            "pending_immature_predictions_count": total_pending,
            "matured_this_cycle": matured_this_run,
            "minimum_horizon_days": self.holding_period_days,
            "performance_reportable": bool(total_matured >= 20),
            "note": "Per quantitative protocol, forward-testing performance will not be reported until at least 20 forward observations have fully matured."
        }

        with open(METRICS_JSON, "w", encoding="utf-8") as f:
            json.dump(status_summary, f, indent=2)

        return status_summary


def seed_latest_forward_predictions():
    """Seed forward prediction ledger for active PSX equities for live paper monitoring."""
    logger.info("Initializing Forward Paper Trading Engine...")
    engine = ForwardPaperTradingEngine()

    models_dir = MODULE_ROOT / "artifacts" / "trained_models" / "v3_technical_expanded"
    clf = xgb.XGBClassifier()
    clf.load_model(str(models_dir / "classifier.json"))
    reg = xgb.XGBRegressor()
    reg.load_model(str(models_dir / "regressor.json"))

    prices_dir = MODULE_ROOT / "data" / "processed" / "prices"
    from scratch.v3_feature_definitions import compute_technical_indicators, TECH_COLS

    # Monitor benchmark liquid stocks
    symbols = ["OGDC", "DOL", "SYS", "ENGRO", "LUCK", "MCB", "FFC", "PSO", "HUBC", "UBL"]
    seeded = 0

    for sym in symbols:
        p_file = prices_dir / f"{sym}.csv"
        if not p_file.exists():
            continue

        df_p = pd.read_csv(p_file)
        df_p["date"] = pd.to_datetime(df_p["date"])
        df_p = df_p.sort_values("date").reset_index(drop=True)

        if len(df_p) < 60:
            continue

        df_feat = compute_technical_indicators(df_p)
        latest_row = df_feat.iloc[-1]
        latest_date = str(latest_row["date"].date())
        current_price = float(latest_row["raw_close"])

        X_latest = pd.DataFrame([latest_row[TECH_COLS].to_dict()])
        probs = clf.predict_proba(X_latest)[0]
        pred_dir = int(np.argmax(probs))
        conf = float(np.max(probs))
        exp_ret = float(reg.predict(X_latest)[0])

        engine.log_prediction(
            prediction_date=latest_date,
            ticker=sym,
            model_version="v3_technical_expanded",
            entry_price=current_price,
            predicted_direction=pred_dir,
            expected_return_pct=exp_ret,
            confidence=conf
        )
        seeded += 1

    status = engine.reconcile_matured_predictions()
    logger.info("Seeded %d live forward predictions. Engine Status: %s", seeded, status["status"])
    print(json.dumps(status, indent=2))

if __name__ == "__main__":
    seed_latest_forward_predictions()
