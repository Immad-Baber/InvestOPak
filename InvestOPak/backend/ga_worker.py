"""Asynchronous Python AI/GA Worker for InvestOPak.

Executes genetic search and backtesting outside of synchronous API requests,
recording runs, trials, strategy configs, and backtest metrics in PostgreSQL
under schema `quant`.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import text

from . import backtest, config, data_loader, ga
from .db.database import engine, is_postgres_available

logger = logging.getLogger("investopak.ga_worker")


def create_optimization_job(
    ticker: str,
    generations: int = 10,
    population_size: int = 20,
    random_seed: int = 42,
    mode: str = "per_stock"
) -> Optional[int]:
    """Create a queued optimization job in quant.optimization_runs."""
    if not is_postgres_available():
        logger.error("PostgreSQL offline; cannot create optimization job")
        return None

    with engine.begin() as conn:
        # 1. Ensure dataset version exists
        dv_id = conn.execute(text("""
            INSERT INTO quant.dataset_versions (dataset_name, data_end_date)
            VALUES ('PSX_Daily_Dataset', CURRENT_DATE)
            ON CONFLICT DO NOTHING
            RETURNING dataset_version_id;
        """)).scalar()

        if not dv_id:
            dv_id = conn.execute(text("""
                SELECT dataset_version_id FROM quant.dataset_versions ORDER BY dataset_version_id DESC LIMIT 1;
            """)).scalar()

        # 2. Get stock_id
        stock_id = conn.execute(text("""
            SELECT stock_id FROM market.stocks WHERE symbol = :symbol;
        """), {"symbol": ticker.upper().strip()}).scalar()

        # 3. Create run in quant.optimization_runs
        run_id = conn.execute(text("""
            INSERT INTO quant.optimization_runs (
                dataset_version_id, optimization_mode, random_seed,
                population_size, generations, objective_config, status, created_at
            )
            VALUES (
                :dvid, :mode, :seed, :pop, :gens,
                '{"metric": "sharpe_ratio", "penalty": "drawdown_turnover"}'::jsonb,
                'queued', CURRENT_TIMESTAMP
            )
            RETURNING optimization_run_id;
        """), {
            "dvid": dv_id,
            "mode": mode,
            "seed": random_seed,
            "pop": population_size,
            "gens": generations,
        }).scalar()

        # 4. Associate stock in quant.optimization_run_stocks
        if stock_id:
            conn.execute(text("""
                INSERT INTO quant.optimization_run_stocks (optimization_run_id, stock_id, stock_role)
                VALUES (:run_id, :stock_id, 'evaluation')
                ON CONFLICT DO NOTHING;
            """), {"run_id": run_id, "stock_id": stock_id})

    return run_id


def run_optimization_worker(optimization_run_id: int) -> Dict[str, Any]:
    """Execute the optimization run synchronously inside a background worker thread."""
    if not is_postgres_available():
        return {"error": "PostgreSQL offline"}

    logger.info("Starting GA optimization worker for run #%d", optimization_run_id)

    # 1. Set status to 'running'
    with engine.begin() as conn:
        run_info = conn.execute(text("""
            UPDATE quant.optimization_runs
            SET status = 'running', started_at = CURRENT_TIMESTAMP
            WHERE optimization_run_id = :run_id
            RETURNING dataset_version_id, optimization_mode, random_seed, population_size, generations;
        """), {"run_id": optimization_run_id}).mappings().first()

        if not run_info:
            logger.error("Run #%d not found", optimization_run_id)
            return {"error": f"Run {optimization_run_id} not found"}

        # Get stock
        stock_info = conn.execute(text("""
            SELECT s.stock_id, s.symbol
            FROM quant.optimization_run_stocks ors
            JOIN market.stocks s ON ors.stock_id = s.stock_id
            WHERE ors.optimization_run_id = :run_id
            LIMIT 1;
        """), {"run_id": optimization_run_id}).mappings().first()

    ticker = stock_info["symbol"] if stock_info else "KSE100"
    stock_id = stock_info["stock_id"] if stock_info else None

    try:
        df = data_loader.load_stock(ticker)
        if df is None or len(df) < ga.MIN_ROWS:
            raise ValueError(f"Insufficient history for {ticker} (need {ga.MIN_ROWS} rows)")

        # Run genetic algorithm
        result = ga.optimize(
            df,
            pop=run_info["population_size"],
            generations=run_info["generations"],
            seed=run_info["random_seed"],
            cost=backtest.DEFAULT_COST
        )

        with engine.begin() as conn:
            # 2. Record best trial in quant.optimization_trials
            best_genome = result.get("best_genome", {})
            best_fitness = result.get("best_fitness", 0.0)

            trial_id = conn.execute(text("""
                INSERT INTO quant.optimization_trials (
                    optimization_run_id, generation, candidate_number,
                    parameters, fitness_score, is_valid
                )
                VALUES (
                    :run_id, :gen, :cand,
                    CAST(:params AS jsonb), :fitness, TRUE
                )
                RETURNING trial_id;
            """), {
                "run_id": optimization_run_id,
                "gen": run_info["generations"],
                "cand": 1,
                "params": json.dumps(best_genome),
                "fitness": float(best_fitness),
            }).scalar()

            # 3. Create strategy configuration (Task 8: must reference trial from same run)
            strat_id = conn.execute(text("""
                INSERT INTO quant.strategy_configs (
                    optimization_run_id, selected_trial_id, stock_id,
                    config_version, parameters
                )
                VALUES (
                    :run_id, :trial_id, :stock_id, 1,
                    CAST(:params AS jsonb)
                )
                RETURNING strategy_config_id;
            """), {
                "run_id": optimization_run_id,
                "trial_id": trial_id,
                "stock_id": stock_id,
                "params": json.dumps(best_genome),
            }).scalar()

            # 4. Record holdout backtest run
            test_metrics = result.get("results", {}).get("ga", {}).get("test", {})
            if test_metrics and stock_id:
                backtest_id = conn.execute(text("""
                    INSERT INTO quant.backtest_runs (
                        strategy_config_id, stock_id, dataset_version_id,
                        period_start, period_end, status, started_at, finished_at
                    )
                    VALUES (
                        :strat_id, :stock_id, :dvid,
                        CAST(:p_start AS date), CAST(:p_end AS date),
                        'completed', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
                    )
                    RETURNING backtest_run_id;
                """), {
                    "strat_id": strat_id,
                    "stock_id": stock_id,
                    "dvid": run_info["dataset_version_id"],
                    # the real holdout period (was hard-coded to "the last year", which was wrong)
                    "p_start": str(result.get("test_start") or result.get("split_date"))[:10],
                    "p_end": str(result.get("test_end") or df.index[-1])[:10],
                }).scalar()

                # Save backtest metrics
                for m_name, m_val in test_metrics.items():
                    if isinstance(m_val, (int, float)):
                        conn.execute(text("""
                            INSERT INTO quant.backtest_metrics (backtest_run_id, metric_name, metric_value)
                            VALUES (:bt_id, :name, :val)
                            ON CONFLICT DO NOTHING;
                        """), {"bt_id": backtest_id, "name": m_name, "val": float(m_val)})

            # 5. Mark optimization run completed
            conn.execute(text("""
                UPDATE quant.optimization_runs
                SET status = 'completed', finished_at = CURRENT_TIMESTAMP
                WHERE optimization_run_id = :run_id;
            """), {"run_id": optimization_run_id})

        logger.info("Optimization run #%d finished successfully", optimization_run_id)
        return {
            "status": "completed",
            "optimization_run_id": optimization_run_id,
            "trial_id": trial_id,
            "strategy_config_id": strat_id,
            "best_fitness": best_fitness,
            "verdict": result.get("verdict")
        }

    except Exception as exc:
        logger.error("Optimization run #%d failed: %s", optimization_run_id, exc)
        with engine.begin() as conn:
            conn.execute(text("""
                UPDATE quant.optimization_runs
                SET status = 'failed', error_message = :err, finished_at = CURRENT_TIMESTAMP
                WHERE optimization_run_id = :run_id;
            """), {"run_id": optimization_run_id, "err": str(exc)})
        return {"status": "failed", "error": str(exc)}
