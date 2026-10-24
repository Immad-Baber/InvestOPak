"""Verification tests for the InvestOPak PostgreSQL 4-Schema Architecture.

Verifies:
- All four schemas: app, market, quant, research
- All table definitions, indexes, and constraints
- Task 8: Cross-run GA trial foreign key isolation
- Task 8: Shared vs per-stock optimization rules
- Price bar envelope constraint integrity
- PostgreSQL live connection and historical price querying
"""
import pytest
from pathlib import Path
sqlalchemy = pytest.importorskip("sqlalchemy", reason="SQLAlchemy is required for database architecture tests")
from sqlalchemy import text
from backend.db import database
from backend.db.database import engine, is_postgres_available
from backend.db.load_historical_data import fetch_stock_prices_from_postgres


def test_schema_file_defines_all_four_schemas_and_tables():
    schema_path = Path(__file__).resolve().parents[1] / "backend" / "db" / "schema.sql"
    assert schema_path.exists(), f"Schema file not found at {schema_path}"
    content = schema_path.read_text(encoding="utf-8")

    # Verify 4 schemas
    for schema_name in ["app", "market", "quant", "research"]:
        assert f"CREATE SCHEMA IF NOT EXISTS {schema_name}" in content

    # Verify core tables across schemas
    expected_tables = [
        # market
        "market.stocks", "market.data_sources", "market.price_bars",
        "market.corporate_actions", "market.financial_statements",
        "market.quote_snapshots", "market.ingestion_runs",
        # app
        "app.users", "app.investment_preferences", "app.watchlists",
        "app.watchlist_items", "app.portfolios", "app.portfolio_transactions",
        "app.documents",
        # quant
        "quant.dataset_versions", "quant.feature_sets", "quant.model_versions",
        "quant.model_evaluations", "quant.optimization_runs", "quant.optimization_run_stocks",
        "quant.optimization_trials", "quant.strategy_configs", "quant.backtest_runs",
        "quant.backtest_metrics", "quant.backtest_trades", "quant.predictions",
        "quant.prediction_outcomes", "quant.regime_predictions", "quant.analysis_runs",
        "quant.analysis_checks",
        # research
        "research.news_sources", "research.news_articles", "research.article_stock_links",
        "research.news_sentiments", "research.document_chunks", "research.analysis_evidence"
    ]

    for tbl in expected_tables:
        assert f"TABLE IF NOT EXISTS {tbl}" in content, f"Table {tbl} not found in schema.sql"


def test_schema_file_trial_isolation_foreign_key():
    schema_path = Path(__file__).resolve().parents[1] / "backend" / "db" / "schema.sql"
    content = schema_path.read_text(encoding="utf-8")

    # Verify Task 8: Cross-run trial selection prevention foreign key
    assert "CONSTRAINT fk_strategy_trial_same_run" in content
    assert "REFERENCES quant.optimization_trials(optimization_run_id, trial_id)" in content


@pytest.mark.skipif(not is_postgres_available(), reason="PostgreSQL offline")
def test_postgres_live_schemas_and_table_counts():
    """Verify that PostgreSQL investopak database contains all 4 schemas and tables."""
    with engine.connect() as conn:
        res = conn.execute(text("""
            SELECT table_schema, count(*)
            FROM information_schema.tables
            WHERE table_schema IN ('app', 'market', 'quant', 'research')
              AND table_type = 'BASE TABLE'
            GROUP BY table_schema
            ORDER BY table_schema;
        """)).fetchall()

        schema_counts = dict(res)
        assert "app" in schema_counts and schema_counts["app"] >= 7
        assert "market" in schema_counts and schema_counts["market"] >= 7
        assert "quant" in schema_counts and schema_counts["quant"] >= 16
        assert "research" in schema_counts and schema_counts["research"] >= 6


@pytest.mark.skipif(not is_postgres_available(), reason="PostgreSQL offline")
def test_task8_cross_run_trial_selection_is_physically_rejected():
    """TASK 8: Verify a strategy configuration CANNOT select a GA trial from a different run."""
    with engine.begin() as conn:
        # Create dataset version for test
        dv_id = conn.execute(text("""
            INSERT INTO quant.dataset_versions (dataset_name)
            VALUES ('test_ds_v1') RETURNING dataset_version_id;
        """)).scalar()

        # Create two separate optimization runs
        run_1 = conn.execute(text("""
            INSERT INTO quant.optimization_runs
                (dataset_version_id, optimization_mode, random_seed, population_size, generations, objective_config)
            VALUES (:dvid, 'shared', 42, 50, 10, '{"metric": "sharpe"}'::jsonb)
            RETURNING optimization_run_id;
        """), {"dvid": dv_id}).scalar()

        run_2 = conn.execute(text("""
            INSERT INTO quant.optimization_runs
                (dataset_version_id, optimization_mode, random_seed, population_size, generations, objective_config)
            VALUES (:dvid, 'per_stock', 99, 50, 10, '{"metric": "sharpe"}'::jsonb)
            RETURNING optimization_run_id;
        """), {"dvid": dv_id}).scalar()

        # Insert Trial 1 belonging to Run 1
        trial_1 = conn.execute(text("""
            INSERT INTO quant.optimization_trials
                (optimization_run_id, generation, candidate_number, parameters, fitness_score)
            VALUES (:run_id, 1, 1, '{"lookback": 20}'::jsonb, 1.85)
            RETURNING trial_id;
        """), {"run_id": run_1}).scalar()

        # VALID: Strategy config for Run 1 referencing Trial 1 from Run 1 -> SUCCEEDS
        strat_valid = conn.execute(text("""
            INSERT INTO quant.strategy_configs
                (optimization_run_id, selected_trial_id, parameters)
            VALUES (:run_id, :trial_id, '{"lookback": 20}'::jsonb)
            RETURNING strategy_config_id;
        """), {"run_id": run_1, "trial_id": trial_1}).scalar()
        assert strat_valid is not None

        # INVALID: Strategy config for Run 2 attempting to reference Trial 1 (belonging to Run 1)
        # MUST raise ForeignKeyViolation / IntegrityError
        from sqlalchemy.exc import IntegrityError
        with pytest.raises(IntegrityError):
            conn.execute(text("""
                INSERT INTO quant.strategy_configs
                    (optimization_run_id, selected_trial_id, parameters)
                VALUES (:run_2, :trial_1, '{"lookback": 20}'::jsonb);
            """), {"run_2": run_2, "trial_1": trial_1})


@pytest.mark.skipif(not is_postgres_available(), reason="PostgreSQL offline")
def test_price_bar_envelope_constraint_rejection():
    """Verify that invalid OHLC envelope (e.g. low > high or open > high) is rejected."""
    from sqlalchemy.exc import IntegrityError

    with engine.connect() as conn:
        stock_id = conn.execute(text("SELECT stock_id FROM market.stocks LIMIT 1")).scalar()
        source_id = conn.execute(text("SELECT source_id FROM market.data_sources LIMIT 1")).scalar()

    assert stock_id and source_id

    # Attempt to insert low > high
    with pytest.raises(IntegrityError):
        with engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO market.price_bars (
                    stock_id, bar_date, series_type, source_id,
                    open_price, high_price, low_price, close_price, volume
                )
                VALUES (:sid, '2099-01-01', 'raw', :src, 100, 90, 110, 95, 1000);
            """), {"sid": stock_id, "src": source_id})


@pytest.mark.skipif(not is_postgres_available(), reason="PostgreSQL offline")
def test_postgres_fetch_historical_bars_kse100():
    """Verify querying real historical PSX data from market.price_bars."""
    df = fetch_stock_prices_from_postgres("KSE100")
    assert df is not None
    assert not df.empty
    assert len(df) > 5000
    assert set(df.columns) == {"open", "high", "low", "close", "volume"}
    assert df.index.name == "date"
    # Verify price bounds
    assert (df["high"] >= df["low"]).all()
    assert (df["close"] > 0).all()
