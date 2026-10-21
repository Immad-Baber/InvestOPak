"""Verification tests for the InvestOPak PostgreSQL Schema & Database Module."""
import re
from pathlib import Path
from backend.db import database

def test_schema_file_exists_and_contains_all_tables():
    schema_path = Path(__file__).resolve().parents[1] / "backend" / "db" / "schema.sql"
    assert schema_path.exists(), f"Schema file not found at {schema_path}"
    
    content = schema_path.read_text(encoding="utf-8")
    
    # 1. Check all 28 expected table definitions
    expected_tables = [
        "stocks", "data_sources", "price_bars", "corporate_actions", "financial_statements",
        "indicator_definitions", "indicator_values", "regime_model_runs", "market_regime_predictions",
        "calibration_models", "calibrated_predictions", "optimization_runs", "optimization_run_stocks",
        "strategy_configs", "backtest_runs", "analysis_runs", "analysis_conflicts", "investment_decisions",
        "news_sources", "news_articles", "article_stock_links", "news_sentiments", "users",
        "investment_preferences", "portfolios", "portfolio_transactions", "watchlists", "watchlist_items"
    ]
    
    for tbl in expected_tables:
        pattern = rf"CREATE\s+TABLE\s+(IF\s+NOT\s+EXISTS\s+)?{tbl}\b"
        assert re.search(pattern, content, re.IGNORECASE), f"Table {tbl} not found in schema.sql"


def test_schema_constraints_and_views():
    schema_path = Path(__file__).resolve().parents[1] / "backend" / "db" / "schema.sql"
    content = schema_path.read_text(encoding="utf-8")
    
    # Price envelope constraint
    assert "chk_price_envelope" in content
    # HMM probability sum constraint
    assert "chk_prob_sum" in content
    # Standard indicator defaults
    assert "rsi" in content
    assert "macd" in content
    assert "KSE100" in content
    # Analytical Views
    assert "v_latest_stock_prices" in content
    assert "v_unresolved_predictions" in content
    assert "v_human_decision_audit" in content


def test_database_module_graceful_fallback():
    # When no active PostgreSQL server is running, helper should safely report offline without crashing
    is_available = database.is_postgres_available()
    assert isinstance(is_available, bool)
