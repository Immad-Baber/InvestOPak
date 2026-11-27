"""Comprehensive audit of PostgreSQL and local module 1 data."""
import sys
from pathlib import Path
module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))
from data_sources.database_connector import ReadOnlyDatabaseConnector
from sqlalchemy import text
import pandas as pd

db = ReadOnlyDatabaseConnector()
with db._engine.connect() as conn:
    # 1. Stocks summary
    stocks_df = pd.read_sql("SELECT stock_id, symbol, company_name, sector, is_active FROM market.stocks", conn)
    print(f"Total stocks in PostgreSQL: {len(stocks_df)}")
    print(f"Active stocks: {stocks_df['is_active'].sum()}, Inactive: {(~stocks_df['is_active']).sum()}")
    print("Sectors count:", stocks_df['sector'].nunique())
    print("Top 10 sectors:\n", stocks_df['sector'].value_counts().head(10))

    # 2. Price bars summary
    pb_summary = conn.execute(text("""
        SELECT 
            count(*) as total_bars,
            count(DISTINCT stock_id) as stocks_with_bars,
            min(bar_date) as min_date,
            max(bar_date) as max_date
        FROM market.price_bars;
    """)).fetchone()
    print(f"\nPrice bars in PostgreSQL: total={pb_summary[0]}, distinct_stocks={pb_summary[1]}, min_date={pb_summary[2]}, max_date={pb_summary[3]}")

    # Top stocks with most price bars
    top_pb = pd.read_sql("""
        SELECT s.symbol, s.company_name, count(p.price_bar_id) as bar_count, min(p.bar_date) as first_bar, max(p.bar_date) as last_bar
        FROM market.price_bars p
        JOIN market.stocks s ON s.stock_id = p.stock_id
        GROUP BY s.symbol, s.company_name
        ORDER BY bar_count DESC
        LIMIT 10;
    """, conn)
    print("\nTop 10 stocks by price bar count:\n", top_pb)

    # 3. Financial statements in PostgreSQL
    fs_summary = conn.execute(text("""
        SELECT 
            count(*) as total_stmts,
            count(DISTINCT stock_id) as stocks_with_stmts,
            min(period_end) as min_period,
            max(period_end) as max_period
        FROM market.financial_statements;
    """)).fetchone()
    print(f"\nFinancial statements in PostgreSQL: total={fs_summary[0]}, distinct_stocks={fs_summary[1]}, min_period={fs_summary[2]}, max_period={fs_summary[3]}")

    fs_stocks = pd.read_sql("""
        SELECT s.symbol, count(f.statement_id) as stmt_count, min(f.period_end) as first_period, max(f.period_end) as last_period,
               count(f.revenue) as with_rev, count(f.operating_cash_flow) as with_ocf
        FROM market.financial_statements f
        JOIN market.stocks s ON s.stock_id = f.stock_id
        GROUP BY s.symbol
        ORDER BY stmt_count DESC;
    """, conn)
    print("\nStocks with financial statements in PostgreSQL:\n", fs_stocks)

    # 4. Ingestion runs & Data sources
    data_sources = pd.read_sql("SELECT * FROM market.data_sources", conn)
    print("\nData sources in PostgreSQL:\n", data_sources)
