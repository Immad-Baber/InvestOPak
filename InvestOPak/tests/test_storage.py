import sqlite3
from backend import config, storage

def test_legacy_predictions_migrate_and_keep_rows(tmp_path, monkeypatch):
 db=tmp_path/'legacy.db'; con=sqlite3.connect(db)
 con.execute('''CREATE TABLE predictions(id INTEGER PRIMARY KEY AUTOINCREMENT,ticker TEXT NOT NULL,as_of TEXT NOT NULL,regime TEXT NOT NULL,confidence REAL NOT NULL,created_at TEXT NOT NULL,fwd_return_20d REAL,resolved INTEGER NOT NULL DEFAULT 0,UNIQUE(ticker,as_of))''')
 con.execute("INSERT INTO predictions(ticker,as_of,regime,confidence,created_at) VALUES('AAA','2024-01-01','Bullish',.7,'2024-01-02T00:00:00+00:00')")
 con.commit();con.close(); monkeypatch.setattr(config,'DB_PATH',db)
 rows=storage.list_predictions('AAA'); assert len(rows)==1 and rows[0]['source']=='live'
 storage.log_prediction('AAA','2024-01-01','Bullish',.7,.04,1,1,'walkforward')
 rows=storage.list_predictions('AAA'); assert len(rows)==2
 assert {r['source'] for r in rows}=={'live','walkforward'}


def test_resolve_predictions_with_synthetic_stock(tmp_path, monkeypatch):
    import pandas as pd
    import numpy as np

    db = tmp_path / 'test_resolve.db'
    monkeypatch.setattr(config, 'DB_PATH', db)

    # 1. Log unresolved predictions: one with sufficient future data, one without
    storage.log_prediction('SYN', '2024-01-01', 'Bullish', 0.8, source='live')
    storage.log_prediction('LATE', '2024-02-15', 'Bearish', 0.75, source='live')

    # 2. Build synthetic daily price series
    dates = pd.date_range('2024-01-01', periods=35, freq='D')
    # SYN price starts at 100 on Jan 1, reaches 110 (+10%) 20 days later
    prices = np.linspace(100, 115, 35)
    df_syn = pd.DataFrame({'close': prices, 'open': prices, 'high': prices, 'low': prices, 'volume': 1000}, index=dates)

    # LATE only has 5 days of data after Feb 15
    late_dates = pd.date_range('2024-02-15', periods=5, freq='D')
    df_late = pd.DataFrame({'close': [50.0]*5, 'open': [50.0]*5, 'high': [50.0]*5, 'low': [50.0]*5, 'volume': 500}, index=late_dates)

    mock_loader = {'SYN': df_syn, 'LATE': df_late}
    res = storage.resolve_predictions(load_stock_fn=lambda t: mock_loader.get(t), horizon=20)

    assert res['pending_checked'] == 2
    assert res['resolved'] == 1

    # SYN should be resolved
    syn_resolved = storage.list_resolved_predictions(ticker='SYN')
    assert len(syn_resolved) == 1
    assert syn_resolved[0]['resolved'] == 1
    assert syn_resolved[0]['hit'] == 1
    assert syn_resolved[0]['fwd_return_20d'] > 0

    # LATE should still be pending
    all_late = storage.list_predictions(ticker='LATE')
    assert len(all_late) == 1
    assert all_late[0]['resolved'] == 0
    assert all_late[0]['hit'] is None

