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
