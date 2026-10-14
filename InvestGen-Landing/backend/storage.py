"""SQLite prediction and human-decision trail with additive, data-preserving migrations."""
from __future__ import annotations
import json, sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from . import config

SCHEMA = '''
CREATE TABLE IF NOT EXISTS predictions (
 id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT NOT NULL, as_of TEXT NOT NULL,
 regime TEXT NOT NULL, confidence REAL NOT NULL, created_at TEXT NOT NULL,
 fwd_return_20d REAL, resolved INTEGER NOT NULL DEFAULT 0, hit INTEGER,
 source TEXT NOT NULL DEFAULT 'live'
);
CREATE TABLE IF NOT EXISTS decisions (
 id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, ticker TEXT,
 action TEXT NOT NULL, indicators TEXT NOT NULL, note TEXT, created_at TEXT NOT NULL
);
'''

@contextmanager
def _conn():
 con=sqlite3.connect(config.DB_PATH); con.row_factory=sqlite3.Row
 try:
  con.executescript(SCHEMA)
  cols={r['name'] for r in con.execute('PRAGMA table_info(predictions)')}
  for name, decl in [('hit','INTEGER'),('source',"TEXT NOT NULL DEFAULT 'live'")]:
   if name not in cols: con.execute(f'ALTER TABLE predictions ADD COLUMN {name} {decl}')
  indexes=list(con.execute("PRAGMA index_list(predictions)"))
  # Legacy uniqueness (ticker, as_of) prevents keeping live and walk-forward records side by side.
  for ix in indexes:
   if ix['unique']:
    names=[r['name'] for r in con.execute(f"PRAGMA index_info('{ix['name']}')")]
    if names == ['ticker','as_of']:
     con.execute('DROP INDEX IF EXISTS ux_predictions_source')
     con.execute('ALTER TABLE predictions RENAME TO predictions_legacy_migrate')
     con.executescript('''CREATE TABLE predictions (
      id INTEGER PRIMARY KEY AUTOINCREMENT,ticker TEXT NOT NULL,as_of TEXT NOT NULL,regime TEXT NOT NULL,
      confidence REAL NOT NULL,created_at TEXT NOT NULL,fwd_return_20d REAL,resolved INTEGER NOT NULL DEFAULT 0,
      hit INTEGER,source TEXT NOT NULL DEFAULT 'live',UNIQUE(ticker,as_of,source));
      INSERT OR IGNORE INTO predictions(id,ticker,as_of,regime,confidence,created_at,fwd_return_20d,resolved,hit,source)
      SELECT id,ticker,as_of,regime,confidence,created_at,fwd_return_20d,resolved,hit,source FROM predictions_legacy_migrate;
      DROP TABLE predictions_legacy_migrate;''')
     break
  con.execute('CREATE UNIQUE INDEX IF NOT EXISTS ux_predictions_source ON predictions(ticker,as_of,source)')
  yield con; con.commit()
 finally: con.close()

def _now(): return datetime.now(timezone.utc).isoformat(timespec='seconds')

def log_prediction(ticker, as_of, regime, confidence, fwd_return_20d=None, hit=None, resolved=0, source='live'):
 with _conn() as con:
  con.execute('''INSERT INTO predictions(ticker,as_of,regime,confidence,created_at,fwd_return_20d,resolved,hit,source)
   VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(ticker,as_of,source) DO UPDATE SET
   regime=excluded.regime,confidence=excluded.confidence,
   fwd_return_20d=COALESCE(excluded.fwd_return_20d,predictions.fwd_return_20d),
   resolved=MAX(predictions.resolved,excluded.resolved),hit=COALESCE(excluded.hit,predictions.hit)''',
   (ticker.upper(),str(as_of),regime,float(confidence),_now(),fwd_return_20d,int(resolved),hit,source))

def list_predictions(ticker=None, limit=200):
 limit=max(1,min(int(limit),5000))
 with _conn() as con:
  rows=con.execute('SELECT * FROM predictions WHERE ticker=? ORDER BY id DESC LIMIT ?',(ticker.upper(),limit)) if ticker else con.execute('SELECT * FROM predictions ORDER BY id DESC LIMIT ?',(limit,))
  return [dict(r) for r in rows.fetchall()]

def list_resolved_predictions(ticker=None, source=None, limit=10000):
 limit=max(1,min(int(limit),50000))
 query='SELECT * FROM predictions WHERE resolved=1 AND hit IS NOT NULL'
 params=[]
 if ticker:
  query+=' AND ticker=?'
  params.append(ticker.upper())
 if source:
  query+=' AND source=?'
  params.append(source)
 query+=' ORDER BY as_of ASC, id ASC LIMIT ?'
 params.append(limit)
 with _conn() as con:
  rows=con.execute(query,params).fetchall()
  return [dict(r) for r in rows]


def resolve_predictions(load_stock_fn=None, horizon=20):
    """Scan unresolved predictions and resolve any where at least `horizon` trading days of future prices exist."""
    import pandas as pd
    import numpy as np
    from .eval_regime import is_hit

    if load_stock_fn is None:
        from . import data_loader
        load_stock_fn = data_loader.load_stock

    with _conn() as con:
        pending = [dict(r) for r in con.execute('SELECT * FROM predictions WHERE resolved=0').fetchall()]

    resolved_count = 0
    cache = {}
    for p in pending:
        t = p['ticker']
        try:
            if t not in cache:
                cache[t] = load_stock_fn(t)
            df = cache[t]
            if df is None or len(df) == 0:
                continue
            as_of_ts = pd.Timestamp(p['as_of'])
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
                hit = int(is_hit(p['regime'], fwd))
                log_prediction(
                    ticker=t,
                    as_of=p['as_of'],
                    regime=p['regime'],
                    confidence=p['confidence'],
                    fwd_return_20d=fwd,
                    hit=hit,
                    resolved=1,
                    source=p.get('source', 'live')
                )
                resolved_count += 1
        except Exception:
            continue
    return {'pending_checked': len(pending), 'resolved': resolved_count}


def log_decision(session_id,ticker,action,indicators,note):
 with _conn() as con:
  cur=con.execute('INSERT INTO decisions(session_id,ticker,action,indicators,note,created_at) VALUES(?,?,?,?,?,?)',(session_id,ticker.upper() if ticker else None,action,json.dumps(indicators),note,_now()))
  return {'id':cur.lastrowid}

def list_decisions(session_id):
 with _conn() as con:
  rows=con.execute('SELECT * FROM decisions WHERE session_id=? ORDER BY id',(session_id,)).fetchall()
  out=[]
  for r in rows:
   d=dict(r); d['indicators']=json.loads(d['indicators']); out.append(d)
  return out
