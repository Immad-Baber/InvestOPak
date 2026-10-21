InvestGen fixes - drop-in patch (unzip over your project folder, same relative paths)
NOTHING here touches git. No commits, no pushes, no .git folder.

BACKEND  (restart uvicorn after copying)
  backend/data_loader.py  full-history stitching (yearly files + per-stock CSV), fast cached loader
  backend/service.py      /candles payload, single-flight analysis, bounded cache
  backend/main.py         GET /api/stocks/{t}/candles, gzip, blocks /.env /backend/* etc, background warm-up,
                          KSE-100 last-close fallback on /api/market/quote/KSE100
  backend/live_market.py  index-level provider chain (pyPSX -> PSX Data Portal), picks a PSX server that really serves data, PKT market-hours logic
  backend/config.py       INVESTOPAK_STITCH_HISTORY, INVESTOPAK_WARM_TICKERS

FRONTEND
  js/chart-range.js (NEW) shared From/To-year + preset filter, used by every chart below
  js/live-candle.js (NEW) draws the newest session as a live candle (display only, CSVs never written)
  stock-details.html, market-overview.html, dashboard.html, stock-report.html, pattern-terminal.html
  js/dashboard_data.js, js/pattern-terminal.js, js/adaptive-analysis.js, js/live-market.js
  js/calibration-live.js  calibration page finds the backend even when opened from Live Server / another port

SETTINGS (environment / .env, all optional)
  INVESTOPAK_STITCH_HISTORY=0      go back to the old short per-stock history
  INVESTOPAK_INDEX_SOURCE=auto|pypsx|portal|off   (default auto; off = never contact the PSX Data Portal)
  INVESTOPAK_WARM_TICKERS=KSE100,OGDC,...         background pre-computation at startup ("" disables)
  INVESTOPAK_PORTAL_NODES=1.2.3.4                 pin a PSX portal server IP that serves data (optional)

First start builds backend/cache/yearly_history.pkl (about 10 s, once). Later starts load it in under 1 s.
ROTATE your pyPSX keys if this project folder was ever deployed or shared: /.env used to be downloadable.
