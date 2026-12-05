"""Central settings for the InvestOPak backend."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent                      # InvestOPak/
FRONTEND_DIR = PROJECT_DIR / "frontend" if (PROJECT_DIR / "frontend").exists() else PROJECT_DIR

# Put your per-stock CSV files here (one file per ticker, e.g. LUCK.csv).
DATA_DIR = Path(os.getenv("STOCK_DATA_DIR", BASE_DIR / "data" / "stocks"))
CACHE_DIR = BASE_DIR / "cache"
DB_PATH = Path(os.getenv("INVESTOPAK_DB", BASE_DIR / "investopak.db"))
DATABASE_URL = os.getenv("DATABASE_URL", None)  # PostgreSQL connection string e.g. postgresql://user:pass@localhost:5432/investopak
# Regime detection
HMM_SEEDS = [0, 1, 2, 3, 4]        # ensemble of 5 HMMs (soft voting)
HMM_STATES = 3                     # bullish / sideways / bearish
HMM_FEATURES = "trend_fast"        # see regime._features: mom5/10/20/60; "trend_scaled" = mom10/20; "legacy" = original
MIN_HISTORY_ROWS = 250             # about one trading year
MIN_REGIME_DAYS = 5                # shorter flips are merged into the neighbouring regime
RETURN_CLIP = 0.15                 # clip daily log-returns (guards against unadjusted splits/bonus issues)

# API
DEFAULT_WINDOW_DAYS = 0         # 0 = full history sent to the chart by default (from inception/scratch)

# Data validation
SYMBOL_PREFIX_STRIP = ("PSX:",)    # "PSX:FFC" is exposed as "FFC"
WARN_EXTREME_PCT = 0.5             # WARN if more than 0.5% of days move more than RETURN_CLIP
WARN_GAP_COUNT = 20                # WARN if more than 20 gaps longer than 10 days
STALE_DAYS = 365                   # WARN if the last row is older than this

# Price store: merged, de-duplicated prices cached on disk (first start builds it, about a minute)
USE_DISK_CACHE = True
# Reports and saved results (GA genomes, regime walk-forward, calibrator). In the repository they live
# in the top-level docs/ folder, one level above InvestOPak/. The old default (InvestOPak/docs) does not
# exist, so the app silently never loaded saved GA genomes or the regime calibrator.
def _default_docs_dir() -> Path:
    for cand in (PROJECT_DIR / "docs", PROJECT_DIR.parent / "docs"):
        if (cand / "ga_results").exists() or (cand / "walkforward").exists():
            return cand
    return PROJECT_DIR.parent / "docs"


DOCS_DIR = Path(os.getenv("INVESTOPAK_DOCS", _default_docs_dir()))

# Full-history charts: per-stock CSVs often start in 2020 while the yearly PSX_20XX_Full_Data.csv files
# hold the same stock back to 2000-2004. When True, load_stock() joins the two (only if they agree on the
# days they share, see data_loader._same_series). Set INVESTOPAK_STITCH_HISTORY=0 to get the old behaviour.
STITCH_YEARLY_HISTORY = os.getenv("INVESTOPAK_STITCH_HISTORY", "1").strip().lower() not in {"0", "false", "no", "off"}

# Tickers whose analysis is computed in the background right after the server starts, so the first
# click on them is instant. Comma separated; empty disables warming (the API still works, just cold).
WARM_TICKERS = [t.strip().upper() for t in os.getenv("INVESTOPAK_WARM_TICKERS", "KSE100,OGDC,HBL,LUCK,ENGRO,SYS").split(",") if t.strip()]

# Feature flag for Module 1 Technical + Fundamental ML Engine (Default False: keeps legacy engine active)
USE_MODULE1_PREDICTIONS = os.getenv("INVESTOPAK_USE_MODULE1", "0").strip().lower() in {"1", "true", "yes", "on"}

# Staging mode flag: forces Module 1 to serve strictly V3 Technical-Only (v3_technical_expanded) for all stocks
MODULE1_STAGING_TECH = os.getenv("INVESTOPAK_MODULE1_STAGING_TECH", "0").strip().lower() in {"1", "true", "yes", "on"}


