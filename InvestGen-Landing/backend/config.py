"""Central settings for the InvestOPak backend."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent                      # InvestGen-Landing/ (the static frontend)

# Put your per-stock CSV files here (one file per ticker, e.g. LUCK.csv).
DATA_DIR = Path(os.getenv("STOCK_DATA_DIR", BASE_DIR / "data" / "stocks"))
CACHE_DIR = BASE_DIR / "cache"
DB_PATH = Path(os.getenv("INVESTOPAK_DB", BASE_DIR / "investopak.db"))

# Regime detection
HMM_SEEDS = [0, 1, 2, 3, 4]        # ensemble of 5 HMMs (soft voting)
HMM_STATES = 3                     # bullish / sideways / bearish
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
DOCS_DIR = Path(os.getenv("INVESTOPAK_DOCS", PROJECT_DIR / "docs"))    # reports and saved results
