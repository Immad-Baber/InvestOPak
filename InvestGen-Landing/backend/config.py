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
DEFAULT_WINDOW_DAYS = 1260         # about 5 trading years sent to the chart by default
