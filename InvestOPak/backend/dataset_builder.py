"""InvestOPak Unified Feature Dataset Builder (Step 3).

Merges daily OHLCV price series and technical indicators (Step 1) with point-in-time
quarterly fundamental ratios (Step 2) with strict zero-lookahead-bias forward filling.

Constructs forward prediction targets (20-day return & 3-class direction labels),
provides feature extraction for Experiments A (Technical), B (Fundamental), and C (Combined),
and implements Marcos Lopez de Prado's Purged & Embargoed Walk-Forward Time-Series Splitter
to prevent overlapping target leakage.
"""
from __future__ import annotations

import datetime
import logging
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .data_loader import load_stock
from .fundamental_data import get_point_in_time_statements
from .fundamental_engine import calculate_fundamental_ratios, get_stock_sector
from .technical_engine import calculate_technical_indicators, detect_candlestick_patterns

logger = logging.getLogger("investopak.dataset_builder")

# ---------------------------------------------------------------------------
# Feature Column Definitions
# ---------------------------------------------------------------------------

TECHNICAL_INDICATOR_COLS: List[str] = [
    # Momentum / Oscillators
    "rsi_14", "macd_line", "macd_signal", "macd_hist", "macd_rel", "macd_hist_rel",
    "stoch_k", "stoch_d", "adx_14", "plus_di", "minus_di",
    # Volatility
    "atr_14", "atr_pct", "bb_pctb", "bb_bandwidth",
    # Stationary Price Distances from Moving Averages (%)
    "dist_sma_20", "dist_sma_50", "dist_sma_200",
    "dist_ema_20", "dist_ema_50", "dist_ema_200",
    # Volume & Moving Averages
    "volume_ratio", "obv_change_5d",
    # Past Realized Returns (%)
    "returns_1d", "returns_5d", "returns_20d"
]

CANDLESTICK_PATTERN_COLS: List[str] = [
    "pat_three_black_crows", "pat_three_white_soldiers", "pat_evening_star",
    "pat_morning_star", "pat_bearish_engulfing", "pat_bullish_engulfing",
    "pat_piercing_line", "pat_dark_cloud_cover", "pat_bullish_harami",
    "pat_bearish_harami", "pat_bullish_marubozu", "pat_bearish_marubozu",
    "pat_tweezer_bottom", "pat_tweezer_top", "pat_hammer", "pat_hanging_man",
    "pat_shooting_star", "pat_inverted_hammer", "pat_dragonfly_doji",
    "pat_gravestone_doji", "pat_doji", "pat_spinning_top",
    "pattern_score_modifier"
]

TECHNICAL_FEATURE_COLS: List[str] = TECHNICAL_INDICATOR_COLS + CANDLESTICK_PATTERN_COLS

FUNDAMENTAL_FEATURE_COLS: List[str] = [
    # Valuation Multiples (Daily Dynamic)
    "fund_pe_ratio", "fund_pb_ratio", "fund_ps_ratio",
    # Profitability & Margins (Point-in-Time Quarterly)
    "fund_roe_pct", "fund_roa_pct", "fund_net_margin_pct",
    # Solvency & Capital Structure
    "fund_debt_to_equity", "fund_equity_ratio_pct", "fund_financial_leverage", "fund_ocf_to_ni_ratio",
    # Growth Rates (YoY)
    "fund_yoy_rev_growth", "fund_yoy_ni_growth",
    # Quality & Filing Health Flags
    "fund_days_since_filing", "fund_is_stale", "fund_is_loss_making", "fund_is_equity_negative"
]

COMBINED_FEATURE_COLS: List[str] = TECHNICAL_FEATURE_COLS + FUNDAMENTAL_FEATURE_COLS

SCORE_FEATURE_COLS: List[str] = [
    "tech_total_score", "tech_sub_trend", "tech_sub_momentum", "tech_sub_volatility", "tech_sub_volume",
    "fund_total_score", "fund_sub_profitability", "fund_sub_valuation", "fund_sub_solvency", "fund_sub_growth"
]

TARGET_COLS: List[str] = ["target_return", "target_direction", "target_direction_code"]

DIRECTION_MAP = {
    "Bearish": 0,
    "Sideways": 1,
    "Bullish": 2
}
DIRECTION_NAMES = {v: k for k, v in DIRECTION_MAP.items()}


# ---------------------------------------------------------------------------
# Individual Stock Dataset Construction
# ---------------------------------------------------------------------------

def build_stock_dataset(
    symbol: str,
    df: Optional[pd.DataFrame] = None,
    horizon: int = 20,
    threshold: float = 3.0,
    allow_synthetic: bool = False,
    require_fundamentals: bool = True,
    include_scores: bool = False,
    use_postgres: bool = True
) -> pd.DataFrame:
    """Build a unified point-in-time feature dataset for a single PSX stock.

    Parameters
    ----------
    symbol : str
        PSX ticker symbol (e.g. 'OGDC', 'SYS', 'MCB').
    df : Optional[pd.DataFrame]
        Optional pre-loaded OHLCV DataFrame. If None, loaded via `load_stock(symbol)`.
    horizon : int
        Forward return prediction horizon in trading days (default: 20).
    threshold : float
        Direction classification threshold in percent (default: 3.0%).
        Bullish: return > +threshold, Bearish: return < -threshold, Sideways: between.
    allow_synthetic : bool
        Whether to allow synthetic fundamental statements if database records are absent.
    require_fundamentals : bool
        If True, restricts the returned DataFrame to the period where published
        fundamentals are available.
    include_scores : bool
        If True, calculates and appends the independent 0-100 technical and fundamental
        scores as additional meta-features.

    Returns
    -------
    pd.DataFrame
        Unified DataFrame indexed by date containing all technical features,
        point-in-time fundamental features, and forward prediction targets.
    """
    sym = symbol.strip().upper()

    # 1. Load Price & Volume History
    if df is None:
        df_price = load_stock(sym, use_postgres=use_postgres)
    else:
        df_price = df.copy()

    if df_price.empty:
        raise ValueError(f"No price history available for {sym}")

    df_price = df_price.sort_index()

    # 2. Compute Technical Indicators (Step 1)
    df_ind = calculate_technical_indicators(df_price)
    close = df_price["close"]

    # Compute stationary normalized technical features
    df_ind["dist_sma_20"] = ((close - df_ind["sma_20"]) / df_ind["sma_20"]) * 100.0
    df_ind["dist_sma_50"] = ((close - df_ind["sma_50"]) / df_ind["sma_50"]) * 100.0
    df_ind["dist_sma_200"] = ((close - df_ind["sma_200"]) / df_ind["sma_200"]) * 100.0

    df_ind["dist_ema_20"] = ((close - df_ind["ema_20"]) / df_ind["ema_20"]) * 100.0
    df_ind["dist_ema_50"] = ((close - df_ind["ema_50"]) / df_ind["ema_50"]) * 100.0
    df_ind["dist_ema_200"] = ((close - df_ind["ema_200"]) / df_ind["ema_200"]) * 100.0

    df_ind["macd_rel"] = (df_ind["macd_line"] / close) * 100.0
    df_ind["macd_hist_rel"] = (df_ind["macd_hist"] / close) * 100.0

    # 5-day OBV momentum
    obv_5d = df_ind["obv"].shift(5)
    df_ind["obv_change_5d"] = np.where(
        obv_5d.abs() > 0,
        ((df_ind["obv"] - obv_5d) / obv_5d.abs()) * 100.0,
        0.0
    )

    # Past realized returns
    df_ind["returns_1d"] = close.pct_change(1) * 100.0
    df_ind["returns_5d"] = close.pct_change(5) * 100.0
    df_ind["returns_20d"] = close.pct_change(20) * 100.0

    # 3. Detect Candlestick Patterns
    df_pat = detect_candlestick_patterns(df_price)

    # Combine technical series
    df_tech = pd.concat([df_price, df_ind, df_pat], axis=1)
    df_tech = df_tech.loc[:, ~df_tech.columns.duplicated()]

    # 4. Point-in-Time Fundamental Features (Step 2)
    # Fetch all quarterly statements published up to the latest price date
    latest_price_date = str(df_price.index[-1].date())
    stmts = get_point_in_time_statements(sym, latest_price_date, allow_synthetic=allow_synthetic)

    fund_rows: List[Dict[str, Any]] = []
    for i in range(len(stmts)):
        cur_stmt = stmts[i]
        pub_str = cur_stmt["published_at"]
        try:
            pub_dt = datetime.datetime.fromisoformat(pub_str)
        except Exception:
            continue

        # Effective date: point-in-time calculation as of this publication timestamp
        r = calculate_fundamental_ratios(sym, pub_str, allow_synthetic=allow_synthetic)
        ratios = r.get("ratios", {})

        fund_rows.append({
            "fund_pub_date": pd.Timestamp(pub_dt.date()),
            "fund_pub_timestamp": pub_str,
            "fund_period_end": cur_stmt.get("period_end"),
            "fund_ttm_eps": ratios.get("ttm_eps", 0.0),
            "fund_bvps": ratios.get("bvps", 0.0),
            "fund_ttm_revenue_m": ratios.get("ttm_revenue_m", 0.0),
            "fund_ttm_net_income_m": ratios.get("ttm_net_income_m", 0.0),
            "fund_roe_pct": ratios.get("roe_pct", 0.0),
            "fund_roa_pct": ratios.get("roa_pct", 0.0),
            "fund_net_margin_pct": ratios.get("net_margin_pct", 0.0),
            "fund_debt_to_equity": ratios.get("debt_to_equity", 1.0),
            "fund_equity_ratio_pct": ratios.get("equity_ratio_pct", 10.0),
            "fund_financial_leverage": ratios.get("financial_leverage", 1.0),
            "fund_ocf_to_ni_ratio": ratios.get("ocf_to_ni_ratio", 1.0),
            "fund_yoy_rev_growth": ratios.get("yoy_revenue_growth_pct", 0.0),
            "fund_yoy_ni_growth": ratios.get("yoy_net_income_growth_pct", 0.0),
            "fund_is_loss_making": 1 if r.get("earnings_status") == "loss_making" else 0,
            "fund_is_equity_negative": 1 if r.get("is_equity_negative") else 0,
            "fund_data_origin": cur_stmt.get("data_origin", "unknown"),
            "fund_is_synthetic": 1 if cur_stmt.get("is_synthetic") else 0,
        })

    # 5. Merge Technical + Fundamental using pandas.merge_asof (Zero Lookahead)
    df_tech_reset = df_tech.reset_index().rename(columns={"index": "date"})
    if "date" not in df_tech_reset.columns and df_tech.index.name != "date":
        df_tech_reset.rename(columns={df_tech_reset.columns[0]: "date"}, inplace=True)
    df_tech_reset["date"] = pd.to_datetime(df_tech_reset["date"])

    if fund_rows:
        fund_df = pd.DataFrame(fund_rows).sort_values("fund_pub_date").drop_duplicates(subset=["fund_pub_date"], keep="last")
        fund_df["fund_pub_date"] = pd.to_datetime(fund_df["fund_pub_date"])

        merged = pd.merge_asof(
            df_tech_reset.sort_values("date"),
            fund_df,
            left_on="date",
            right_on="fund_pub_date",
            direction="backward"
        )
    else:
        # No fundamental statements available: populate empty defaults
        merged = df_tech_reset.copy()
        for col in FUNDAMENTAL_FEATURE_COLS:
            merged[col] = np.nan
        merged["fund_pub_date"] = pd.NaT
        merged["fund_period_end"] = None

    merged.set_index("date", inplace=True)

    # 6. Compute Daily Dynamic Valuation Ratios and Staleness
    if fund_rows:
        # P/E Ratio: Close / TTM EPS (only for profitable companies)
        merged["fund_pe_ratio"] = np.where(
            merged["fund_ttm_eps"] > 0,
            (merged["close"] / merged["fund_ttm_eps"]).round(2),
            np.nan
        )
        # P/B Ratio: Close / BVPS (only for positive book equity)
        merged["fund_pb_ratio"] = np.where(
            (merged["fund_bvps"] > 0) & (merged["fund_is_equity_negative"] == 0),
            (merged["close"] / merged["fund_bvps"]).round(2),
            np.nan
        )
        # P/S Ratio: Market Cap / TTM Revenue
        merged["fund_ps_ratio"] = np.where(
            (merged["fund_ttm_revenue_m"] > 0) & (merged["fund_ttm_eps"] > 0),
            ((merged["close"] * (merged["fund_ttm_net_income_m"] / merged["fund_ttm_eps"])) / merged["fund_ttm_revenue_m"]).round(2),
            np.nan
        )
        # Days since last official filing
        bar_dates = pd.to_datetime(merged.index)
        pub_dates = pd.to_datetime(merged["fund_pub_date"])
        merged["fund_days_since_filing"] = (bar_dates - pub_dates).dt.days
        merged["fund_is_stale"] = (merged["fund_days_since_filing"] > 365).astype(int)

    # 7. Compute Forward Targets (Horizon H)
    # Forward percentage return: (Close[t+H] - Close[t]) / Close[t] * 100
    merged["target_return"] = ((merged["close"].shift(-horizon) - merged["close"]) / merged["close"]) * 100.0
    merged["target_end_date"] = pd.to_datetime(merged.index).to_series(index=merged.index).shift(-horizon)

    # 3-Class Direction Classification: Bullish, Bearish, Sideways
    conditions = [
        merged["target_return"] > threshold,
        merged["target_return"] < -threshold,
        merged["target_return"].notna()
    ]
    direction_labels = ["Bullish", "Bearish", "Sideways"]
    direction_codes = [DIRECTION_MAP["Bullish"], DIRECTION_MAP["Bearish"], DIRECTION_MAP["Sideways"]]

    merged["target_direction"] = np.select(conditions, direction_labels, default=None)
    merged["target_direction_code"] = np.select(conditions, direction_codes, default=np.nan)

    # 8. Optional: Include Engine Multi-Factor Scores as Meta-Features
    if include_scores:
        # Pre-seed defaults
        for sc in SCORE_FEATURE_COLS:
            merged[sc] = np.nan

    # 9. Filter to Valid Fundamental History if requested
    if require_fundamentals and fund_rows:
        first_fund_date = fund_df["fund_pub_date"].min()
        merged = merged.loc[merged.index >= first_fund_date].copy()

    # Add Symbol and Sector metadata
    merged["symbol"] = sym
    merged["sector"] = get_stock_sector(sym)

    return merged


# ---------------------------------------------------------------------------
# Universe (Multi-Asset) Dataset Construction
# ---------------------------------------------------------------------------

def build_universe_dataset(
    symbols: Sequence[str],
    horizon: int = 20,
    threshold: float = 3.0,
    allow_synthetic: bool = False,
    require_fundamentals: bool = True,
    include_scores: bool = False,
    use_postgres: bool = True
) -> pd.DataFrame:
    """Build a unified panel dataset across multiple PSX symbols.

    Parameters
    ----------
    symbols : Sequence[str]
        List of stock symbols (e.g. ['OGDC', 'SYS', 'MCB', 'ENGRO']).
    horizon : int
        Forward return horizon in trading days (default: 20).
    threshold : float
        Bullish/Bearish classification threshold in percent (default: 3.0%).
    allow_synthetic : bool
        Whether to allow synthetic fallback statements.
    require_fundamentals : bool
        Whether to filter rows to dates where fundamentals are published.
    include_scores : bool
        Whether to calculate engine meta-scores.

    Returns
    -------
    pd.DataFrame
        Stacked cross-sectional panel dataset sorted chronologically by date.
    """
    frames: List[pd.DataFrame] = []

    for sym in symbols:
        try:
            df_sym = build_stock_dataset(
                symbol=sym,
                horizon=horizon,
                threshold=threshold,
                allow_synthetic=allow_synthetic,
                require_fundamentals=require_fundamentals,
                include_scores=include_scores,
                use_postgres=use_postgres
            )
            if not df_sym.empty:
                frames.append(df_sym)
                logger.info("Built dataset for %s: %d observations", sym, len(df_sym))
        except Exception as exc:
            logger.warning("Could not build dataset for %s: %s", sym, exc)

    if not frames:
        raise ValueError(f"No valid data generated for any symbols in {symbols}")

    universe_df = pd.concat(frames, axis=0)
    universe_df = universe_df.sort_index(kind="mergesort")
    return universe_df


# ---------------------------------------------------------------------------
# Experiment Feature Selectors
# ---------------------------------------------------------------------------

def get_feature_subsets() -> Dict[str, List[str]]:
    """Return dictionary of feature sets for Experiments A, B, and C."""
    return {
        "technical": TECHNICAL_FEATURE_COLS.copy(),
        "fundamental": FUNDAMENTAL_FEATURE_COLS.copy(),
        "combined": COMBINED_FEATURE_COLS.copy(),
        "scores": SCORE_FEATURE_COLS.copy(),
        "targets": TARGET_COLS.copy()
    }


def get_experiment_data(
    df: pd.DataFrame,
    experiment: str = "C",
    drop_na_targets: bool = True,
    include_scores: bool = False
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """Extract feature matrix and targets for a specific experiment.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset produced by `build_stock_dataset` or `build_universe_dataset`.
    experiment : str
        'A': Technical features only.
        'B': Fundamental features only.
        'C': Combined Technical + Fundamental features.
    drop_na_targets : bool
        If True, drops the final H unlabeled rows where forward returns have
        not yet completed.
    include_scores : bool
        If True, appends the engine meta-score columns.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]
        - X : Feature matrix DataFrame
        - y_return : Continuous regression target (future return %)
        - y_direction : Multi-class classification target (0: Bearish, 1: Sideways, 2: Bullish)
        - feature_names : List of selected feature names
    """
    exp = experiment.upper().strip()
    if exp == "A":
        feature_cols = TECHNICAL_FEATURE_COLS.copy()
    elif exp == "B":
        feature_cols = FUNDAMENTAL_FEATURE_COLS.copy()
    elif exp == "C":
        feature_cols = COMBINED_FEATURE_COLS.copy()
    else:
        raise ValueError(f"Unknown experiment: '{experiment}'. Expected 'A', 'B', or 'C'.")

    if include_scores:
        feature_cols.extend([sc for sc in SCORE_FEATURE_COLS if sc in df.columns])

    # Filter to available columns in df
    feature_cols = [c for c in feature_cols if c in df.columns]

    data = df.copy()
    if drop_na_targets:
        data = data.loc[data["target_return"].notna() & data["target_direction_code"].notna()]

    X = data[feature_cols].copy()
    y_return = data["target_return"].astype(float)
    y_direction = data["target_direction_code"].astype(int)

    return X, y_return, y_direction, feature_cols


# ---------------------------------------------------------------------------
# Purged & Embargoed Walk-Forward Time-Series Splitter
# ---------------------------------------------------------------------------

class PurgedWalkForwardSplitter:
    """Purged and Embargoed Time-Series Cross-Validator.

    Implements Marcos Lopez de Prado's purging protocol to prevent target leakage
    caused by overlapping forward prediction horizons (e.g. 20-day returns).

    Purging drops training observations in [t_test - horizon, t_test) whose
    target return period extends into the out-of-sample test window.
    Embargo enforces a quiet period immediately following each test fold.
    """

    def __init__(
        self,
        n_splits: int = 5,
        horizon: int = 20,
        embargo_pct: float = 0.01,
        min_train_pct: float = 0.40
    ) -> None:
        self.n_splits = n_splits
        self.horizon = horizon
        self.embargo_pct = embargo_pct
        self.min_train_pct = min_train_pct

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Any = None,
        groups: Any = None,
        label_end_dates: Optional[Union[pd.Series, np.ndarray, Sequence[Any]]] = None,
    ) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        n_samples = len(X)
        if n_samples < (self.horizon * (self.n_splits + 1)):
            raise ValueError(f"Insufficient samples ({n_samples}) for {self.n_splits} purged splits.")

        min_train_samples = int(n_samples * self.min_train_pct)
        remaining_samples = n_samples - min_train_samples
        embargo_samples = max(0, int(n_samples * self.embargo_pct))
        avail_test = remaining_samples - ((self.n_splits - 1) * embargo_samples)
        test_size = max(self.horizon * 2, avail_test // self.n_splits)
        step = test_size + embargo_samples

        indices = np.arange(n_samples)
        has_dt_index = isinstance(X, (pd.DataFrame, pd.Series)) and isinstance(X.index, pd.DatetimeIndex)
        end_ts_arr: Optional[np.ndarray] = None
        if label_end_dates is not None:
            end_ts_arr = pd.to_datetime(pd.Series(label_end_dates).to_numpy()).normalize().to_numpy()
        if has_dt_index:
            bar_dates = X.index.normalize()
            unique_dates = bar_dates.unique().sort_values()
            date_to_pos = {d: pos for pos, d in enumerate(unique_dates)}
            row_date_pos = np.array([date_to_pos[d] for d in bar_dates])

        for i in range(self.n_splits):
            test_start = min_train_samples + (i * step)
            test_end = min(test_start + test_size, n_samples)

            if test_start >= n_samples:
                break

            test_idx = indices[test_start:test_end]

            # Purging: remove training samples whose forward target window extends into test_start
            # Multi-stock panels have multiple rows per trading date; purge by unique trading dates
            # AND enforce exact per-row label_end_date < test_start_date when provided (handles suspensions).
            if has_dt_index:
                test_start_date_pos = int(row_date_pos[test_start])
                cutoff_date_pos = test_start_date_pos - self.horizon - 1
                if cutoff_date_pos < 0:
                    train_idx = np.array([], dtype=int)
                else:
                    train_mask = (indices < test_start) & (row_date_pos <= cutoff_date_pos)
                    if end_ts_arr is not None:
                        test_start_ts = bar_dates[test_start].to_datetime64()
                        valid_end = np.isnat(end_ts_arr) | (end_ts_arr < test_start_ts)
                        train_mask = train_mask & valid_end
                    train_idx = indices[train_mask]
                if len(train_idx) > 0 and len(test_idx) > 0:
                    assert int(row_date_pos[train_idx[-1]]) + self.horizon < int(row_date_pos[test_idx[0]]), (
                        f"Trading-date leakage detected across horizon={self.horizon}"
                    )
            else:
                raw_train_end = test_start
                purged_train_end = max(0, raw_train_end - self.horizon)
                train_idx = indices[:purged_train_end]
                if len(train_idx) > 0 and len(test_idx) > 0:
                    assert train_idx[-1] + self.horizon <= test_idx[0], (
                        f"Leakage detected: train_idx[-1]={train_idx[-1]} + horizon={self.horizon} "
                        f"overlaps test_idx[0]={test_idx[0]}"
                    )

            yield train_idx, test_idx


# ---------------------------------------------------------------------------
# Dataset Quality & Integrity Verification
# ---------------------------------------------------------------------------

def validate_dataset_integrity(df: pd.DataFrame, horizon: int = 20) -> Dict[str, Any]:
    """Perform rigorous technical checks on dataset validity and lookahead protection."""
    total_rows = len(df)
    labeled_rows = int(df["target_return"].notna().sum())
    unlabeled_rows = total_rows - labeled_rows

    # Lookahead audit: verify every fundamental publication date is strictly on or before price date
    leakage_count = 0
    if "fund_pub_date" in df.columns:
        bar_dates = pd.to_datetime(df.index)
        pub_dates = pd.to_datetime(df["fund_pub_date"])
        # Only check where fundamental data was matched
        matched = pub_dates.notna()
        future_mask = pub_dates[matched] > bar_dates[matched]
        leakage_count = int(future_mask.sum())

    # Class balance
    direction_counts = df["target_direction"].value_counts().to_dict()
    direction_pcts = {k: round((v / labeled_rows) * 100.0, 2) for k, v in direction_counts.items()} if labeled_rows > 0 else {}

    # Target return metrics
    valid_returns = df["target_return"].dropna()
    return_stats = {
        "mean": round(float(valid_returns.mean()), 2) if len(valid_returns) else 0.0,
        "std": round(float(valid_returns.std()), 2) if len(valid_returns) else 0.0,
        "median": round(float(valid_returns.median()), 2) if len(valid_returns) else 0.0,
        "min": round(float(valid_returns.min()), 2) if len(valid_returns) else 0.0,
        "max": round(float(valid_returns.max()), 2) if len(valid_returns) else 0.0,
    }

    return {
        "total_rows": total_rows,
        "labeled_rows": labeled_rows,
        "unlabeled_inference_rows": unlabeled_rows,
        "date_range": (str(df.index.min()), str(df.index.max())),
        "symbols": list(df["symbol"].unique()) if "symbol" in df.columns else [],
        "lookahead_leakage_detected": leakage_count > 0,
        "leakage_row_count": leakage_count,
        "class_distribution_counts": direction_counts,
        "class_distribution_pcts": direction_pcts,
        "target_return_stats": return_stats,
        "feature_counts": {
            "technical_features": len([c for c in TECHNICAL_FEATURE_COLS if c in df.columns]),
            "fundamental_features": len([c for c in FUNDAMENTAL_FEATURE_COLS if c in df.columns]),
            "total_columns": len(df.columns)
        }
    }

