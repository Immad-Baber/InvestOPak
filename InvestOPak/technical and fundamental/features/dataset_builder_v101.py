"""Module 0 v1.0.1 Supervised Dataset Builder, Target Constructor & Train-Only Preprocessor.

Implements Sections 3, 4, 5, 6, 7, and 8 of the InvestOPak Module 1 specification:
- 20-trading-session forward RAW-PRICE RETURN targets shifted strictly within effective_ticker.
- Discontinuity and trading-suspension window auditing against Module 0 market anomalies.
- Explicit separation of Experiment A (Technical-Only), Experiment B (Fundamental-Only),
  and Experiment C (Combined Technical + Fundamental) feature spaces.
- Common eligible sample cohort for fair A vs B vs C comparison.
- Strict target-leakage rejection guard.
- Train-only preprocessing (sector encoding, median imputation statistics, OOD reference bounds).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from ..config import settings
    from ..data_sources.module0_loader import (
        Module0ReadOnlyLoader,
        assert_strict_pit_integrity,
    )
except (ImportError, ValueError):
    from config import settings
    from data_sources.module0_loader import (
        Module0ReadOnlyLoader,
        assert_strict_pit_integrity,
    )

logger = logging.getLogger("investopak.module1.dataset_builder_v101")


# ---------------------------------------------------------------------------
# Feature Space Definitions (Strictly Causal, Interpretable, Module 0 v1.0.1)
# ---------------------------------------------------------------------------
TECHNICAL_FEATURES_V101: List[str] = [
    # Returns & Momentum (Module 0 validated)
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "momentum_10d",
    # Volatility & Range
    "volatility_20d",
    "atr_14_pct",
    "bb_position",
    "bb_width_pct",
    # Moving Average Distances & Cross-Spreads
    "dist_sma_20_pct",
    "dist_sma_50_pct",
    "dist_sma_200_pct",
    "dist_ema_20_pct",
    "dist_ema_12_pct",
    "dist_ema_26_pct",
    "dist_ema_50_pct",
    "sma_50_200_spread_pct",
    "ema_12_26_spread_pct",
    # Oscillators (scale-normalized)
    "rsi_14",
    "macd_rel_pct",
    "macd_signal_rel_pct",
    "macd_diff_rel_pct",
    # Volume
    "volume_ratio_20d",
    # Strictly Causal KSE-100 Market Index Context (aligned on trading_date)
    "mkt_kse100_ret_5d",
    "mkt_kse100_ret_20d",
    "mkt_kse100_vol_20d",
    "mkt_kse100_dist_sma50_pct",
    "mkt_kse100_dist_sma200_pct",
    "rel_ret_20d_vs_kse100",
]

FUNDAMENTAL_FEATURES_V101: List[str] = [
    # Verified PIT Module 0 v1.0.1 Fundamental Indicators
    "fund_eps",
    "fund_revenue_pkr_millions",
    "fund_net_income_pkr_millions",
    "fund_total_assets_pkr_millions",
    "fund_total_liabilities_pkr_millions",
    "fund_shareholders_equity_pkr_millions",
    "fund_operating_cash_flow_pkr_millions",
    "fund_net_profit_margin_calc",
    "fund_roa_calc",
    "fund_roe_calc",
    "fund_debt_to_assets_calc",
    "fund_ocf_to_net_income_calc",
    "fund_revenue_growth_yoy",
    "fund_earnings_growth_yoy",
    # Strictly PIT Valuation Ratios (from close_t and verified PIT EPS; NaN when invalid)
    "fund_earnings_yield_pct",
    "fund_pe_ratio",
    # Freshness, Loss & Missingness Indicators
    "fund_statement_age_days",
    "fund_is_loss_making",
    "fund_missing_equity",
    "fund_missing_ocf",
    "fund_missing_rev_growth",
    "fund_missing_earn_growth",
    "fund_missing_assets",
    # Sector Context (sector_code fitted strictly on training partition only)
    "is_financial_sector",
    "sector_code",
]

COMBINED_FEATURES_V101: List[str] = TECHNICAL_FEATURES_V101 + FUNDAMENTAL_FEATURES_V101

# Forbidden target/forward columns that must NEVER appear in any feature list
FORBIDDEN_LEAKAGE_COLUMNS: set[str] = {
    "future_close",
    "future_close_20d",
    "forward_close_20d",
    "future_trading_date_20d",
    "target_end_date",
    "target_return_20d_pct",
    "target_20d_ret",
    "future_20_day_return_pct",
    "target_direction",
    "target_direction_code",
    "target_direction_label",
    "future_direction",
    "next_session_open",
    "next_session_close",
    "next_session_date",
    "window_crosses_discontinuity",
    "window_calendar_span_days",
    "exclusion_reason",
    "is_discontinuity_day",
}


def assert_no_target_leakage(feature_names: List[str]) -> None:
    """Reject any feature list containing target or forward-looking columns."""
    offending = [
        f
        for f in feature_names
        if f in FORBIDDEN_LEAKAGE_COLUMNS
        or f.startswith("future_")
        or f.startswith("forward_")
        or f.startswith("target_")
        or f.startswith("next_session_")
    ]
    if offending:
        raise ValueError(
            f"TARGET LEAKAGE DETECTED: Forbidden forward/target columns in feature list: {offending}"
        )


def compute_kse100_market_context(indices_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal KSE-100 market index context features aligned on trading_date."""
    idx = indices_df.copy()
    if "index_symbol" in idx.columns:
        kse = idx[idx["index_symbol"].astype(str).str.upper().str.contains("KSE100|KSE-100", na=False)].copy()
        if not kse.empty:
            idx = kse
    idx["trading_date"] = pd.to_datetime(idx["trading_date"]).dt.strftime("%Y-%m-%d")
    idx = idx.sort_values("trading_date").drop_duplicates(subset=["trading_date"], keep="last").reset_index(drop=True)

    close = pd.to_numeric(idx["close"], errors="coerce")
    ret_1d = close.pct_change()
    sma_50 = close.rolling(50, min_periods=50).mean()
    sma_200 = close.rolling(200, min_periods=200).mean()

    out = pd.DataFrame(
        {
            "trading_date": idx["trading_date"],
            "kse100_close": close,
            "mkt_kse100_ret_5d": close.pct_change(5) * 100.0,
            "mkt_kse100_ret_20d": close.pct_change(20) * 100.0,
            "mkt_kse100_vol_20d": ret_1d.rolling(20, min_periods=20).std() * np.sqrt(252.0) * 100.0,
            "mkt_kse100_dist_sma50_pct": ((close / sma_50) - 1.0) * 100.0,
            "mkt_kse100_dist_sma200_pct": ((close / sma_200) - 1.0) * 100.0,
        }
    )
    return out


def assign_direction_labels(
    returns_pct: pd.Series,
    bearish_threshold: float = settings.BEARISH_THRESHOLD_PCT,
    bullish_threshold: float = settings.BULLISH_THRESHOLD_PCT,
) -> Tuple[pd.Series, pd.Series]:
    """Assign 3-class direction codes (0=BEARISH, 1=SIDEWAYS, 2=BULLISH) and labels."""
    codes = pd.Series(pd.NA, index=returns_pct.index, dtype="Int64")
    labels = pd.Series(pd.NA, index=returns_pct.index, dtype="object")

    valid = returns_pct.notna()
    bear = valid & (returns_pct < bearish_threshold)
    bull = valid & (returns_pct > bullish_threshold)
    side = valid & (~bear) & (~bull)

    codes.loc[bear] = 0
    codes.loc[side] = 1
    codes.loc[bull] = 2

    labels.loc[bear] = "BEARISH"
    labels.loc[side] = "SIDEWAYS"
    labels.loc[bull] = "BULLISH"
    return codes, labels


def _flag_future_window_discontinuity(flag_series: pd.Series, horizon: int) -> pd.Series:
    """Return True if day t OR any day in (t+1 .. t+horizon) has flag_series == True."""
    rev = flag_series.iloc[::-1].astype(int)
    fut_sum = rev.shift(1).rolling(horizon, min_periods=1).sum().fillna(0).iloc[::-1]
    return (fut_sum > 0) | flag_series.astype(bool)


def build_supervised_dataset_v101(
    aligned_df: pd.DataFrame,
    indices_df: pd.DataFrame,
    registry_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    horizon_sessions: int = settings.PREDICTION_HORIZON_DAYS,
    bearish_threshold: float = settings.BEARISH_THRESHOLD_PCT,
    bullish_threshold: float = settings.BULLISH_THRESHOLD_PCT,
    max_staleness_days: int = settings.MAX_FUNDAMENTAL_STALENESS_DAYS,
    max_calendar_span_days: int = settings.MAX_20D_CALENDAR_SPAN_DAYS,
    discontinuity_daily_ret_pct: float = settings.DISCONTINUITY_DAILY_RETURN_PCT,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Construct full enriched supervised panel with targets, discontinuity flags, and cohorts.

    All forward targets are computed strictly within `effective_ticker` (never across ticker
    boundaries) using `horizon_sessions` actual trading sessions.
    """
    assert_strict_pit_integrity(aligned_df)

    df = aligned_df.copy()
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.strftime("%Y-%m-%d")
    df["_td"] = pd.to_datetime(df["trading_date"])
    df = df.sort_values(["effective_ticker", "_td"]).reset_index(drop=True)

    # 1. Attach canonical sector and financial-sector indicator from company registry
    reg = registry_df[["canonical_ticker", "sector_canonical", "is_financial_sector"]].drop_duplicates(
        subset=["canonical_ticker"], keep="first"
    )
    df = df.merge(reg, on="canonical_ticker", how="left")
    df["sector_canonical"] = df["sector_canonical"].fillna("Unknown").astype(str)
    df["is_financial_sector"] = df["is_financial_sector"].fillna(False).astype(float)

    # 2. Merge strictly causal KSE-100 market index context (backward-as-of by trading_date)
    mkt_ctx = compute_kse100_market_context(indices_df)
    mkt_ctx["_mtd"] = pd.to_datetime(mkt_ctx["trading_date"])
    mkt_ctx = mkt_ctx.sort_values("_mtd")
    # Use backward merge_asof on date so days after index end carry at most 5 calendar days (else NaN)
    df_sorted_date = df.sort_values("_td").reset_index(drop=False).rename(columns={"index": "_orig_idx"})
    merged_mkt = pd.merge_asof(
        df_sorted_date,
        mkt_ctx.drop(columns=["trading_date"]),
        left_on="_td",
        right_on="_mtd",
        direction="backward",
        tolerance=pd.Timedelta(days=5),
    )
    df = merged_mkt.sort_values("_orig_idx").drop(columns=["_orig_idx", "_mtd"]).reset_index(drop=True)

    # 3. Engineer scale-normalized causal technical ratios from Module 0 validated technical columns
    close = pd.to_numeric(df["close"], errors="coerce")
    safe_close = close.replace(0.0, np.nan)
    safe_sma200 = pd.to_numeric(df["sma_200"], errors="coerce").replace(0.0, np.nan)
    safe_bb_mid = pd.to_numeric(df["bb_middle"], errors="coerce").replace(0.0, np.nan)

    df["atr_14_pct"] = (pd.to_numeric(df["atr_14"], errors="coerce") / safe_close) * 100.0
    df["bb_width_pct"] = (
        (pd.to_numeric(df["bb_upper"], errors="coerce") - pd.to_numeric(df["bb_lower"], errors="coerce"))
        / safe_bb_mid
    ) * 100.0
    df["dist_ema_12_pct"] = ((close / pd.to_numeric(df["ema_12"], errors="coerce").replace(0.0, np.nan)) - 1.0) * 100.0
    df["dist_ema_26_pct"] = ((close / pd.to_numeric(df["ema_26"], errors="coerce").replace(0.0, np.nan)) - 1.0) * 100.0
    df["dist_ema_50_pct"] = ((close / pd.to_numeric(df["ema_50"], errors="coerce").replace(0.0, np.nan)) - 1.0) * 100.0
    df["sma_50_200_spread_pct"] = (
        (pd.to_numeric(df["sma_50"], errors="coerce") - pd.to_numeric(df["sma_200"], errors="coerce"))
        / safe_sma200
    ) * 100.0
    df["ema_12_26_spread_pct"] = (
        (pd.to_numeric(df["ema_12"], errors="coerce") - pd.to_numeric(df["ema_26"], errors="coerce"))
        / safe_close
    ) * 100.0
    df["macd_rel_pct"] = (pd.to_numeric(df["macd_line"], errors="coerce") / safe_close) * 100.0
    df["macd_signal_rel_pct"] = (pd.to_numeric(df["macd_signal"], errors="coerce") / safe_close) * 100.0
    df["macd_diff_rel_pct"] = (pd.to_numeric(df["macd_diff"], errors="coerce") / safe_close) * 100.0
    # Note: Module 0 ret_20d is in decimal (e.g., 0.05 = +5%), while mkt_kse100_ret_20d is in %
    df["rel_ret_20d_vs_kse100"] = (pd.to_numeric(df["ret_20d"], errors="coerce") * 100.0) - df["mkt_kse100_ret_20d"]

    # 4. Engineer strictly PIT fundamental freshness, valuation, and missingness features
    pred_utc = pd.to_datetime(df["prediction_timestamp"], utc=True)
    fav_utc = pd.to_datetime(df["fund_available_from_timestamp"], utc=True)
    df["fund_statement_age_days"] = (pred_utc - fav_utc).dt.total_seconds() / 86400.0

    # Strict PIT check: age must never be negative
    neg_age = df["fund_statement_age_days"].dropna() < 0
    if neg_age.any():
        raise ValueError(
            f"PIT LEAKAGE: Found {int(neg_age.sum())} negative fundamental statement ages!"
        )

    eps = pd.to_numeric(df["fund_eps"], errors="coerce")
    df["fund_earnings_yield_pct"] = (eps / safe_close) * 100.0
    df["fund_pe_ratio"] = np.where(eps > 0, safe_close / eps, np.nan)
    df["fund_is_loss_making"] = (
        pd.to_numeric(df["fund_net_income_pkr_millions"], errors="coerce") < 0
    ).astype(float)
    df.loc[df["fund_net_income_pkr_millions"].isna(), "fund_is_loss_making"] = np.nan

    df["fund_missing_equity"] = df["fund_shareholders_equity_pkr_millions"].isna().astype(float)
    df["fund_missing_ocf"] = df["fund_operating_cash_flow_pkr_millions"].isna().astype(float)
    df["fund_missing_rev_growth"] = df["fund_revenue_growth_yoy"].isna().astype(float)
    df["fund_missing_earn_growth"] = df["fund_earnings_growth_yoy"].isna().astype(float)
    df["fund_missing_assets"] = df["fund_total_assets_pkr_millions"].isna().astype(float)

    # Placeholder sector_code (populated strictly by TrainOnlyPreprocessor on each split)
    df["sector_code"] = np.nan

    # 5. Compute 20-trading-session forward RAW-PRICE targets strictly grouped by effective_ticker
    df = df.sort_values(["effective_ticker", "_td"]).reset_index(drop=True)
    grp = df.groupby("effective_ticker", sort=False)

    df["daily_ret_pct_audit"] = grp["close"].pct_change() * 100.0
    df["next_session_date"] = grp["trading_date"].shift(-1)
    df["next_session_open"] = grp["open"].shift(-1)
    df["next_session_close"] = grp["close"].shift(-1)

    df["forward_close_20d"] = grp["close"].shift(-horizon_sessions)
    df["target_end_date"] = grp["trading_date"].shift(-horizon_sessions)
    df["_fut_td"] = grp["_td"].shift(-horizon_sessions)
    df["window_calendar_span_days"] = (df["_fut_td"] - df["_td"]).dt.days

    df["target_return_20d_pct"] = ((df["forward_close_20d"] / safe_close) - 1.0) * 100.0
    df["target_price_basis"] = "RAW_PRICE_RETURN"

    codes, labels = assign_direction_labels(
        df["target_return_20d_pct"],
        bearish_threshold=bearish_threshold,
        bullish_threshold=bullish_threshold,
    )
    df["target_direction_code"] = codes
    df["target_direction_label"] = labels

    # 6. Audit price discontinuities & trading suspensions across every 20-session window
    anom = anomalies_df.copy()
    anom["trading_date"] = pd.to_datetime(anom["trading_date"]).dt.strftime("%Y-%m-%d")
    sus_keys = set(
        zip(
            anom.loc[anom["classification"] == "SUSPECTED_ERROR", "ticker"].astype(str),
            anom.loc[anom["classification"] == "SUSPECTED_ERROR", "trading_date"],
        )
    )
    nr_jump = anom[
        (anom["classification"] == "NEEDS_REVIEW")
        & (
            (pd.to_numeric(anom["daily_return_pct"], errors="coerce").abs() > 20.0)
            | (pd.to_numeric(anom["overnight_gap_pct"], errors="coerce").abs() > 20.0)
        )
    ]
    nr_keys = set(zip(nr_jump["ticker"].astype(str), nr_jump["trading_date"]))

    row_keys = list(zip(df["effective_ticker"].astype(str), df["trading_date"]))
    is_sus = pd.Series([k in sus_keys for k in row_keys], index=df.index)
    is_nr = pd.Series([k in nr_keys for k in row_keys], index=df.index)
    is_big_jump = df["daily_ret_pct_audit"].abs() > discontinuity_daily_ret_pct

    df["is_discontinuity_day"] = is_sus | is_nr | is_big_jump
    df["window_crosses_discontinuity"] = df.groupby("effective_ticker", sort=False)[
        "is_discontinuity_day"
    ].transform(lambda s: _flag_future_window_discontinuity(s, horizon_sessions))

    df["window_has_suspension_gap"] = df["window_calendar_span_days"] > max_calendar_span_days

    # Explicit exclusion reason tagging
    has_target = df["target_return_20d_pct"].notna()
    has_w200 = df["is_warmup_complete_200d"] == True
    has_pit = (df["has_verified_pit_fundamental"] == True) & (
        df["fund_statement_age_days"] <= float(max_staleness_days)
    )

    reasons = pd.Series("ELIGIBLE_PRIMARY", index=df.index, dtype="object")
    reasons.loc[~has_target] = "NO_FUTURE_20D_OBSERVATION"
    reasons.loc[has_target & (~has_w200)] = "INCOMPLETE_200D_TECHNICAL_WARMUP"
    reasons.loc[has_target & has_w200 & df["window_crosses_discontinuity"]] = (
        "PRICE_DISCONTINUITY_OR_UNADJUSTED_ACTION_WINDOW"
    )
    reasons.loc[
        has_target & has_w200 & (~df["window_crosses_discontinuity"]) & df["window_has_suspension_gap"]
    ] = "TRADING_SUSPENSION_GAP_GT_60D"
    df["tech_cohort_status"] = reasons

    common_reasons = reasons.copy()
    common_reasons.loc[
        (common_reasons == "ELIGIBLE_PRIMARY") & (df["has_verified_pit_fundamental"] != True)
    ] = "NO_VERIFIED_PIT_FUNDAMENTAL"
    common_reasons.loc[
        (common_reasons == "ELIGIBLE_PRIMARY")
        & (df["has_verified_pit_fundamental"] == True)
        & (df["fund_statement_age_days"] > float(max_staleness_days))
    ] = f"STALE_FUNDAMENTAL_GT_{max_staleness_days}D"
    df["common_cohort_status"] = common_reasons

    # Clean boolean masks
    df["is_eligible_common_clean"] = df["common_cohort_status"] == "ELIGIBLE_PRIMARY"
    df["is_eligible_common_with_flagged"] = has_target & has_w200 & has_pit
    df["is_eligible_full_technical_clean"] = df["tech_cohort_status"] == "ELIGIBLE_PRIMARY"

    # Sort chronologically by trading_date, effective_ticker
    df = df.sort_values(["_td", "effective_ticker"]).drop(columns=["_td", "_fut_td"]).reset_index(drop=True)

    # Verify zero target leakage in all 3 feature lists
    assert_no_target_leakage(TECHNICAL_FEATURES_V101)
    assert_no_target_leakage(FUNDAMENTAL_FEATURES_V101)
    assert_no_target_leakage(COMBINED_FEATURES_V101)

    common_clean = df[df["is_eligible_common_clean"]]
    common_flagged = df[df["is_eligible_common_with_flagged"]]
    full_tech = df[df["is_eligible_full_technical_clean"]]

    audit = {
        "total_panel_rows": int(len(df)),
        "horizon_trading_sessions": int(horizon_sessions),
        "target_price_basis": "RAW_PRICE_RETURN",
        "verified_corporate_action_adjusted_prices": False,
        "thresholds_pct": {"bearish_lt": bearish_threshold, "bullish_gt": bullish_threshold},
        "max_staleness_days": int(max_staleness_days),
        "max_calendar_span_days": int(max_calendar_span_days),
        "discontinuity_daily_return_threshold_pct": float(discontinuity_daily_ret_pct),
        "common_cohort_status_counts": {
            str(k): int(v) for k, v in df["common_cohort_status"].value_counts().to_dict().items()
        },
        "tech_cohort_status_counts": {
            str(k): int(v) for k, v in df["tech_cohort_status"].value_counts().to_dict().items()
        },
        "common_eligible_before_discontinuity_filter": int(len(common_flagged)),
        "common_excluded_discontinuity_or_suspension": int(len(common_flagged) - len(common_clean)),
        "common_clean_rows": int(len(common_clean)),
        "common_clean_tickers": int(common_clean["effective_ticker"].nunique()),
        "common_clean_date_range": [
            str(common_clean["trading_date"].min()),
            str(common_clean["trading_date"].max()),
        ]
        if not common_clean.empty
        else [None, None],
        "common_clean_class_distribution": {
            str(k): int(v)
            for k, v in common_clean["target_direction_label"].value_counts().to_dict().items()
        },
        "full_technical_clean_rows": int(len(full_tech)),
        "full_technical_clean_tickers": int(full_tech["effective_ticker"].nunique()),
        "full_technical_clean_date_range": [
            str(full_tech["trading_date"].min()),
            str(full_tech["trading_date"].max()),
        ]
        if not full_tech.empty
        else [None, None],
    }

    return df, audit


class TrainOnlyPreprocessor:
    """Strictly train-fitted preprocessor (sector encoder, imputation medians, OOD bounds).

    Fits ONLY on training partition data and applies identical frozen parameters to
    validation, test, and live inference inputs. Never peeks at validation or test data.
    """

    def __init__(
        self,
        feature_names: List[str],
        impute_missing: bool = False,
        clip_quantiles: Optional[Tuple[float, float]] = (0.005, 0.995),
    ) -> None:
        assert_no_target_leakage(feature_names)
        self.feature_names = list(feature_names)
        self.impute_missing = bool(impute_missing)
        self.clip_quantiles = clip_quantiles

        self.is_fitted: bool = False
        self.sector_mapping: Dict[str, int] = {}
        self.feature_medians: Dict[str, float] = {}
        self.feature_means: Dict[str, float] = {}
        self.feature_stds: Dict[str, float] = {}
        self.feature_lower_bounds: Dict[str, float] = {}
        self.feature_upper_bounds: Dict[str, float] = {}
        self.training_tickers: List[str] = []
        self.fit_sample_count: int = 0

    def fit(self, train_df: pd.DataFrame) -> "TrainOnlyPreprocessor":
        """Fit all encoding, imputation, clipping, and OOD reference parameters strictly on train_df."""
        if train_df.empty:
            raise ValueError("Cannot fit TrainOnlyPreprocessor on an empty DataFrame.")

        self.fit_sample_count = int(len(train_df))
        if "effective_ticker" in train_df.columns:
            self.training_tickers = sorted(train_df["effective_ticker"].dropna().astype(str).unique().tolist())
        elif "canonical_ticker" in train_df.columns:
            self.training_tickers = sorted(train_df["canonical_ticker"].dropna().astype(str).unique().tolist())

        # 1. Deterministic sector encoding fitted strictly on training sectors
        if "sector_canonical" in train_df.columns:
            sectors = sorted(train_df["sector_canonical"].fillna("Unknown").astype(str).unique().tolist())
            self.sector_mapping = {s: idx for idx, s in enumerate(sectors)}
        else:
            self.sector_mapping = {}

        # Build numeric matrix on train_df to compute train-only stats
        work = self._encode_raw(train_df)

        for col in self.feature_names:
            series = pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            valid = series.dropna()
            if valid.empty:
                self.feature_medians[col] = 0.0
                self.feature_means[col] = 0.0
                self.feature_stds[col] = 1.0
                self.feature_lower_bounds[col] = -1e9
                self.feature_upper_bounds[col] = 1e9
            else:
                med = float(valid.median())
                mean = float(valid.mean())
                std = float(valid.std(ddof=0))
                self.feature_medians[col] = med
                self.feature_means[col] = mean
                self.feature_stds[col] = std if std > 1e-12 else 1.0
                if self.clip_quantiles is not None and not col.startswith("fund_missing_") and col not in (
                    "is_financial_sector",
                    "sector_code",
                    "fund_is_loss_making",
                ):
                    lo = float(valid.quantile(self.clip_quantiles[0]))
                    hi = float(valid.quantile(self.clip_quantiles[1]))
                    self.feature_lower_bounds[col] = lo
                    self.feature_upper_bounds[col] = hi
                else:
                    self.feature_lower_bounds[col] = float(valid.min())
                    self.feature_upper_bounds[col] = float(valid.max())

        self.is_fitted = True
        return self

    def _encode_raw(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col in self.feature_names:
            if col == "sector_code":
                if "sector_canonical" in df.columns:
                    out[col] = (
                        df["sector_canonical"]
                        .fillna("Unknown")
                        .astype(str)
                        .map(self.sector_mapping)
                        .fillna(-1)
                        .astype(float)
                    )
                elif "sector_code" in df.columns:
                    out[col] = pd.to_numeric(df["sector_code"], errors="coerce").fillna(-1.0)
                else:
                    out[col] = -1.0
            elif col in df.columns:
                out[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            else:
                out[col] = np.nan
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform DataFrame using strictly frozen training statistics."""
        if not self.is_fitted:
            raise RuntimeError("TrainOnlyPreprocessor must be fitted on training data before transform().")

        X = self._encode_raw(df)
        for col in self.feature_names:
            if self.clip_quantiles is not None and not col.startswith("fund_missing_") and col not in (
                "is_financial_sector",
                "sector_code",
                "fund_is_loss_making",
            ):
                X[col] = X[col].clip(
                    lower=self.feature_lower_bounds[col],
                    upper=self.feature_upper_bounds[col],
                )
            if self.impute_missing:
                X[col] = X[col].fillna(self.feature_medians[col])
        return X[self.feature_names]

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df)

    def detect_ood_features(self, X_single: pd.DataFrame, z_threshold: float = 4.0) -> List[Dict[str, Any]]:
        """Detect out-of-distribution feature values relative to training distribution."""
        if not self.is_fitted:
            raise RuntimeError("TrainOnlyPreprocessor must be fitted first.")
        raw = self._encode_raw(X_single)
        flagged: List[Dict[str, Any]] = []
        for col in self.feature_names:
            if col.startswith("fund_missing_") or col in ("is_financial_sector", "sector_code", "fund_is_loss_making"):
                continue
            val = raw[col].iloc[0]
            if pd.isna(val):
                continue
            std = self.feature_stds.get(col, 1.0)
            mean = self.feature_means.get(col, 0.0)
            z = abs(float(val) - mean) / std if std > 1e-12 else 0.0
            if z > z_threshold:
                flagged.append(
                    {
                        "feature": col,
                        "value": round(float(val), 4),
                        "train_mean": round(mean, 4),
                        "train_std": round(std, 4),
                        "z_score": round(z, 2),
                    }
                )
        return flagged

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_names": self.feature_names,
            "impute_missing": self.impute_missing,
            "clip_quantiles": list(self.clip_quantiles) if self.clip_quantiles else None,
            "is_fitted": self.is_fitted,
            "fit_sample_count": self.fit_sample_count,
            "sector_mapping": self.sector_mapping,
            "feature_medians": self.feature_medians,
            "feature_means": self.feature_means,
            "feature_stds": self.feature_stds,
            "feature_lower_bounds": self.feature_lower_bounds,
            "feature_upper_bounds": self.feature_upper_bounds,
            "training_tickers": self.training_tickers,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainOnlyPreprocessor":
        cq = tuple(data["clip_quantiles"]) if data.get("clip_quantiles") else None
        obj = cls(
            feature_names=data["feature_names"],
            impute_missing=data.get("impute_missing", False),
            clip_quantiles=cq,
        )
        obj.is_fitted = bool(data.get("is_fitted", True))
        obj.fit_sample_count = int(data.get("fit_sample_count", 0))
        obj.sector_mapping = dict(data.get("sector_mapping", {}))
        obj.feature_medians = dict(data.get("feature_medians", {}))
        obj.feature_means = dict(data.get("feature_means", {}))
        obj.feature_stds = dict(data.get("feature_stds", {}))
        obj.feature_lower_bounds = dict(data.get("feature_lower_bounds", {}))
        obj.feature_upper_bounds = dict(data.get("feature_upper_bounds", {}))
        obj.training_tickers = list(data.get("training_tickers", []))
        return obj
