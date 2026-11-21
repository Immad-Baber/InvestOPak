"""Phase 3: Target Definition, Future Unlabeled Masking, and Class Distribution Analysis."""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import config as cfg

logger = logging.getLogger("technical_forecasting.targets")


def _window_has_discontinuity(flag_series: pd.Series, horizon: int) -> pd.Series:
    """True if any bar in the forward horizon window [t+1 ... t+h] had a discontinuity."""
    rev = flag_series.iloc[::-1].astype(int)
    fut_sum = rev.shift(1).rolling(horizon, min_periods=1).sum().fillna(0).iloc[::-1]
    return (fut_sum > 0) | flag_series.astype(bool)


def attach_targets(df: pd.DataFrame, horizon: int = 20) -> pd.DataFrame:
    """Attach continuous R20 return and 3-class target direction.
    
    Guarantees:
    - Last 20 observations per stock remain strictly unlabeled (NaN).
    - Windows crossing corporate actions / >25% jumps are flagged as unclean.
    - Calendar spans > 60 days are flagged as unclean.
    """
    logger.info("Phase 3: Attaching 20-session forward targets...")
    work = df.sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True).copy()
    work["_td"] = pd.to_datetime(work["trading_date"])
    grp = work.groupby("effective_ticker", sort=False)
    safe_close = pd.to_numeric(work["close"], errors="coerce").replace(0.0, np.nan)

    fut_close = grp["close"].shift(-horizon)
    fut_td = grp["_td"].shift(-horizon)
    fut_date = grp["trading_date"].shift(-horizon)

    ret_pct = ((fut_close / safe_close) - 1.0) * 100.0
    cal_span = (fut_td - work["_td"]).dt.days
    disc_win = grp["is_discontinuity_bar"].transform(lambda s: _window_has_discontinuity(s, horizon))

    # Classification labels:
    # 0 = Bearish (ret < -3.0%)
    # 1 = Sideways (-3.0% <= ret <= +3.0%)
    # 2 = Bullish (ret > +3.0%)
    cls_labels = pd.Series(np.nan, index=work.index, dtype=float)
    valid_mask = ret_pct.notna()

    cls_labels.loc[valid_mask & (ret_pct < cfg.BEARISH_THRESHOLD_PCT)] = 0.0
    cls_labels.loc[valid_mask & (ret_pct >= cfg.BEARISH_THRESHOLD_PCT) & (ret_pct <= cfg.BULLISH_THRESHOLD_PCT)] = 1.0
    cls_labels.loc[valid_mask & (ret_pct > cfg.BULLISH_THRESHOLD_PCT)] = 2.0

    # Clean target filter: realized return exists, no corporate discontinuity in window, span <= 60 cal days
    is_clean = valid_mask & (~disc_win) & (cal_span <= cfg.MAX_CALENDAR_SPAN_DAYS)

    work[f"target_end_date_{horizon}d"] = fut_date
    work[f"target_ret_{horizon}d_pct"] = ret_pct
    work[f"target_cls_{horizon}d"] = cls_labels
    work[f"target_clean_{horizon}d"] = is_clean

    work = work.drop(columns=["_td"])
    return work


def analyze_target_distributions(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute comprehensive class distributions across complete dataset, tickers, and years."""
    warmup_col = "is_warmup_200d" if "is_warmup_200d" in df.columns else ("is_warmup_200d_v2" if "is_warmup_200d_v2" in df.columns else None)
    if warmup_col:
        warmup_mask = df[warmup_col].fillna(False).astype(bool)
    else:
        warmup_mask = df["dist_sma_200_pct"].notna() if "dist_sma_200_pct" in df.columns else pd.Series(True, index=df.index)

    clean_col = "target_clean_20d" if "target_clean_20d" in df.columns else None
    clean_mask = df[clean_col].fillna(False).astype(bool) if clean_col else pd.Series(True, index=df.index)

    eligible = df[warmup_mask & clean_mask].copy()

    eligible["year"] = pd.to_datetime(eligible["trading_date"]).dt.year
    y = eligible["target_cls_20d"].astype(int).to_numpy()

    total_samples = len(eligible)
    counts = np.bincount(y, minlength=3)
    props = counts / total_samples

    # By year distribution
    year_dist = {}
    for yr, g in eligible.groupby("year"):
        y_yr = g["target_cls_20d"].astype(int).to_numpy()
        cnt_yr = np.bincount(y_yr, minlength=3)
        year_dist[str(yr)] = {
            "samples": len(g),
            "counts": {"bearish": int(cnt_yr[0]), "sideways": int(cnt_yr[1]), "bullish": int(cnt_yr[2])},
            "percentages": {
                "bearish": round(float(cnt_yr[0] / len(g) * 100.0), 2),
                "sideways": round(float(cnt_yr[1] / len(g) * 100.0), 2),
                "bullish": round(float(cnt_yr[2] / len(g) * 100.0), 2),
            },
        }

    # Summary audit
    dist_report = {
        "total_eligible_samples": total_samples,
        "class_counts": {
            "bearish_0": int(counts[0]),
            "sideways_1": int(counts[1]),
            "bullish_2": int(counts[2]),
        },
        "class_shares_pct": {
            "bearish_0": round(float(props[0] * 100.0), 2),
            "sideways_1": round(float(props[1] * 100.0), 2),
            "bullish_2": round(float(props[2] * 100.0), 2),
        },
        "majority_class": "bullish" if counts[2] >= max(counts[0], counts[1]) else ("bearish" if counts[0] >= counts[1] else "sideways"),
        "majority_class_share_pct": round(float(max(props) * 100.0), 2),
        "continuous_target_summary": {
            "mean_ret_pct": round(float(eligible["target_ret_20d_pct"].mean()), 2),
            "median_ret_pct": round(float(eligible["target_ret_20d_pct"].median()), 2),
            "std_ret_pct": round(float(eligible["target_ret_20d_pct"].std()), 2),
            "min_ret_pct": round(float(eligible["target_ret_20d_pct"].min()), 2),
            "max_ret_pct": round(float(eligible["target_ret_20d_pct"].max()), 2),
        },
        "by_year_distribution": year_dist,
    }

    (cfg.REPORTS_DIR / "target_distribution_report.json").write_text(json.dumps(dist_report, indent=2), encoding="utf-8")
    return dist_report
