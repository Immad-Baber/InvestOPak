"""Walk-forward ablation: does fusing technical + fundamental + news features improve 20-day forecasts?

Run from the InvestOPak folder:
    python -m evaluation.fusion_ablation
    python -m evaluation.fusion_ablation --first-test-year 2018 --out docs/fusion_ablation.json

WHY THIS DESIGN (for the viva)
------------------------------
* Target: target_cls_20d from the panels (0 = return < -3%, 1 = within +/-3%, 2 = > +3%).
* Walk-forward by calendar year: each test year is predicted by a model trained only on
  earlier data. Training stops 31 calendar days before the test year because a 20-trading-day
  label from late December would otherwise overlap the test period (label leakage).
* class_weight="balanced": without it a model can score ~40% "accuracy" by always predicting
  the biggest class. Macro-F1, balanced accuracy, MCC, and per-class recall are therefore the
  headline metrics, not accuracy alone.
* Explicit feature whitelist (#22) for fundamentals + 2022+ verified PIT cohort support (#21).
* Exact target_end_date purging (#27): training stops strictly when target_end_date_20d < test_year.
* Same model, same rows, same folds for every feature set, so differences come from the
  features alone. A feature set "helps" only if it wins in most years, not just on average.
* Excluded from features: raw price levels (non-stationary), anything containing "target",
  "fwd" or "end_date" (future information), and identifiers.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "backend" / "data"
KEYS = ["effective_ticker", "trading_date"]
TARGET = "target_cls_20d"
# Price levels and calendar flags are not predictive signals (levels are non-stationary).
EXCLUDE_TECH = {
    "open", "high", "low", "close", "volume", "adj_factor", "adj_close", "raw_close", "verified_adj_close",
    "kse100_close", "is_weekend", "non_calendar_day_flag", "is_verified_psx_trading_day", "is_flat_ohlc",
    "is_discontinuity_bar", "is_warmup_200d_v2",
}
FUTURE_MARKERS = ("target", "fwd", "end_date", "future")

# Explicit verified PIT fundamental feature whitelist (#22 — replaces fragile prefix globbing)
FUNDAMENTAL_FEATURE_WHITELIST: List[str] = [
    "fund_pe_ratio", "fund_earnings_yield_pct", "fund_roe_v2", "fund_roa_v2",
    "fund_net_profit_margin_v2", "fund_operating_margin_v2", "fund_gross_margin_v2",
    "fund_is_loss_making", "is_financial_sector",
    "fund_debt_to_equity_v2", "fund_debt_to_assets_v2", "fund_equity_ratio_v2",
    "fund_ocf_to_net_income_v2", "fund_ocf_to_liabilities_v2", "fund_fcf_to_revenue_v2",
    "fund_revenue_growth_yoy", "fund_earnings_growth_yoy",
    "fund_statement_age_days", "has_verified_pit_fundamental",
]
FUNDAMENTAL_VERIFIED_MIN_DATE = "2022-01-01"


def _numeric_features(df: pd.DataFrame, prefix_ok, exclude=()) -> List[str]:
    cols = []
    for c in df.columns:
        if c in KEYS or c in exclude or any(m in c for m in FUTURE_MARKERS):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            if prefix_ok(c):
                cols.append(c)
    return cols


def load_panel(min_date: str) -> tuple:
    a = pd.read_parquet(DATA / "track_a_technical_panel.parquet")
    b = pd.read_parquet(DATA / "track_b_fundamental_panel.parquet")
    # Corrected news panel (scripts/news_pipeline/build_news_panel_v2.py) when built; the old panel's
    # company links were wrong (e.g. 166 articles linked to SYS where 4 are about Systems Ltd).
    v2 = DATA / "track_c_news_panel_v2.parquet"
    c = pd.read_parquet(v2 if v2.exists() else DATA / "track_c_news_panel.parquet")
    tech = _numeric_features(a, lambda _c: True, EXCLUDE_TECH)
    fund = [col for col in FUNDAMENTAL_FEATURE_WHITELIST if col in b.columns]
    news = _numeric_features(c, lambda col: col.startswith(("news_mkt_", "news_sec_", "news_comp_"))) if v2.exists() \
        else _numeric_features(c, lambda col: col.startswith("news_"))
    end_cols = ["target_end_date_20d"] if "target_end_date_20d" in a.columns else []
    base = a[KEYS + [TARGET, "target_clean_20d", "is_discontinuity_bar"] + end_cols + tech]
    fund_merge_cols = [c for c in fund if c not in base.columns]
    df = (base.merge(b[KEYS + fund_merge_cols], on=KEYS, how="left")
              .merge(c[KEYS + news], on=KEYS, how="left"))
    df["trading_date"] = pd.to_datetime(df["trading_date"])
    if "target_end_date_20d" in df.columns:
        df["target_end_date_20d"] = pd.to_datetime(df["target_end_date_20d"], errors="coerce")
    df = df[(df["trading_date"] >= min_date) & df[TARGET].notna()
            & df["target_clean_20d"].fillna(False).astype(bool) & ~df["is_discontinuity_bar"].fillna(False).astype(bool)]
    df[TARGET] = df[TARGET].astype(int)
    for col in dict.fromkeys(tech + fund + news):  # booleans/nullable ints -> float so missing values are NaN
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    return df.reset_index(drop=True), {"technical": tech, "fundamental": fund, "news": news}


def run(first_test_year: int, min_date: str, seed: int = 42, last_test_year: int = 9999) -> Dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef

    df, groups = load_panel(min_date)
    sets = {
        "technical": groups["technical"],
        "technical+fundamental": groups["technical"] + groups["fundamental"],
        "technical+news": groups["technical"] + groups["news"],
        "technical+fundamental+news": groups["technical"] + groups["fundamental"] + groups["news"],
        "fundamental_only": groups["fundamental"],
        "news_only": groups["news"],
    }
    years = sorted(y for y in df["trading_date"].dt.year.unique() if first_test_year <= y <= last_test_year)
    out: Dict = {"rows": int(len(df)), "min_date": min_date,
                 "fundamental_verified_pit_window_note": (
                     "Verified PIT fundamental coverage >=82% begins 2022-01-01; pre-2022 folds have sparse fundamentals (#21)."
                     if min_date < FUNDAMENTAL_VERIFIED_MIN_DATE else "Restricted to verified 2022+ PIT fundamental window (#21)."
                 ),
                 "n_features": {k: len(v) for k, v in sets.items()},
                 "class_share": df[TARGET].value_counts(normalize=True).round(4).sort_index().to_dict(),
                 "folds": []}
    for year in years:
        year_start = pd.Timestamp(year=year, month=1, day=1)
        if "target_end_date_20d" in df.columns and df["target_end_date_20d"].notna().any():
            # Strict target-window purging (#27): every training label must resolve strictly before test year starts
            train = df[(df["trading_date"] < year_start) & (df["target_end_date_20d"] < year_start)]
            if not train.empty:
                assert train["target_end_date_20d"].max() < year_start, "Train target window overlaps test year!"
        else:
            train = df[df["trading_date"] < year_start - pd.Timedelta(days=31)]
        test = df[df["trading_date"].dt.year == year]
        if len(train) < 5000 or len(test) < 500:
            continue
        fold = {"test_year": int(year), "n_train": int(len(train)), "n_test": int(len(test))}
        majority = int(train[TARGET].mode()[0])
        y = test[TARGET].to_numpy()
        fold["majority_class"] = {"accuracy": round(float((y == majority).mean()), 4),
                                  "macro_f1": round(float(f1_score(y, np.full_like(y, majority), average="macro")), 4),
                                  "balanced_accuracy": 0.3333,
                                  "mcc": 0.0}
        for name, feats in sets.items():
            t0 = time.time()
            # Drop features with no variation in THIS fold's training data (e.g. news columns that
            # are all-empty in early years). Decided on training rows only, so no test information leaks.
            feats = [f for f in feats if train[f].nunique(dropna=True) > 1]
            if not feats:
                fold[name] = {"n_features_used": 0, "accuracy": 0.0, "macro_f1": 0.0,
                              "balanced_accuracy": 0.0, "mcc": 0.0, "per_class_recall": {}, "fit_seconds": 0.0}
                continue
            model = HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                l2_regularization=1.0, class_weight="balanced", random_state=seed)
            model.fit(train[feats], train[TARGET])
            pred = model.predict(test[feats])
            per_rec = {
                lbl: round(float((pred[y == idx] == idx).mean()), 4) if (y == idx).any() else 0.0
                for idx, lbl in [(0, "BEARISH"), (1, "SIDEWAYS"), (2, "BULLISH")]
            }
            fold[name] = {"n_features_used": len(feats), "accuracy": round(float(accuracy_score(y, pred)), 4),
                          "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
                          "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
                          "mcc": round(float(matthews_corrcoef(y, pred)), 4),
                          "per_class_recall": per_rec,
                          "fit_seconds": round(time.time() - t0, 1)}
        out["folds"].append(fold)
        print(f"{year}: " + " | ".join(f"{k} {fold[k]['macro_f1']:.3f}" for k in ["majority_class", *sets]), flush=True)

    summary = {}
    for name in ["majority_class", *sets]:
        vals = [f[name]["macro_f1"] for f in out["folds"]]
        bal = [f[name]["balanced_accuracy"] for f in out["folds"]]
        mccs = [f[name].get("mcc", 0.0) for f in out["folds"]]
        summary[name] = {"mean_macro_f1": round(float(np.mean(vals)), 4), "std_macro_f1": round(float(np.std(vals)), 4),
                         "mean_balanced_accuracy": round(float(np.mean(bal)), 4),
                         "mean_mcc": round(float(np.mean(mccs)), 4)}
    for name in sets:
        if name == "technical":
            continue
        diffs = [f[name]["macro_f1"] - f["technical"]["macro_f1"] for f in out["folds"]]
        summary[name]["vs_technical_mean_diff"] = round(float(np.mean(diffs)), 4)
        summary[name]["years_better_than_technical"] = f"{sum(d > 0 for d in diffs)}/{len(diffs)}"
    out["summary"] = summary
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-test-year", type=int, default=2018)
    ap.add_argument("--last-test-year", type=int, default=9999, help="run a subset of years (e.g. on a slow PC)")
    ap.add_argument("--min-date", default="2010-01-01")
    ap.add_argument("--out", type=Path, default=Path("fusion_ablation_results.json"))
    a = ap.parse_args()
    res = run(a.first_test_year, a.min_date, last_test_year=a.last_test_year)
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res["summary"], indent=2))
