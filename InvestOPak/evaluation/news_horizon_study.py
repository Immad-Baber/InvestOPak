"""Does (corrected) news sentiment add to the technical baseline, and at WHICH horizon?

Run from the InvestOPak folder (after scripts.news_pipeline.build_news_panel_v2):
    python -m evaluation.news_horizon_study --stage select     # A: choose family/leaf on 2020 validation
    python -m evaluation.news_horizon_study --stage models     # B: HGB vs LightGBM vs CatBoost
    python -m evaluation.news_horizon_study --stage main       # C: 1/3/5/10/20d x absolute/excess x feature sets
    python -m evaluation.news_horizon_study --stage fund       # D: fundamentals diagnostics (2022+)

DESIGN (review items 13, 17-29)
-------------------------------
* Horizons 1, 3, 5, 10 and 20 trading days, each with its OWN technical-only baseline: sentiment
  that matters for tomorrow is not assumed to matter a month later (item 23).
* Two targets: absolute return and return in excess of the KSE-100 over the same days, which
  isolates company-specific moves that company news could explain (item 25).
* Classes: down / flat / up with a band of +/- 0.67*sqrt(h) %, i.e. +/-3% at 20 days (the old target)
  scaled to shorter horizons (+/-0.67% at 1 day), so every horizon has a comparable "flat" class.
* Walk-forward by test year 2021-2026. A training row is used only if its target END DATE is before
  1 January of the test year: the purge follows the actual label window, not a fixed calendar gap
  (item 27).
* Every hyper-parameter (model family, min_samples_leaf 20/50/100/200, CatBoost depth) is chosen on
  a 2020 VALIDATION year whose labels end before 2021; test years are never used for choices
  (items 13, 18, 19, 26).
* Explicit feature whitelists, written into the results (item 22); news features come from
  track_c_news_panel_v2 (corrected mappings, PSX-hours timing, no-news flags; items 17, 24, 28).
* Metrics: macro-F1, balanced accuracy, MCC, per-class recall, accuracy (item 29), plus a
  20-day date-block bootstrap 95% CI for "news minus technical" macro-F1 on pooled test rows.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             recall_score)

# The 52 technical + market columns used by the candidate models (no fundamentals/news).
TECH_FEATURES: List[str] = [
    "daily_ret_pct_v2", "kse100_ret_1d", "mkt_kse100_ret_5d", "mkt_kse100_ret_20d", "mkt_kse100_ret_60d",
    "mkt_kse100_dist_sma50_pct", "mkt_kse100_dist_sma200_pct", "mkt_kse100_vol_20d", "ret_1d", "ret_5d",
    "ret_10d", "ret_20d", "ret_60d", "ret_120d", "dist_sma_10_pct", "dist_sma_20_pct", "dist_sma_50_pct",
    "dist_sma_100_pct", "dist_sma_200_pct", "dist_ema_12_pct", "dist_ema_26_pct", "dist_ema_50_pct",
    "sma_20_slope_5d_pct", "sma_50_200_spread_pct", "ema_12_26_spread_pct", "macd_rel_pct",
    "macd_signal_rel_pct", "macd_diff_rel_pct", "rsi_14", "roc_10d", "stoch_k_14", "stoch_d_3",
    "close_pct_rank_60d", "close_pct_rank_200d", "vol_10d", "vol_20d", "vol_60d", "vol_ratio_10_60",
    "downside_vol_20d", "atr_14_pct", "bb_position", "bb_width_pct", "hl_range_pct", "rel_vol_20d",
    "rel_vol_60d", "obv_slope_20d", "vol_momentum_5_20", "vol_std_20d_ratio", "rel_ret_20d_vs_kse100",
    "rel_ret_60d_vs_kse100", "rolling_beta_60d", "mkt_breadth_above_sma50",
]

DATA = Path(__file__).resolve().parents[1] / "backend" / "data"
OUT = Path(__file__).resolve().parent / "results"
CACHE = Path("/tmp/news_horizon_dataset.parquet") if Path("/tmp").exists() else OUT / "_cache.parquet"
HORIZONS = (1, 3, 5, 10, 20)
TARGETS = ("abs", "excess")
TEST_YEARS = range(2021, 2027)
VAL_YEAR = 2020
SEED = 42
BAND_K = 3.0 / np.sqrt(20)                 # +/-3% at 20 days
LEAVES = (20, 50, 100, 200)
CAT_DEPTHS = (4, 6, 8)


# -----------------------------------------------------------------------------
# Data: targets for every horizon + technical + news features
# -----------------------------------------------------------------------------

def news_feature_groups(cols: List[str]) -> Dict[str, List[str]]:
    news = [c for c in cols if c.startswith("news_")]
    return {"market": [c for c in news if c.startswith("news_mkt_")],
            "sector": [c for c in news if c.startswith("news_sec_")],
            "company": [c for c in news if c.startswith("news_comp_")]}


def build_dataset() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    a = pd.read_parquet(DATA / "track_a_technical_panel.parquet",
                        columns=["effective_ticker", "trading_date", "adj_close", "kse100_close",
                                 "is_discontinuity_bar"] + TECH_FEATURES)
    a["trading_date"] = pd.to_datetime(a["trading_date"])
    a = a.sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)
    for c in TECH_FEATURES:
        a[c] = pd.to_numeric(a[c], errors="coerce").astype("float32")
    g = a.groupby("effective_ticker", sort=False)
    a["_disc"] = a["is_discontinuity_bar"].fillna(False).astype(float)
    # KSE-100 forward return on the market calendar
    kse = a.drop_duplicates("trading_date").set_index("trading_date")["kse100_close"].sort_index().dropna()
    for h in HORIZONS:
        fut = g["adj_close"].shift(-h)
        a[f"ret_{h}"] = (fut / a["adj_close"] - 1) * 100
        a[f"end_{h}"] = g["trading_date"].shift(-h)
        # clean label: no corporate-action discontinuity on days t+1 .. t+h
        fwd_disc = a.groupby("effective_ticker", sort=False)["_disc"].transform(
            lambda x: x[::-1].rolling(h, min_periods=1).max()[::-1].shift(-1))
        a[f"clean_{h}"] = (fwd_disc == 0) & a[f"ret_{h}"].notna()
        kfwd = (kse.shift(-h) / kse - 1) * 100
        a[f"exc_{h}"] = a[f"ret_{h}"] - a["trading_date"].map(kfwd)
        band = BAND_K * np.sqrt(h)
        for t, col in (("abs", f"ret_{h}"), ("excess", f"exc_{h}")):
            v = a[col]
            a[f"y_{t}_{h}"] = np.where(v > band, 2, np.where(v < -band, 0, 1)).astype("int8")
            a.loc[v.isna(), f"y_{t}_{h}"] = -1
    n = pd.read_parquet(DATA / "track_c_news_panel_v2.parquet")
    n["trading_date"] = pd.to_datetime(n["trading_date"])
    news_cols = [c for c in n.columns if c.startswith("news_")]
    a = a.merge(n[["effective_ticker", "trading_date"] + news_cols], on=["effective_ticker", "trading_date"], how="left")
    for c in news_cols:
        a[c] = a[c].astype("float32")
    a = a[a["trading_date"] >= "2002-01-01"].reset_index(drop=True)
    a.to_parquet(CACHE, index=False)
    return a


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------

def make_model(family: str, param: int):
    if family == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=31,
                                              min_samples_leaf=param, l2_regularization=1.0,
                                              class_weight="balanced", early_stopping=False, random_state=SEED)
    if family == "lgb":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, min_child_samples=param,
                                  reg_lambda=1.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=2)
    if family == "cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=300, learning_rate=0.08, depth=param, l2_leaf_reg=3,
                                  auto_class_weights="Balanced", random_seed=SEED, verbose=0, thread_count=2)
    raise ValueError(family)


def metrics(y: np.ndarray, pred: np.ndarray) -> Dict:
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"macro_f1": round(float(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
            "mcc": round(float(matthews_corrcoef(y, pred)), 4),
            "accuracy": round(float(accuracy_score(y, pred)), 4),
            "recall_down_flat_up": [round(float(r), 4) for r in rec], "n": int(len(y))}


def rows(df: pd.DataFrame, h: int, t: str) -> np.ndarray:
    return (df[f"clean_{h}"].to_numpy() & (df[f"y_{t}_{h}"].to_numpy() >= 0))


def split_year(df: pd.DataFrame, h: int, t: str, year: int):
    ok = rows(df, h, t)
    start = pd.Timestamp(year=year, month=1, day=1)
    tr = np.flatnonzero(ok & (df[f"end_{h}"] < start).to_numpy())       # label ends before the year
    te = np.flatnonzero(ok & (df["trading_date"].dt.year == year).to_numpy())
    return tr, te


def fit_predict(df, feats, h, t, tr, te, family, param):
    m = make_model(family, param)
    m.fit(df[feats].to_numpy(np.float32)[tr], df[f"y_{t}_{h}"].to_numpy()[tr])
    return np.asarray(m.predict(df[feats].to_numpy(np.float32)[te])).ravel().astype(int)


def block_bootstrap_diff(dates: np.ndarray, y: np.ndarray, pa: np.ndarray, pb: np.ndarray,
                         block: int = 20, n: int = 500) -> Dict:
    """95% CI of macro-F1(b) - macro-F1(a), resampling 20-trading-day blocks of dates (rows on
    nearby dates share overlapping label windows, so they are not independent)."""
    rng = np.random.default_rng(SEED)
    ud = np.unique(dates)
    blocks = [ud[i:i + block] for i in range(0, len(ud), block)]
    idx_of = pd.Series(np.arange(len(dates))).groupby(pd.Series(dates).map({d: i // block for i, d in enumerate(ud)})).apply(np.array).to_dict()
    f = lambda i: f1_score(y[i], pb[i], average="macro", labels=[0, 1, 2], zero_division=0) - \
        f1_score(y[i], pa[i], average="macro", labels=[0, 1, 2], zero_division=0)
    diffs = []
    for _ in range(n):
        pick = rng.integers(0, len(blocks), len(blocks))
        diffs.append(f(np.concatenate([idx_of[b] for b in pick])))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    point = f(np.arange(len(y)))
    return {"diff": round(float(point), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "clear_gain": bool(lo > 0), "clear_loss": bool(hi < 0)}


# -----------------------------------------------------------------------------
# Stages
# -----------------------------------------------------------------------------

def stage_select(df, groups) -> Dict:
    """Choose family and leaf/depth on the 2020 validation year (labels ending before 2021)."""
    feats = TECH_FEATURES + groups["market"] + groups["sector"] + groups["company"]
    res = {}
    for h in HORIZONS:
        for t in TARGETS:
            ok = rows(df, h, t)
            tr = np.flatnonzero(ok & (df[f"end_{h}"] < pd.Timestamp(f"{VAL_YEAR}-01-01")).to_numpy())
            va = np.flatnonzero(ok & (df["trading_date"].dt.year == VAL_YEAR).to_numpy()
                                & (df[f"end_{h}"] < pd.Timestamp(f"{VAL_YEAR + 1}-01-01")).to_numpy())
            y = df[f"y_{t}_{h}"].to_numpy()
            scores = {}
            families = [("lgb", LEAVES)] + ([("hgb", LEAVES), ("cat", CAT_DEPTHS)] if h in (5, 20) and t == "abs" else [])
            for fam, params in families:
                for p in params:
                    scores[f"{fam}:{p}"] = metrics(y[va], fit_predict(df, feats, h, t, tr, va, fam, p))["macro_f1"]
            best = max(scores, key=scores.get)
            res[f"{h}d_{t}"] = {"val_macro_f1": scores, "chosen": best, "n_train": int(len(tr)), "n_val": int(len(va))}
            print(f"select {h:2d}d {t:6s} -> {best}  {scores}", flush=True)
    return res


def stage_models(df, groups, sel) -> Dict:
    """Identical conditions: same rows, folds, features; each family with ITS validation-chosen param."""
    out = {}
    sets = {"technical": TECH_FEATURES, "technical+all_news": TECH_FEATURES + sum(groups.values(), [])}
    for h in (5, 20):
        vs = sel[f"{h}d_abs"]["val_macro_f1"]
        for fam in ("hgb", "lgb", "cat"):
            p = int(max((k for k in vs if k.startswith(fam)), key=vs.get).split(":")[1])
            for sname, feats in sets.items():
                ys, ps = [], []
                per_year = {}
                for year in TEST_YEARS:
                    tr, te = split_year(df, h, "abs", year)
                    t0 = time.time()
                    pred = fit_predict(df, feats, h, "abs", tr, te, fam, p)
                    y = df["y_abs_" + str(h)].to_numpy()[te]
                    per_year[year] = metrics(y, pred) | {"fit_s": round(time.time() - t0, 1)}
                    ys.append(y); ps.append(pred)
                key = f"{h}d|{fam}:{p}|{sname}"
                out[key] = {"pooled": metrics(np.concatenate(ys), np.concatenate(ps)), "per_year": per_year,
                            "mean_year_macro_f1": round(float(np.mean([v["macro_f1"] for v in per_year.values()])), 4)}
                print(key, out[key]["pooled"]["macro_f1"], out[key]["mean_year_macro_f1"], flush=True)
    return out


def stage_main(df, groups, sel) -> Dict:
    sets = {"technical": [], "+market_news": groups["market"], "+sector_news": groups["sector"],
            "+company_news": groups["company"], "+all_news": sum(groups.values(), [])}
    out = {}
    for h in HORIZONS:
        for t in TARGETS:
            fam, p = sel[f"{h}d_{t}"]["chosen"].split(":")          # chosen on 2020 validation
            p = int(p)
            preds, ys, dates, per_year = {s: [] for s in sets}, [], [], {s: {} for s in sets}
            for year in TEST_YEARS:
                tr, te = split_year(df, h, t, year)
                y = df[f"y_{t}_{h}"].to_numpy()[te]
                ys.append(y); dates.append(df["trading_date"].to_numpy()[te])
                for s, extra in sets.items():
                    pr = fit_predict(df, TECH_FEATURES + extra, h, t, tr, te, fam, p)
                    preds[s].append(pr)
                    per_year[s][year] = metrics(y, pr)["macro_f1"]
            y, d = np.concatenate(ys), np.concatenate(dates)
            res = {"model": f"{fam}:{p}", "band_pct": round(BAND_K * np.sqrt(h), 3),
                   "class_share_down_flat_up": np.round(np.bincount(y, minlength=3) / len(y), 4).tolist()}
            base = np.concatenate(preds["technical"])
            for s in sets:
                pr = np.concatenate(preds[s])
                res[s] = {"pooled": metrics(y, pr), "per_year_macro_f1": per_year[s]}
                if s != "technical":
                    res[s]["vs_technical"] = block_bootstrap_diff(d, y, base, pr) | {
                        "years_better": f"{sum(per_year[s][yr] > per_year['technical'][yr] for yr in TEST_YEARS)}/{len(TEST_YEARS)}"}
            out[f"{h}d_{t}"] = res
            line = " | ".join(f"{s} {res[s]['pooled']['macro_f1']:.3f}" + (f" ({res[s]['vs_technical']['diff']:+.3f} {res[s]['vs_technical']['years_better']})" if s != "technical" else "") for s in sets)
            print(f"{h:2d}d {t:6s} {line}", flush=True)
    return out


def stage_covered(df, groups, sel) -> Dict:
    """Score ONLY stock-days that had company news in the previous 5 trading days. Company news
    reaches ~4% of rows, so pooled scores hide any effect it has where it exists. Models are trained
    exactly as in stage_main (all rows); only the scoring is restricted."""
    out = {}
    feats_c = TECH_FEATURES + groups["company"]
    for h in HORIZONS:
        for t in ("excess",):          # company news should explain the stock's move relative to the market
            fam, p = sel[f"{h}d_{t}"]["chosen"].split(":")
            p = int(p)
            y_all, pa_all, pb_all, d_all = [], [], [], []
            for year in TEST_YEARS:
                tr, te = split_year(df, h, t, year)
                cov = df["news_comp_has_news_5d"].to_numpy()[te] > 0
                if cov.sum() == 0:
                    continue
                pa = fit_predict(df, TECH_FEATURES, h, t, tr, te, fam, p)[cov]
                pb = fit_predict(df, feats_c, h, t, tr, te, fam, p)[cov]
                y_all.append(df[f"y_{t}_{h}"].to_numpy()[te][cov]); pa_all.append(pa); pb_all.append(pb)
                d_all.append(df["trading_date"].to_numpy()[te][cov])
            y, pa, pb, d = map(np.concatenate, (y_all, pa_all, pb_all, d_all))
            out[f"{h}d_{t}"] = {"n_covered_test_rows": int(len(y)), "technical": metrics(y, pa),
                                "+company_news": metrics(y, pb), "diff": block_bootstrap_diff(d, y, pa, pb)}
            r = out[f"{h}d_{t}"]
            print(f"covered {h:2d}d {t:6s} n={len(y):5d} tech {r['technical']['macro_f1']:.3f} "
                  f"+comp {r['+company_news']['macro_f1']:.3f} diff {r['diff']['diff']:+.3f} {r['diff']['ci95']}", flush=True)
    return out


def stage_fund(df) -> Dict:
    """Item 20/21: why fundamental-only predicts one class, and tech vs tech+fund on 2022+ data."""
    b = pd.read_parquet(DATA / "track_b_fundamental_panel.parquet")
    b["trading_date"] = pd.to_datetime(b["trading_date"])
    from evaluation.fusion_ablation import FUNDAMENTAL_FEATURE_WHITELIST as FUND_FEATURES
    # explicit whitelist: ratios/growth/age/flags only (no raw PKR sizes, no dates)
    fund = [c for c in FUND_FEATURES if c in b.columns]
    m = df.merge(b[["effective_ticker", "trading_date"] + fund], on=["effective_ticker", "trading_date"], how="left")
    for c in fund:
        m[c] = pd.to_numeric(m[c], errors="coerce").astype("float32")
    yr = m["trading_date"].dt.year
    # measured on the verified-statement flag and on a core ratio (the flag column itself is never NaN,
    # so "all columns NaN" would wrongly report 0% missing)
    miss = (m["has_verified_pit_fundamental"].fillna(0) == 0).groupby(yr).mean().round(3)
    roe = m["fund_roe_v2"].isna().groupby(yr).mean().round(3)
    out = {"fund_features": fund, "share_rows_without_verified_fundamentals_by_year": miss.to_dict(),
           "share_rows_missing_roe_by_year": roe.to_dict()}
    h, t = 20, "abs"
    for weighted in (False, True):
        preds, ys = [], []
        for year in (2024, 2025, 2026):
            tr, te = split_year(m, h, t, year)
            tr = tr[(m["trading_date"].to_numpy()[tr] >= np.datetime64("2022-01-01"))]
            import lightgbm as lgb
            mdl = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                                     class_weight="balanced" if weighted else None, random_state=SEED, verbose=-1)
            mdl.fit(m[fund].to_numpy(np.float32)[tr], m[f"y_{t}_{h}"].to_numpy()[tr])
            preds.append(mdl.predict(m[fund].to_numpy(np.float32)[te])); ys.append(m[f"y_{t}_{h}"].to_numpy()[te])
        pr, y = np.concatenate(preds), np.concatenate(ys)
        out[f"fund_only_{'balanced' if weighted else 'unweighted'}_2022plus"] = metrics(y, pr) | {
            "predicted_class_share": np.round(np.bincount(pr, minlength=3) / len(pr), 3).tolist()}
    for sname, feats in (("technical", TECH_FEATURES), ("technical+fundamental", TECH_FEATURES + fund)):
        preds, ys = [], []
        for year in (2024, 2025, 2026):
            tr, te = split_year(m, h, t, year)
            tr = tr[(m["trading_date"].to_numpy()[tr] >= np.datetime64("2022-01-01"))]
            preds.append(fit_predict(m, feats, h, t, tr, te, "lgb", 100)); ys.append(m[f"y_{t}_{h}"].to_numpy()[te])
        out[f"{sname}_train2022plus_test2024_26"] = metrics(np.concatenate(ys), np.concatenate(preds))
    print(json.dumps({k: v for k, v in out.items() if k != "fund_features"}, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["select", "models", "main", "fund", "covered"], required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = build_dataset()
    groups = news_feature_groups(list(df.columns))
    whitelist = {"technical": TECH_FEATURES, **groups}
    if a.stage == "select":
        r = stage_select(df, groups)
    else:
        sel = json.loads((OUT / "news_horizon_select.json").read_text())["result"] if a.stage != "fund" else None
        r = {"models": stage_models, "main": stage_main, "covered": stage_covered}[a.stage](df, groups, sel) \
            if a.stage != "fund" else stage_fund(df)
    (OUT / f"news_horizon_{a.stage}.json").write_text(json.dumps(
        {"feature_whitelist": whitelist, "test_years": list(TEST_YEARS), "val_year": VAL_YEAR, "result": r},
        indent=1, default=str))
