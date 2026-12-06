"""Yearly walk-forward test: does the HMM name the market regime correctly?

THE QUESTION
  On each trading day the app shows a regime: Bullish, Sideways or Bearish. Was that
  label right? We answer it the honest way, by replaying history:

    train on 2000 .. 2005  -> freeze the model -> label every day of 2006
    train on 2000 .. 2006  -> freeze the model -> label every day of 2007
    ...                        (until today)

  A company listed later starts once it has MIN_TRAIN_YEARS of history.
  (expanding window; --window N for a rolling N-year window instead.)

WHAT THE HMM KNEW ON DAY t (no look-ahead)
  * parameters, feature scaling and the naming of states come only from the training years;
  * the label for day t is the HMM *filtered* probability P(state_t | data up to day t)
    (forward algorithm only, no smoothing), so later data can never change it.

THE "ACTUAL" REGIME FROM REAL PRICES (the answer key)
  Looking back from later, what was the market really doing around day t?
    trend_t = ln(close[t+H]) - ln(close[t-H])          (H = 10 trading days each side)
    scale_t = (stock's normal daily volatility over the past year) * sqrt(2H)
    Bullish  if trend_t >  K * scale_t
    Bearish  if trend_t < -K * scale_t                   (K = 0.5)
    Sideways otherwise
  Scaling by the stock's own volatility makes the test fair for calm and jumpy stocks.
  Future prices are used ONLY here, to build the answer key, never by the HMM.

WHAT WE COMPARE AGAINST (same days)
  * simple trend rule: the same formula but using only the PAST 20 days (no model);
  * the HMM's own hindsight labels (regime.detect on the full history): consistency check;
  * chance: Cohen's kappa = agreement beyond what random guessing with the same label mix gives.

CALIBRATION
  The HMM's confidence is turned into "chance this label is right" with Platt scaling,
  refitted each year only on earlier years' predictions whose answer was already known.

WHAT IS SCORED (Dec 2026)
  The label the app shows today = HMM filtered probabilities + trend features (mom5/10/20/60) fed to
  a small multinomial logistic "stacker". The stacker for year y is trained only on predictions whose
  answer was known before 1 Jan of year y (pooled over all tested stocks); the final stacker, fitted
  on every resolved prediction, is saved as stacker.json and used live. `overall` scores that label;
  `hmm_only` keeps the plain HMM argmax for comparison. Prices are split/bonus-adjusted first.

CAVEAT
  Neighbouring days share most of their 21-day answer window, so rows are not independent;
  the effective sample is roughly n/20. Do not read tiny differences as significant.

Usage:
  python -m backend.walkforward --ticker KSE100 --out docs/walkforward/market
  python -m backend.walkforward --all --jobs 4 --out docs/walkforward/stocks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import calibration, config, data_loader, price_adjust, regime

LABELS = regime.LABELS                       # ["Bearish", "Sideways", "Bullish"]
TRUTH_HALF_WINDOW = 10                       # H: trading days on each side of day t
TRUTH_K = 0.5                                # K: how big a move (in "normal moves") counts as a trend
VOL_LOOKBACK = 250                           # about one trading year for the stock's normal volatility
FIRST_TEST_YEAR = 2006
MIN_TRAIN_YEARS = 2                          # later listings are tested once they have 2 years of data
MIN_TRAIN_ROWS = 400                         # feature rows needed to train (about 1.7 trading years)
MIN_CAL_SAMPLES = 100                        # resolved predictions needed to fit the calibrator
MIN_EPISODE_DAYS = 10                        # an actual regime must last this long to measure detection delay
MIN_STACK_ROWS = 2000                        # resolved predictions needed to fit the yearly stacker
DEFAULT_OUT = config.DOCS_DIR / "walkforward"


# -----------------------------------------------------------------------------
# The answer key: actual regime from real prices
# -----------------------------------------------------------------------------

def _band_labels(move: pd.Series, scale: pd.Series, k: float) -> pd.Series:
    lab = pd.Series(np.where(move > k * scale, "Bullish", np.where(move < -k * scale, "Bearish", "Sideways")),
                    index=move.index, dtype=object)
    return lab.where(move.notna() & scale.notna() & (scale > 0))


def regime_scale(close: pd.Series, half_window: int = TRUTH_HALF_WINDOW) -> pd.Series:
    """Size of a normal (2H)-day move for this stock, from its past year of daily returns."""
    r = np.log(close).diff().clip(-config.RETURN_CLIP, config.RETURN_CLIP)
    return r.rolling(VOL_LOOKBACK, min_periods=60).std() * np.sqrt(2 * half_window)


def actual_regimes(close: pd.Series, half_window: int = TRUTH_HALF_WINDOW, k: float = TRUTH_K) -> pd.Series:
    """What the market was really doing around each day (uses H days after the day: answer key only)."""
    logc = np.log(close)
    trend = logc.shift(-half_window) - logc.shift(half_window)
    return _band_labels(trend, regime_scale(close, half_window), k)


def simple_rule_regimes(close: pd.Series, half_window: int = TRUTH_HALF_WINDOW, k: float = TRUTH_K) -> pd.Series:
    """Baseline with no model: the same rule on the PAST 2H days only (usable live, like the HMM)."""
    logc = np.log(close)
    past = logc - logc.shift(2 * half_window)
    return _band_labels(past, regime_scale(close, half_window), k)


# -----------------------------------------------------------------------------
# HMM: fit on the training years, then filter forward through the test year
# -----------------------------------------------------------------------------

def _log_emissions(model, X: np.ndarray) -> np.ndarray:
    """log N(x_t | mean_s, diag var_s) for every day t and state s (shape n x k)."""
    means = model.means_
    var = np.diagonal(model.covars_, axis1=1, axis2=2)        # (k, d) diagonal variances
    diff = X[:, None, :] - means[None, :, :]                 # (n, k, d)
    return -0.5 * (np.log(2 * np.pi * var).sum(axis=1)[None, :] + (diff ** 2 / var[None]).sum(axis=2))


def forward_filter(model, X: np.ndarray) -> np.ndarray:
    """Filtered probabilities P(state_t | x_1..x_t) with the forward algorithm.

    Unlike model.predict_proba (forward-backward), row t here only depends on rows <= t,
    so appending future data can never change it.
    """
    log_e = _log_emissions(model, X)
    log_A = np.log(np.clip(model.transmat_, 1e-300, None))
    out = np.empty_like(log_e)
    a = np.log(np.clip(model.startprob_, 1e-300, None)) + log_e[0]
    for t in range(len(X)):
        if t > 0:
            # predict step (previous belief pushed through the transition matrix) + update step
            m = a.max()
            a = np.log(np.exp(a - m) @ np.exp(log_A)) + m + log_e[t]
        a = a - (a.max() + np.log(np.exp(a - a.max()).sum()))   # normalise in log space
        out[t] = np.exp(a)
    return out


def fit_fold(train_feats: pd.DataFrame, seeds: Sequence[int] = config.HMM_SEEDS,
             n_states: Optional[int] = None) -> dict:
    """Fit one HMM per seed on the TRAINING features only and remember how to name states."""
    raw = train_feats.values
    mu, sd = raw.mean(axis=0), raw.std(axis=0) + 1e-9         # scaling learnt from training years only
    X = (raw - mu) / sd
    mom = train_feats["mom20"].values
    members = []
    for seed in seeds:
        try:
            model = regime._new_hmm(int(seed), n_states)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X)
                post = model.predict_proba(X)               # in-sample, used only to NAME the states
            if not np.isfinite(post).all():
                continue
            hard = post.argmax(axis=1)
            k = model.n_components
            # Same naming rule as regime._fit_one: highest mean momentum = Bullish, lowest = Bearish.
            state_mom = np.array([mom[hard == s].mean() if (hard == s).any() else np.nan for s in range(k)])
            order = np.argsort(np.nan_to_num(state_mom, nan=0.0))
            label_of_state = {int(order[0]): "Bearish", int(order[-1]): "Bullish"}
            for s in range(k):
                label_of_state.setdefault(s, "Sideways")
            members.append((model, label_of_state))
        except Exception:
            continue                                            # a failed seed is dropped, not faked
    if not members:
        raise RuntimeError("no HMM seed converged on this training window")
    return {"mu": mu, "sd": sd, "members": members}


def predict_filtered(fold: dict, feats: pd.DataFrame) -> pd.DataFrame:
    """Ensemble filtered label-probabilities for every row of `feats` (frozen parameters)."""
    X = (feats.values - fold["mu"]) / fold["sd"]
    per_model = []
    for model, label_of_state in fold["members"]:
        post = forward_filter(model, X)
        lab = np.zeros((len(X), 3))
        for s, name in label_of_state.items():
            lab[:, LABELS.index(name)] += post[:, s]
        per_model.append(lab)
    avg = np.mean(per_model, axis=0)                            # soft vote, as in regime.detect
    out = pd.DataFrame(avg, index=feats.index, columns=LABELS)
    votes = np.stack([m.argmax(axis=1) for m in per_model])     # (models, n)
    out["agreement"] = (votes == avg.argmax(axis=1)[None, :]).mean(axis=0)
    return out



# -----------------------------------------------------------------------------
# Walk-forward over years for one ticker
# -----------------------------------------------------------------------------

def test_years(df: pd.DataFrame, first_test_year: int = FIRST_TEST_YEAR,
               min_train_years: float = MIN_TRAIN_YEARS) -> List[int]:
    start = df.index[0]
    years = []
    for y in range(max(first_test_year, start.year + 1), df.index[-1].year + 1):
        enough_time = (pd.Timestamp(f"{y}-01-01") - start).days >= min_train_years * 365 - 7
        if enough_time and (df.index.year == y).any():
            years.append(y)
    return years


def walk_forward(ticker: str, df: pd.DataFrame, first_test_year: int = FIRST_TEST_YEAR,
                 min_train_years: float = MIN_TRAIN_YEARS, window_years: Optional[int] = None,
                 seeds: Sequence[int] = config.HMM_SEEDS, half_window: int = TRUTH_HALF_WINDOW,
                 k: float = TRUTH_K, hindsight: bool = True, verbose: bool = False,
                 features_fn=None, n_states: Optional[int] = None, features: Optional[str] = None):
    """Return (rows, folds): one row per test day, one record per test year.

    features_fn / n_states are optional experiment hooks (default = the live model)."""
    ticker = ticker.upper()
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = price_adjust.adjust_prices(df)        # a split is not a crash: features AND answer key
    close = df["close"].astype(float)
    feature_set = features or config.HMM_FEATURES               # "trend_scaled" (live) or "legacy"
    feats_all = features_fn(df) if features_fn else regime._features(df, feature_set)   # causal
    stack_in = regime.stack_features(df)                         # causal inputs for the stacker
    actual = actual_regimes(close, half_window, k)               # answer key (uses future prices)
    simple = simple_rule_regimes(close, half_window, k)         # past-only baseline
    pos = pd.Series(np.arange(len(df)), index=df.index)
    logr = np.log(close).diff()
    # risk after the label: realised volatility of the next 20 trading days (annualised)
    fwd_vol = logr[::-1].rolling(20).std()[::-1].shift(-1) * np.sqrt(252)

    hind = None
    if hindsight:
        try:   # the live model's own view with the full history (fit on everything, smoothed)
            if feature_set == config.HMM_FEATURES:          # the live model's own hindsight view
                hind = regime.detect(ticker, df)["labels"]
        except Exception:
            hind = None

    rows, folds = [], []
    for y in test_years(df, first_test_year, min_train_years):
        train_end = pd.Timestamp(f"{y - 1}-12-31")
        train_start = pd.Timestamp(f"{y - window_years}-01-01") if window_years else feats_all.index[0]
        train = feats_all.loc[(feats_all.index >= train_start) & (feats_all.index <= train_end)]
        test_idx = feats_all.index[feats_all.index.year == y]
        if len(train) < MIN_TRAIN_ROWS or len(test_idx) == 0:
            continue
        try:
            fold = fit_fold(train, seeds, n_states)
        except RuntimeError as exc:
            folds.append({"ticker": ticker, "test_year": y, "status": f"skipped: {exc}"})
            continue
        # Filter from the start of the training window to the end of the test year.
        # Row t only uses rows <= t, so starting earlier only gives the filter a warm start.
        seq = feats_all.loc[(feats_all.index >= train.index[0]) & (feats_all.index <= test_idx[-1])]
        probs = predict_filtered(fold, seq).loc[test_idx]

        year_rows = []
        for t, p in probs.iterrows():
            i = int(pos[t])
            lab = LABELS[int(np.argmax(p[LABELS].values))]
            act = actual.iloc[i]
            known = isinstance(act, str)
            rule = simple.iloc[i] if isinstance(simple.iloc[i], str) else None
            row = {
                "ticker": ticker, "test_year": y, "as_of": t.strftime("%Y-%m-%d"),
                "regime": lab, "confidence": float(p[lab]),
                "p_bearish": float(p["Bearish"]), "p_sideways": float(p["Sideways"]),
                "p_bullish": float(p["Bullish"]), "agreement": float(p["agreement"]),
                "actual_regime": act if known else None,
                # answer known once H more days have traded
                "outcome_date": df.index[i + half_window].strftime("%Y-%m-%d") if known else None,
                "hit": int(lab == act) if known else None,
                "simple_rule_regime": rule,
                "simple_rule_hit": int(rule == act) if (known and rule) else None,
                "hindsight_regime": (hind.get(t) if hind is not None else None),
                "fwd_vol_20d": float(fwd_vol.iloc[i]) if np.isfinite(fwd_vol.iloc[i]) else None,
                **{c: (float(stack_in.at[t, c]) if t in stack_in.index else None)
                   for c in ("mom5", "mom10", "mom20", "mom60")},
            }
            year_rows.append(row)
        rows.extend(year_rows)

        yr = pd.DataFrame(year_rows)
        share = yr["regime"].value_counts(normalize=True)
        act_share = yr["actual_regime"].dropna().value_counts(normalize=True)
        year_close = close.loc[close.index.year == y]
        prev = close.loc[close.index < year_close.index[0]]
        base_close = float(prev.iloc[-1]) if len(prev) else float(year_close.iloc[0])
        folds.append({
            "ticker": ticker, "test_year": y, "status": "ok",
            "train_start": train.index[0].strftime("%Y-%m-%d"), "train_end": train.index[-1].strftime("%Y-%m-%d"),
            "train_rows": int(len(train)), "test_days": int(len(test_idx)), "models_used": len(fold["members"]),
            "actual_year_return": float(year_close.iloc[-1] / base_close - 1),
            **{f"pct_said_{l.lower()}": float(share.get(l, 0.0)) for l in LABELS},
            **{f"pct_actual_{l.lower()}": float(act_share.get(l, 0.0)) for l in LABELS},
            "said_mostly": str(share.idxmax()),
            "actually_mostly": str(act_share.idxmax()) if len(act_share) else None,
        })
        if verbose:
            f = folds[-1]
            print(f"  {ticker} {y}: trained {f['train_start']}..{f['train_end']}, said mostly {f['said_mostly']}, "
                  f"actually mostly {f['actually_mostly']}", flush=True)
    return pd.DataFrame(rows), folds


# -----------------------------------------------------------------------------
# Walk-forward calibration: P(label is right | confidence, regime)
# -----------------------------------------------------------------------------

def add_walkforward_calibration(rows: pd.DataFrame, min_samples: int = MIN_CAL_SAMPLES) -> pd.DataFrame:
    """Add p_base, p_platt, p_platt_regime (NaN where no calibrator could be fitted yet).
    With many tickers the calibrator is pooled across them (the one the live app uses)."""
    rows = rows.copy()
    for col in ("p_base", "p_platt", "p_platt_regime", "cal_train_n"):
        rows[col] = np.nan
    if rows.empty:
        return rows
    resolved = rows[rows["hit"].notna() & rows["outcome_date"].notna()]
    for y in sorted(rows["test_year"].unique()):
        cutoff = f"{y}-01-01"
        # leakage guard: only predictions whose answer was KNOWN before the year starts
        train = resolved[(resolved["test_year"] < y) & (resolved["outcome_date"] < cutoff)]
        mask = rows["test_year"] == y
        if len(train) < min_samples or train["hit"].nunique() < 2:
            continue
        conf, hits, regs = train["confidence"].values, train["hit"].astype(int).values, list(train["regime"])
        scalar = calibration.PlattCalibrator("pooled_scalar").fit(conf, hits)
        by_reg = calibration.PlattCalibrator("pooled_regime").fit(conf, hits, regs)
        rows.loc[mask, "p_base"] = float(hits.mean())
        rows.loc[mask, "p_platt"] = scalar.predict_proba(rows.loc[mask, "confidence"].values)
        rows.loc[mask, "p_platt_regime"] = by_reg.predict_proba(rows.loc[mask, "confidence"].values,
                                                                regimes=list(rows.loc[mask, "regime"]))
        rows.loc[mask, "cal_train_n"] = len(train)
    return rows


def _fit_stacker(X: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    m = LogisticRegression(max_iter=1000, C=1.0).fit((X - mu) / sd, y)
    return {"coef": m.coef_.tolist(), "intercept": m.intercept_.tolist(), "classes": [str(c) for c in m.classes_],
            "mean": mu.tolist(), "scale": sd.tolist()}


def _stack_X(rows: pd.DataFrame) -> np.ndarray:
    return rows[regime.STACKER_FEATURES].astype(float).fillna(0.0).to_numpy()


def add_walkforward_stacking(rows: pd.DataFrame, min_rows: int = MIN_STACK_ROWS) -> pd.DataFrame:
    """Out-of-sample stacked label per row. Year y's stacker sees only predictions whose answer was
    known before 1 Jan of year y. Adds stacked_regime / stacked_confidence / stacked_p_* (NaN where
    no stacker could be fitted yet) and hmm_* copies of the plain HMM columns. The row's 'regime',
    'confidence' and 'hit' become the label the app shows: stacked where available, else HMM."""
    rows = rows.copy()
    for c in ("regime", "confidence", "hit"):
        rows[f"hmm_{c}"] = rows[c]
    for c in ("stacked_regime", "stacked_confidence", "stacked_p_bearish", "stacked_p_sideways", "stacked_p_bullish"):
        rows[c] = np.nan if c != "stacked_regime" else None
    if rows.empty or not set(regime.STACKER_FEATURES) <= set(rows.columns):
        return rows
    known = rows["actual_regime"].notna() & rows["outcome_date"].notna()
    X = _stack_X(rows)
    for y in sorted(rows["test_year"].unique()):
        tr = (known & (rows["outcome_date"] < f"{y}-01-01")).to_numpy()
        te = (rows["test_year"] == y).to_numpy()
        if tr.sum() < min_rows or rows.loc[tr, "actual_regime"].nunique() < 3:
            continue
        st = _fit_stacker(X[tr], rows.loc[tr, "actual_regime"].to_numpy())
        p = regime.apply_stacker(st, X[te])
        lab = np.array(LABELS)[p.argmax(axis=1)]
        rows.loc[te, "stacked_regime"] = lab
        rows.loc[te, "stacked_confidence"] = p.max(axis=1)
        for i, l in enumerate(LABELS):
            rows.loc[te, f"stacked_p_{l.lower()}"] = p[:, i]
    has = rows["stacked_regime"].notna()
    rows.loc[has, "regime"] = rows.loc[has, "stacked_regime"]
    rows.loc[has, "confidence"] = rows.loc[has, "stacked_confidence"]
    k = has & rows["actual_regime"].notna()
    rows.loc[k, "hit"] = (rows.loc[k, "regime"] == rows.loc[k, "actual_regime"]).astype(int)
    rows["label_source"] = np.where(has, "hmm+stacker", "hmm")
    return rows


def final_stacker(rows: pd.DataFrame) -> dict:
    """Stacker fitted on ALL resolved out-of-sample predictions: the one the live app uses."""
    if not set(regime.STACKER_FEATURES) <= set(rows.columns):
        return {"status": "insufficient_data", "n": 0}
    res = rows[rows["actual_regime"].notna()]
    if len(res) < MIN_STACK_ROWS or res["actual_regime"].nunique() < 3:
        return {"status": "insufficient_data", "n": int(len(res))}
    st = _fit_stacker(_stack_X(res), res["actual_regime"].to_numpy())
    return {"status": "ok", "features": regime.STACKER_FEATURES, **st,
            "target": "actual regime (trend from 10 days before to 10 days after, volatility-scaled)",
            "trained_on": f"{len(res)} resolved walk-forward predictions, {res['as_of'].min()} to {res['as_of'].max()}"}


def final_calibrator(rows: pd.DataFrame) -> dict:
    """Calibrator fitted on ALL resolved out-of-sample predictions: the one to use live today."""
    res = rows[rows["hit"].notna()]
    if len(res) < MIN_CAL_SAMPLES or res["hit"].nunique() < 2:
        return {"status": "insufficient_data", "n": int(len(res))}
    conf, hits, regs = res["confidence"].values, res["hit"].astype(int).values, list(res["regime"])
    return {
        "status": "ok", "target": "probability that the regime label matches the regime seen in actual prices",
        "trained_on": f"{len(res)} resolved walk-forward predictions, {res['as_of'].min()} to {res['as_of'].max()}",
        "pooled_scalar": calibration.PlattCalibrator("pooled_scalar").fit(conf, hits).to_dict(),
        "pooled_regime": calibration.PlattCalibrator("pooled_regime").fit(conf, hits, regs).to_dict(),
    }


# -----------------------------------------------------------------------------
# Scores
# -----------------------------------------------------------------------------

def _r(x, n=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, n) if np.isfinite(x) else None


def _kappa(pred: pd.Series, act: pd.Series) -> Optional[float]:
    """Cohen's kappa: 0 = no better than guessing with the same label mix, 1 = perfect."""
    if len(pred) == 0:
        return None
    po = float((pred.values == act.values).mean())
    pp, pa = pred.value_counts(normalize=True), act.value_counts(normalize=True)
    pe = float(sum(pp.get(l, 0) * pa.get(l, 0) for l in LABELS))
    return (po - pe) / (1 - pe) if pe < 1 else None


def _prob_scores(p: np.ndarray, y: np.ndarray) -> dict:
    return {"brier": _r(calibration.compute_brier_score(p, y)), "log_loss": _r(calibration.compute_log_loss(p, y)),
            "ece": _r(calibration.compute_ece(p, y)), "auc": _r(calibration.compute_auc_roc(p, y)),
            "mean_prob": _r(np.mean(p))}


def detection_delay(rows: pd.DataFrame, min_days: int = MIN_EPISODE_DAYS) -> dict:
    """For each real regime period (>= min_days long), how many trading days until the HMM said so."""
    lags, missed = [], 0
    for _, g in rows[rows["actual_regime"].notna()].sort_values("as_of").groupby("ticker"):
        act, said = g["actual_regime"].values, g["regime"].values
        start = 0
        for i in range(1, len(act) + 1):
            if i == len(act) or act[i] != act[start]:
                if i - start >= min_days:
                    hit = np.flatnonzero(said[start:i] == act[start])
                    if len(hit):
                        lags.append(int(hit[0]))
                    else:
                        missed += 1
                start = i
    total = len(lags) + missed
    return {"episodes": total, "caught_pct": _r(len(lags) / total) if total else None,
            "median_delay_days": _r(np.median(lags), 1) if lags else None,
            "mean_delay_days": _r(np.mean(lags), 1) if lags else None}


def score(rows: pd.DataFrame) -> dict:
    out: Dict[str, object] = {"predictions": int(len(rows))}
    res = rows[rows["hit"].notna()].copy()
    out["resolved"] = int(len(res))
    if res.empty:
        return out
    res["hit"] = res["hit"].astype(int)
    y = res["hit"].values.astype(float)
    out["period"] = f"{res['as_of'].min()} to {res['as_of'].max()}"

    # 1. How often the label was right, against the answer key
    rule = res[res["simple_rule_hit"].notna()]
    majority = res["actual_regime"].value_counts(normalize=True)
    out["accuracy"] = {
        "hmm": _r(y.mean()),
        "simple_trend_rule": _r(rule["simple_rule_hit"].astype(int).mean()) if len(rule) else None,
        "always_most_common_regime": _r(majority.max()),
        "most_common_regime": str(majority.idxmax()),
    }
    out["kappa"] = {"hmm": _r(_kappa(res["regime"], res["actual_regime"])),
                    "simple_trend_rule": _r(_kappa(rule["simple_rule_regime"], rule["actual_regime"])) if len(rule) else None}

    # 2. Per regime: when HMM said X, was it X? (precision) / when it was X, did HMM say X? (recall)
    per = {}
    for lab in LABELS:
        said, was = res["regime"] == lab, res["actual_regime"] == lab
        per[lab] = {"said_days": int(said.sum()), "share_said": _r(said.mean()),
                    "actual_days": int(was.sum()), "share_actual": _r(was.mean()),
                    "right_when_said": _r((res.loc[said, "actual_regime"] == lab).mean()) if said.any() else None,
                    "caught_when_true": _r((res.loc[was, "regime"] == lab).mean()) if was.any() else None,
                    "mean_confidence": _r(res.loc[said, "confidence"].mean()) if said.any() else None}
    out["per_regime"] = per
    out["balanced_accuracy"] = _r(np.mean([p["caught_when_true"] for p in per.values() if p["caught_when_true"] is not None]))
    out["confusion_matrix"] = {  # rows = what the HMM said, columns = actual regime
        p: {a: int(((res["regime"] == p) & (res["actual_regime"] == a)).sum()) for a in LABELS} for p in LABELS}

    # 3. Consistency with the live model's own hindsight labels
    h = res[res["hindsight_regime"].notna()] if "hindsight_regime" in res else res.iloc[0:0]
    out["hindsight_agreement"] = _r((h["regime"] == h["hindsight_regime"]).mean()) if len(h) else None
    out["hindsight_accuracy"] = _r((h["hindsight_regime"] == h["actual_regime"]).mean()) if len(h) else None

    # 4. Speed: delay before a real regime change is picked up
    out["detection"] = detection_delay(res)

    # 5. Risk after each label (out of sample): realised volatility of the next 20 days
    if "fwd_vol_20d" in res:
        out["next_20d_volatility_by_label"] = {lab: _r(res.loc[res["regime"] == lab, "fwd_vol_20d"].mean())
                                               for lab in LABELS if (res["regime"] == lab).any()}

    # 6. Confidence quality: raw HMM confidence vs walk-forward calibrators
    out["raw_confidence"] = _prob_scores(res["confidence"].values, y)
    cal = res[res["p_platt"].notna()] if "p_platt" in res else res.iloc[0:0]
    if len(cal) and cal["hit"].nunique() == 2:
        yc = cal["hit"].values.astype(float)
        out["calibration_comparison"] = {
            "n": int(len(cal)), "period": f"{cal['as_of'].min()} to {cal['as_of'].max()}",
            "raw_hmm": _prob_scores(cal["confidence"].values, yc),
            "base_rate": _prob_scores(cal["p_base"].values, yc),
            "platt_scalar": _prob_scores(cal["p_platt"].values, yc),
            "platt_with_regime": _prob_scores(cal["p_platt_regime"].values, yc),
            "reliability_platt_with_regime": calibration.compute_reliability_table(cal["p_platt_regime"].values, yc),
            "reliability_raw_hmm": calibration.compute_reliability_table(cal["confidence"].values, yc),
        }

    # 7. Stability: label changes per 100 days
    flips = sum(int((g.sort_values("as_of")["regime"].values[1:] != g.sort_values("as_of")["regime"].values[:-1]).sum())
                for _, g in rows.groupby("ticker"))
    out["flips_per_100_days"] = _r(100 * flips / max(1, len(rows) - rows["ticker"].nunique()), 2)
    return out


def score_by_year(rows: pd.DataFrame, folds: List[dict]) -> List[dict]:
    fold_map = {(f["ticker"], f["test_year"]): f for f in folds if f.get("status") == "ok"}
    out = []
    for y, g in rows.groupby("test_year"):
        res = g[g["hit"].notna()]
        fy = [f for (t, yy), f in fold_map.items() if yy == y]
        rec = {"year": int(y), "tickers": int(g["ticker"].nunique()), "days": int(len(g)), "resolved": int(len(res))}
        if len(res):
            rule = res[res["simple_rule_hit"].notna()]
            rec.update({
                "hmm_accuracy": _r(res["hit"].astype(int).mean()),
                "simple_rule_accuracy": _r(rule["simple_rule_hit"].astype(int).mean()) if len(rule) else None,
                "kappa": _r(_kappa(res["regime"], res["actual_regime"])),
                "brier_raw": _r(calibration.compute_brier_score(res["confidence"].values, res["hit"].astype(float).values)),
            })
            c = res[res["p_platt_regime"].notna()] if "p_platt_regime" in res else res.iloc[0:0]
            rec["brier_calibrated"] = _r(calibration.compute_brier_score(
                c["p_platt_regime"].values, c["hit"].astype(float).values)) if len(c) else None
        for lab in LABELS:
            rec[f"pct_said_{lab.lower()}"] = _r((g["regime"] == lab).mean())
            a = g["actual_regime"].dropna()
            rec[f"pct_actual_{lab.lower()}"] = _r((a == lab).mean()) if len(a) else None
        if fy:
            rec["mean_actual_year_return"] = _r(np.mean([f["actual_year_return"] for f in fy]))
            if len(fy) == 1:
                rec["said_mostly"], rec["actually_mostly"] = fy[0]["said_mostly"], fy[0]["actually_mostly"]
                rec["actual_year_return"] = _r(fy[0]["actual_year_return"])
        out.append(rec)
    return out


# -----------------------------------------------------------------------------
# Running many tickers (per-ticker on-disk cache so a long run can resume)
# -----------------------------------------------------------------------------

def _settings_key(**kw) -> str:
    if kw.get("features") == "legacy":     # results made before the setting existed stay reusable
        kw.pop("features")
    return hashlib.sha1(json.dumps(kw, sort_keys=True, default=str).encode()).hexdigest()[:12]


SCORING_VERSION = 3          # bump when the answer key or row columns change -> old cache ignored
                             # v3: split-adjusted prices, trend_fast features, stacker inputs


def _run_one(args):
    ticker, settings, cache_dir, data_sig = args
    key = _settings_key(**settings, data=data_sig, version=SCORING_VERSION)  # changed data -> fresh results
    rows_f, folds_f = cache_dir / f"{ticker}.{key}.csv.gz", cache_dir / f"{ticker}.{key}.folds.json"
    if rows_f.exists() and folds_f.exists():
        try:
            # tickers like "786" must stay text; dates stay text for string comparison
            cached = pd.read_csv(rows_f, dtype={"ticker": str, "as_of": str, "outcome_date": str})
        except pd.errors.EmptyDataError:            # stock had no testable year: cached as an empty file
            cached = pd.DataFrame()
        return ticker, cached, json.loads(folds_f.read_text()), None
    try:
        df = data_loader.load_stock(ticker)
        rows, folds = walk_forward(ticker, df, **settings)
    except Exception as exc:                                    # one bad stock must not stop the run
        return ticker, pd.DataFrame(), [], f"{type(exc).__name__}: {exc}"
    rows.to_csv(rows_f, index=False)
    folds_f.write_text(json.dumps(folds))
    return ticker, rows, folds, None


def ticker_inventory(first_test_year: int, min_train_years: float, active_only: bool = False) -> dict:
    """Every ticker in the data folder, sorted into: testable, or skipped with a reason."""
    testable, skipped = [], {}
    for t in data_loader.list_tickers():
        try:
            df = data_loader.load_stock(t)
        except Exception as exc:
            skipped[t] = f"no usable price rows ({type(exc).__name__})"
            continue
        if df.empty:
            skipped[t] = "no price rows (e.g. a bond / T-bill symbol)"
        elif active_only and df.index[-1] < pd.Timestamp.today() - pd.Timedelta(days=config.STALE_DAYS):
            skipped[t] = "no recent data (--active-only)"
        elif len(df) < MIN_TRAIN_ROWS + 60:
            skipped[t] = f"too little history ({len(df)} trading days; needs about {MIN_TRAIN_ROWS + 60})"
        elif not test_years(df, first_test_year, min_train_years):
            skipped[t] = f"less than {min_train_years:g} years of history before its last year"
        else:
            testable.append(t)
    return {"testable": testable, "skipped": skipped}


def eligible_tickers(first_test_year: int, min_train_years: float, active_only: bool) -> List[str]:
    return ticker_inventory(first_test_year, min_train_years, active_only)["testable"]


def run(tickers: List[str], out_dir: Path = DEFAULT_OUT, jobs: int = 1, skipped: Optional[dict] = None,
        **settings) -> dict:
    out_dir = Path(out_dir)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_sig = hashlib.sha1(repr(data_loader._data_signature()).encode()).hexdigest()[:12]
    tasks = [(t.upper(), settings, cache_dir, data_sig) for t in tickers]
    results = []

    def _log(i, r):
        print(f"[{i}/{len(tasks)}] {r[0]} {'ERROR ' + r[3] if r[3] else f'{len(r[1])} rows'}", flush=True)

    if jobs > 1 and len(tasks) > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(jobs) as pool:
            for i, r in enumerate(pool.imap_unordered(_run_one, tasks), 1):
                results.append(r); _log(i, r)
    else:
        for i, t in enumerate(tasks, 1):
            r = _run_one(t); results.append(r); _log(i, r)

    errors = {t: e for t, _, _, e in results if e}
    frames = [r for _, r, _, e in results if not e and len(r)]
    folds = [f for _, _, fl, e in results if not e for f in fl]
    if not frames:
        raise SystemExit(f"no walk-forward rows produced; errors: {errors}")
    rows = pd.concat(frames, ignore_index=True).sort_values(["as_of", "ticker"]).reset_index(drop=True)
    for col in ("hit", "simple_rule_hit", "confidence", "fwd_vol_20d"):
        rows[col] = pd.to_numeric(rows[col], errors="coerce")       # same dtype fresh or from cache
    for col in ("actual_regime", "simple_rule_regime", "hindsight_regime", "outcome_date"):
        rows[col] = rows[col].where(rows[col].notna(), None)

    rows = add_walkforward_stacking(rows)            # regime/confidence/hit = the label the app shows
    hmm_view = rows.assign(regime=rows["hmm_regime"], confidence=rows["hmm_confidence"], hit=rows["hmm_hit"])
    pooled = add_walkforward_calibration(rows)
    per_ticker = {}
    for t, g in rows.groupby("ticker"):
        g_cal = add_walkforward_calibration(g) if len(tickers) > 1 else pooled[pooled["ticker"] == t]
        tf = [f for f in folds if f["ticker"] == t]
        per_ticker[t] = {"overall": score(g_cal), "by_year": score_by_year(g_cal, tf), "folds": tf}
        (out_dir / f"{t}.json").write_text(json.dumps({"ticker": t, "settings": settings, **per_ticker[t]},
                                                      indent=2, default=str))

    hw, k = settings.get("half_window", TRUTH_HALF_WINDOW), settings.get("k", TRUTH_K)
    summary = {
        "question": "Does the HMM name the current market regime correctly?",
        "method": ("yearly walk-forward: the HMM is retrained each year on data up to 31 Dec of the previous year "
                   + (f"(rolling {settings.get('window_years')}-year window)" if settings.get("window_years")
                      else "(expanding window)")
                   + "; each test day is labelled with the filtered probability using only data up to that day"),
        "answer_key": (f"actual regime = trend from {hw} trading days before to {hw} days after the day, compared "
                       f"with {k} x the stock's normal {2 * hw}-day move (from its past year of volatility): "
                       "above = Bullish, below minus that = Bearish, otherwise Sideways"),
        "settings": settings,
        "tickers": sorted(per_ticker), "errors": errors, "skipped": skipped or {},
        "overall": score(pooled), "by_year": score_by_year(pooled, folds),
        "hmm_only": score(hmm_view),
        "scored_label": "HMM filtered probabilities + walk-forward stacker (overall); plain HMM argmax (hmm_only)",
        "live_calibrator": final_calibrator(pooled),
    }
    stacker = final_stacker(rows)
    summary["live_stacker"] = {k: v for k, v in stacker.items() if k in ("status", "n", "trained_on", "features")}
    pooled.to_csv(out_dir / "predictions.csv.gz", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out_dir / "calibrator.json").write_text(json.dumps(summary["live_calibrator"], indent=2))
    (out_dir / "stacker.json").write_text(json.dumps(stacker, indent=2))
    (out_dir / "report.md").write_text(render_report(summary, per_ticker), encoding="utf-8")
    return summary


# -----------------------------------------------------------------------------
# Markdown report
# -----------------------------------------------------------------------------

def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def render_report(summary: dict, per_ticker: Dict[str, dict]) -> str:
    o = summary["overall"]
    L = ["# HMM regime walk-forward test", "", f"**Question:** {summary['question']}", "",
         f"**Method:** {summary['method']}.", "", f"**Answer key:** {summary['answer_key']}.", "",
         f"Tickers tested: {len(summary['tickers'])}"
         + (f"; skipped: {len(summary['skipped'])}" if summary.get("skipped") else "")
         + f". Predictions: {o['predictions']:,} ({o['resolved']:,} with a known answer), {o.get('period', '')}.", ""]
    if summary["errors"]:
        L += [f"Errors: {', '.join(summary['errors'])}", ""]
    a, kp = o["accuracy"], o["kappa"]
    L += ["## How often was the regime label right?", "",
          "| | HMM | Simple trend rule (past 20 days) | Always say the most common regime |", "|---|---:|---:|---:|",
          f"| Accuracy | **{_pct(a['hmm'])}** | {_pct(a['simple_trend_rule'])} | {_pct(a['always_most_common_regime'])} ({a['most_common_regime']}) |",
          f"| Agreement beyond chance (Cohen's kappa, 0 = guessing, 1 = perfect) | **{kp['hmm']}** | {kp['simple_trend_rule']} | 0 |",
          "", (f"The HMM column is the label the app shows (HMM + walk-forward stacker). Plain HMM without the "
               f"stacker: accuracy {_pct(summary['hmm_only']['accuracy']['hmm'])}, kappa {summary['hmm_only']['kappa']['hmm']}."
               if summary.get("hmm_only", {}).get("accuracy") else ""),
          "", f"Balanced accuracy (average of per-regime catch rates): {_pct(o['balanced_accuracy'])}. "
          f"Label changes per 100 days: {o['flips_per_100_days']}.", "",
          "| Regime | days HMM said it | right when said | days it really was | caught when true |", "|---|---:|---:|---:|---:|"]
    for lab, p in o["per_regime"].items():
        L.append(f"| {lab} | {_pct(p['share_said'])} | {_pct(p['right_when_said'])} | {_pct(p['share_actual'])} | {_pct(p['caught_when_true'])} |")
    L += ["", "Confusion matrix (rows = HMM said, columns = actual regime from prices):", "",
          "| HMM said | actual Bearish | actual Sideways | actual Bullish |", "|---|---:|---:|---:|"]
    for pred, cols in o["confusion_matrix"].items():
        L.append(f"| {pred} | " + " | ".join(f"{cols[x]:,}" for x in LABELS) + " |")
    d = o.get("detection") or {}
    L += ["", "## Speed and consistency", "",
          f"* Real regime periods of {MIN_EPISODE_DAYS}+ days: {d.get('episodes', 0):,}; the HMM named {_pct(d.get('caught_pct'))} of them "
          f"before they ended, after a median of {d.get('median_delay_days')} trading days.",
          f"* Real-time label = the live model's own hindsight label on {_pct(o.get('hindsight_agreement'))} of days "
          f"(hindsight labels vs answer key: {_pct(o.get('hindsight_accuracy'))}).",
          "* Average volatility over the next 20 days after each label (annualised): "
          + ", ".join(f"{k} {_pct(v)}" for k, v in (o.get("next_20d_volatility_by_label") or {}).items()) + "."]
    cc = o.get("calibration_comparison")
    if cc:
        L += ["", "## Confidence: \"chance this label is right\"", "",
              f"Scored on {cc['n']:,} predictions ({cc['period']}); each year's calibrator saw only earlier years.", "",
              "| Probability | Brier ↓ | Log loss ↓ | ECE ↓ | AUC ↑ | mean prob |", "|---|---:|---:|---:|---:|---:|"]
        for key, name in [("raw_hmm", "Raw HMM confidence"), ("base_rate", "Past accuracy (base rate)"),
                          ("platt_scalar", "Platt scaling"), ("platt_with_regime", "Platt + regime")]:
            m = cc[key]
            L.append(f"| {name} | {m['brier']} | {m['log_loss']} | {m['ece']} | {m['auc']} | {m['mean_prob']} |")
    L += ["", "## Year by year", "",
          "| Year | stocks | HMM accuracy | simple rule | kappa | said Bull / Side / Bear | actually Bull / Side / Bear | Brier raw | Brier calibrated |",
          "|---|---:|---:|---:|---:|---|---|---:|---:|"]
    for r in summary["by_year"]:
        said = " / ".join(_pct(r.get(f"pct_said_{x}")) for x in ("bullish", "sideways", "bearish"))
        act = " / ".join(_pct(r.get(f"pct_actual_{x}")) for x in ("bullish", "sideways", "bearish"))
        L.append(f"| {r['year']} | {r['tickers']} | {_pct(r.get('hmm_accuracy'))} | {_pct(r.get('simple_rule_accuracy'))} | "
                 f"{r.get('kappa')} | {said} | {act} | {r.get('brier_raw')} | "
                 f"{r.get('brier_calibrated') if r.get('brier_calibrated') is not None else 'n/a (first year)'} |")
    if len(per_ticker) > 1:
        L += ["", "## Per stock", "", "| Ticker | years | days | HMM accuracy | simple rule | kappa | hindsight agreement |",
              "|---|---|---:|---:|---:|---:|---:|"]
        for t, dd in sorted(per_ticker.items()):
            ov = dd["overall"]
            if not ov.get("resolved"):
                continue
            yrs = [f["test_year"] for f in dd["folds"] if f.get("status") == "ok"]
            L.append(f"| {t} | {min(yrs)}–{max(yrs)} | {ov['resolved']:,} | {_pct(ov['accuracy']['hmm'])} | "
                     f"{_pct(ov['accuracy']['simple_trend_rule'])} | {ov['kappa']['hmm']} | {_pct(ov.get('hindsight_agreement'))} |")
    if summary.get("skipped"):
        L += ["", "## Tickers not tested", "", "| Ticker | reason |", "|---|---|"]
        L += [f"| {t} | {why} |" for t, why in sorted(summary["skipped"].items())]
    L += ["", "## Notes", "",
          "* The answer key needs 10 trading days after a day, so the latest ~10 days are not scored yet.",
          "* The first test year of each stock has no calibrator (nothing earlier to learn from).",
          "* Neighbouring days share most of their answer window; the effective sample is roughly 1/20 of the row count.",
          "* `calibrator.json` is fitted on all resolved predictions and is used by the live app's \"adjusted chance\"."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ticker")
    g.add_argument("--tickers", nargs="+")
    g.add_argument("--all", action="store_true", help="every ticker that has enough price history")
    ap.add_argument("--first-test-year", type=int, default=FIRST_TEST_YEAR)
    ap.add_argument("--min-train-years", type=float, default=MIN_TRAIN_YEARS)
    ap.add_argument("--window", type=int, default=None, help="rolling training window in years (default: expanding)")
    ap.add_argument("--truth-window", type=int, default=TRUTH_HALF_WINDOW, help="H: days each side of a day for the answer key")
    ap.add_argument("--truth-k", type=float, default=TRUTH_K, help="K: trend size, in normal moves, that counts as Bull/Bear")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(config.HMM_SEEDS))
    ap.add_argument("--features", choices=["trend_fast", "trend_scaled", "legacy"], default=config.HMM_FEATURES,
                    help="HMM inputs to test (default: the live model's)")
    ap.add_argument("--no-hindsight", action="store_true", help="skip the full-history consistency check (faster)")
    ap.add_argument("--exclude", nargs="*", default=["KSE100"], help="with --all: tickers to leave out (default: the index)")
    ap.add_argument("--active-only", action="store_true", help="with --all: skip stocks with no recent data")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    skipped = {}
    if a.all:
        inv = ticker_inventory(a.first_test_year, a.min_train_years, a.active_only)
        excl = {t.upper() for t in (a.exclude or [])}
        tickers = [t for t in inv["testable"] if t not in excl]
        skipped = inv["skipped"]
        print(f"{len(data_loader.list_tickers())} tickers found: {len(tickers)} will be tested, "
              f"{len(skipped)} skipped (reasons in report.md)", flush=True)
    else:
        tickers = a.tickers or [a.ticker]
    settings = {"first_test_year": a.first_test_year, "min_train_years": a.min_train_years,
                "window_years": a.window, "seeds": a.seeds, "half_window": a.truth_window, "k": a.truth_k,
                "hindsight": not a.no_hindsight, "features": a.features}
    summary = run(tickers, Path(a.out), jobs=a.jobs, skipped=skipped, **settings)
    o = summary["overall"]
    print(json.dumps({"tickers": len(summary["tickers"]), "resolved": o["resolved"], "accuracy": o["accuracy"],
                      "kappa": o["kappa"], "hindsight_agreement": o.get("hindsight_agreement"),
                      "detection": o.get("detection"),
                      "calibration_brier": {k: v["brier"] for k, v in o.get("calibration_comparison", {}).items()
                                            if isinstance(v, dict) and "brier" in v}}, indent=2))
    print(f"report: {Path(a.out) / 'report.md'}")


if __name__ == "__main__":
    main()
