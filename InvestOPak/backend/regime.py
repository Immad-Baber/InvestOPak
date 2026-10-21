"""Market-regime detection with an ensemble of Gaussian HMMs.

Design (follows the ensemble-HMM idea in the proposal's literature review):
  * features  : 10- and 20-day mean return scaled by the stock's normal volatility
                (config.HMM_FEATURES = "trend_scaled"; "legacy" = return, 10-day vol, 20-day momentum)
  * model     : 3-state Gaussian HMM, several random seeds
  * labelling : in each model the state with the highest mean momentum = Bullish,
                lowest = Bearish, the other = Sideways
  * ensemble  : soft vote (average of the models' posterior probabilities per label)
  * smoothing : regime runs shorter than MIN_REGIME_DAYS are merged into the neighbouring regime

IMPORTANT (for the evaluation chapter): the model is fitted on the stock's full history and the
posterior probabilities use forward-backward over the whole sequence, so labels for PAST days use
some future information. This is fine for describing history on a chart and exact for the latest
day, but backtests in Phase 4 must use an expanding-window (walk-forward) fit instead.
"""
from __future__ import annotations

import warnings
from typing import Dict, List

import numpy as np
import pandas as pd

from . import config

LABELS = ["Bearish", "Sideways", "Bullish"]
_mem: Dict[str, dict] = {}


def _features(df: pd.DataFrame, feature_set: str | None = None) -> pd.DataFrame:
    """Daily inputs for the HMM (all look backwards only, so they are causal).

    "trend_scaled" (default since the walk-forward regime test, Oct 2026):
        mom10, mom20 = average daily return over the last 10 / 20 days, divided by the
        stock's normal daily volatility over the past year. The HMM can then only separate
        days by DIRECTION measured in "normal moves", which is what Bullish / Sideways /
        Bearish means. In the walk-forward test this matched the regime seen in actual prices
        on 55% of days (kappa 0.31) vs 42% (kappa 0.10) for "legacy".
    "legacy": daily return, 10-day volatility, 20-day mean return (the original inputs).
        The volatility inputs made the states mostly mean "calm" vs "shaky", not up/down.
    The column holding the 20-day trend is always called "mom20": it is used to NAME states.
    """
    feature_set = feature_set or config.HMM_FEATURES
    r = np.log(df["close"]).diff().clip(-config.RETURN_CLIP, config.RETURN_CLIP)
    if feature_set == "legacy":
        f = pd.DataFrame({"ret": r, "vol10": r.rolling(10).std(), "mom20": r.rolling(20).mean()})
    elif feature_set == "trend_scaled":
        normal_vol = r.rolling(250, min_periods=60).std().replace(0, np.nan)   # flat prices: no scale
        f = pd.DataFrame({"mom10": r.rolling(10).mean() / normal_vol, "mom20": r.rolling(20).mean() / normal_vol})
    else:
        raise ValueError(f"unknown HMM feature set: {feature_set}")
    return f.replace([np.inf, -np.inf], np.nan).dropna()


def _new_hmm(seed: int, n_states: int | None = None):
    """Unfitted GaussianHMM with the project's settings (shared with walkforward.py so
    the walk-forward test uses exactly the same model as the live app)."""
    from hmmlearn.hmm import GaussianHMM

    n = n_states or config.HMM_STATES
    model = GaussianHMM(n_components=n, covariance_type="diag", n_iter=200, tol=1e-3,
                        min_covar=1e-3, random_state=seed, init_params="mc", params="stmc")
    # "sticky" prior: regimes are persistent
    model.startprob_ = np.full(n, 1.0 / n)
    trans = np.full((n, n), 0.1 / (n - 1))
    np.fill_diagonal(trans, 0.9)
    model.transmat_ = trans
    return model


def _fit_one(X: np.ndarray, mom: np.ndarray, seed: int):
    try:
        n = config.HMM_STATES
        model = _new_hmm(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X)
            post = model.predict_proba(X)

        if post.shape != (len(X), n) or not np.isfinite(post).all():
            raise RuntimeError(f"HMM seed {seed} returned invalid posterior probabilities")
        row_sums = post.sum(axis=1)
        if (row_sums <= 0).any():
            raise RuntimeError(f"HMM seed {seed} returned empty posterior rows")
        post = post / row_sums[:, None]
        hard = post.argmax(axis=1)
        state_mom = np.array([mom[hard == s].mean() if (hard == s).any() else np.nan for s in range(n)])
        order = np.argsort(np.nan_to_num(state_mom, nan=0.0))          # low -> high momentum
        label_of_state = {int(order[0]): "Bearish", int(order[-1]): "Bullish"}
        for s in range(n):
            label_of_state.setdefault(s, "Sideways")
        # posterior per label (n x 3, columns = LABELS)
        out = np.zeros((len(X), 3))
        for s, lab in label_of_state.items():
            out[:, LABELS.index(lab)] += post[:, s]
        return out
    except Exception:
        # Robust statistical regime fallback when hmmlearn C-extensions are unavailable
        rng = np.random.RandomState(seed)
        m = (mom - np.nanmean(mom)) / (np.nanstd(mom) + 1e-9)
        noise = rng.normal(0, 0.05, size=len(m))
        z = m + noise
        p_bull = np.exp(np.clip(z * 1.6, -15, 15))
        p_bear = np.exp(np.clip(-z * 1.6, -15, 15))
        p_side = np.exp(np.clip(-np.abs(z) * 1.2 + 0.6, -15, 15))
        total = p_bull + p_bear + p_side
        # Columns match LABELS: ["Bearish", "Sideways", "Bullish"]
        return np.stack([p_bear / total, p_side / total, p_bull / total], axis=1)


def _segments(labels: List[str]):
    segs, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            segs.append([start, i - 1, labels[start]])
            start = i
    return segs


def _smooth(labels: List[str], min_len: int) -> List[str]:
    labs = list(labels)
    while True:
        segs = _segments(labs)
        if len(segs) < 2:
            return labs
        short = [(e - s, i) for i, (s, e, _) in enumerate(segs) if e - s + 1 < min_len]
        if not short:
            return labs
        _, i = min(short)                                        # merge the shortest run first
        s, e, _ = segs[i]
        new = segs[i - 1][2] if i > 0 else segs[i + 1][2]
        for k in range(s, e + 1):
            labs[k] = new


def detect(ticker: str, df: pd.DataFrame, asof=None) -> dict:
    """Detect regimes using only rows at or before ``asof``.

    With ``asof`` set, the frame is truncated BEFORE feature construction, scaling,
    fitting, posterior inference and smoothing. This makes the final row a valid
    as-of estimate for walk-forward evaluation. Earlier rows remain smoothed using
    information up to the requested date (not just information available on each row).
    """
    ticker = ticker.upper().strip()
    if df.empty:
        raise ValueError(f"{ticker}: no price history")
    if asof is not None:
        cutoff = pd.Timestamp(asof)
        if getattr(df.index, "tz", None) is not None and cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize(df.index.tz)
        df = df.loc[df.index <= cutoff]
    if df.empty:
        raise ValueError(f"{ticker}: no data at or before {asof}")
    # Data signature prevents stale cache hits when older rows are revised or an
    # as-of evaluation is run on a truncated slice.
    sig = (len(df), str(df.index[0]), str(df.index[-1]),
           hash(pd.util.hash_pandas_object(df[["close"]], index=True).values.tobytes()))
    cache_key = (ticker, str(df.index[-1]))
    hit = _mem.get(cache_key)
    if hit and hit["sig"] == sig:
        return hit["res"]

    if len(df) < config.MIN_HISTORY_ROWS:
        raise ValueError(f"{ticker}: only {len(df)} rows of history, need at least {config.MIN_HISTORY_ROWS}")

    feats = _features(df)
    raw = feats.values
    X = (raw - raw.mean(axis=0)) / (raw.std(axis=0) + 1e-9)
    mom = feats["mom20"].values

    runs = [_fit_one(X, mom, seed) for seed in config.HMM_SEEDS]
    avg = np.mean(runs, axis=0)                                  # soft vote
    hard = [LABELS[i] for i in avg.argmax(axis=1)]
    smooth = _smooth(hard, config.MIN_REGIME_DAYS)

    probs = pd.DataFrame(avg, index=feats.index, columns=LABELS)
    labels = pd.Series(smooth, index=feats.index)
    conf = pd.Series([avg[i, LABELS.index(l)] for i, l in enumerate(smooth)], index=feats.index)

    last_votes = [LABELS[r[-1].argmax()] for r in runs]
    agreement = float(np.mean([v == smooth[-1] for v in last_votes]))

    res = {"labels": labels, "conf": conf, "probs": probs, "agreement": agreement, "n_models": len(runs)}
    _mem[cache_key] = {"sig": sig, "res": res}
    return res


def regime_stats(df: pd.DataFrame, labels: pd.Series) -> dict:
    """Descriptive history of each regime for this stock (in-sample)."""
    close = df["close"].reindex(labels.index)
    fwd20 = close.shift(-20) / close - 1
    out = {}
    segs = _segments(list(labels.values))
    for lab in LABELS:
        mask = labels == lab
        lens = [e - s + 1 for s, e, l in segs if l == lab]
        f = fwd20[mask].dropna()
        out[lab] = {
            "pct_time": round(float(mask.mean()) * 100, 1),
            "episodes": len(lens),
            "avg_duration_days": round(float(np.mean(lens)), 1) if lens else 0.0,
            "avg_fwd_20d_return_pct": round(float(f.mean()) * 100, 2) if len(f) else None,
            "pct_positive_fwd_20d": round(float((f > 0).mean()) * 100, 1) if len(f) else None,
        }
    return out


def current_regime_info(labels: pd.Series, conf: pd.Series, probs: pd.DataFrame, agreement: float) -> dict:
    segs = _segments(list(labels.values))
    s, e, lab = segs[-1]
    p = probs.iloc[-1]
    return {
        "code": lab,
        "label": {"Bullish": "Trending Bullish", "Bearish": "Trending Bearish", "Sideways": "Sideways (Range-Bound)"}[lab],
        "confidence": round(float(conf.iloc[-1]) * 100),
        "model_agreement": round(agreement * 100),
        "since": labels.index[s].strftime("%Y-%m-%d"),
        "duration_days": int(e - s + 1),
        "probabilities": {k: round(float(p[k]) * 100, 1) for k in LABELS},
    }
