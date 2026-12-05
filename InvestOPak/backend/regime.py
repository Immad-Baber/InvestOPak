"""Market-regime detection with an ensemble of Gaussian HMMs.

Design (follows the ensemble-HMM idea in the proposal's literature review):
  * features  : 10- and 20-day mean return scaled by the stock's normal volatility
                (config.HMM_FEATURES = "trend_scaled"; "legacy" = return, 10-day vol, 20-day momentum)
  * model     : 3-state Gaussian HMM, several random seeds
  * labelling : in each model the state with the highest mean momentum = Bullish,
                lowest = Bearish, the other = Sideways
  * ensemble  : soft vote (average of the models' posterior probabilities per label)
  * smoothing : regime runs shorter than MIN_REGIME_DAYS are merged into the neighbouring regime

CURRENT LABEL (Dec 2026): the label shown for TODAY is decided without hindsight smoothing:
  HMM filtered probabilities + trend features -> a small logistic "stacker" trained by the yearly
  walk-forward test on answers that were already known (docs/walkforward/stocks/stacker.json).
  Walk-forward (2010-2026, 41 stocks + KSE-100): HMM alone 54%, HMM + stacker 60% (kappa 0.38).
  The old display rule (a regime had to last 5 days before it was shown) scored 43%: it is now
  used only to draw the history on the chart, never for today's label.
  Prices are split/bonus-adjusted first (price_adjust), so a split is not read as a crash.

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
    if feature_set == "trend_fast":
        # Default since Dec 2026: adds a 5-day (faster reaction) and a 60-day (context) trend.
        # Walk-forward on 41 stocks + KSE-100, 2010-2026: 53.9% vs 52.3% for "trend_scaled".
        return stack_features(df)
    if feature_set == "legacy":
        f = pd.DataFrame({"ret": r, "vol10": r.rolling(10).std(), "mom20": r.rolling(20).mean()})
    elif feature_set == "trend_scaled":
        normal_vol = r.rolling(250, min_periods=60).std().replace(0, np.nan)   # flat prices: no scale
        f = pd.DataFrame({"mom10": r.rolling(10).mean() / normal_vol, "mom20": r.rolling(20).mean() / normal_vol})
    else:
        raise ValueError(f"unknown HMM feature set: {feature_set}")
    return f.replace([np.inf, -np.inf], np.nan).dropna()


def stack_features(df: pd.DataFrame) -> pd.DataFrame:
    """mom5, mom10, mom20, mom60: average daily log return over the last 5/10/20/60 days divided by the
    stock's normal daily volatility over the past year. Causal (past data only)."""
    r = np.log(df["close"]).diff().clip(-config.RETURN_CLIP, config.RETURN_CLIP)
    normal_vol = r.rolling(250, min_periods=60).std().replace(0, np.nan)
    f = pd.DataFrame({f"mom{n}": r.rolling(n).mean() / normal_vol for n in (5, 10, 20, 60)})
    return f.replace([np.inf, -np.inf], np.nan).dropna()


# ----------------------------------------------------------------------------------------------------
# Stacker: turns today's HMM filtered probabilities + trend features into the label shown today.
# Fitted by walkforward.py on resolved out-of-sample predictions only; missing file -> HMM argmax.
# ----------------------------------------------------------------------------------------------------
STACKER_FEATURES = ["p_bearish", "p_sideways", "p_bullish", "mom5", "mom10", "mom20", "mom60"]
_stacker_cache: Dict[str, object] = {}


def load_stacker(path=None) -> dict | None:
    import json
    path = path or (config.DOCS_DIR / "walkforward" / "stocks" / "stacker.json")
    key = str(path)
    if key not in _stacker_cache:
        try:
            st = json.loads(open(path, encoding="utf-8").read())
            ok = st.get("status") == "ok" and st.get("features") == STACKER_FEATURES
            _stacker_cache[key] = st if ok else None
        except (OSError, ValueError):
            _stacker_cache[key] = None
    return _stacker_cache[key]


def apply_stacker(stacker: dict, X: np.ndarray) -> np.ndarray:
    """Multinomial logistic probabilities in LABELS order for rows of X (STACKER_FEATURES order)."""
    W = np.asarray(stacker["coef"], dtype=float)
    b = np.asarray(stacker["intercept"], dtype=float)
    mu = np.asarray(stacker.get("mean", np.zeros(X.shape[1])), dtype=float)
    sd = np.asarray(stacker.get("scale", np.ones(X.shape[1])), dtype=float)
    z = ((np.nan_to_num(X) - mu) / sd) @ W.T + b
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    order = [stacker["classes"].index(l) for l in LABELS]
    return p[:, order]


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
        # A failed seed is dropped, never replaced by made-up probabilities (the old fallback added
        # random noise to a momentum score and still reported it as an HMM).
        return None


def _trend_rule_probs(mom: np.ndarray) -> np.ndarray:
    """Used only when NO HMM could be fitted (e.g. hmmlearn missing): a transparent trend rule on the
    20-day scaled momentum, reported with decision_source='trend_rule_fallback' and n_models=0."""
    z = np.clip(mom * np.sqrt(20) / 0.5, -6, 6)        # > +1 ~ "more than K=0.5 normal moves up"
    p_bull, p_bear = 1 / (1 + np.exp(-3 * (z - 1))), 1 / (1 + np.exp(-3 * (-z - 1)))
    p_side = np.clip(1 - p_bull - p_bear, 0.0, 1.0)
    out = np.stack([p_bear, p_side, p_bull], axis=1)
    return out / out.sum(axis=1, keepdims=True)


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

    from . import price_adjust
    df = price_adjust.adjust_prices(df)                          # splits/bonus are not crashes
    feats = _features(df)
    raw = feats.values
    X = (raw - raw.mean(axis=0)) / (raw.std(axis=0) + 1e-9)
    mom = feats["mom20"].values

    runs = [r for r in (_fit_one(X, mom, seed) for seed in config.HMM_SEEDS) if r is not None]
    source = "hmm"
    if not runs:
        runs, source = [_trend_rule_probs(mom)], "trend_rule_fallback"
    avg = np.mean(runs, axis=0)                                  # soft vote
    hard = [LABELS[i] for i in avg.argmax(axis=1)]
    smooth = _smooth(hard, config.MIN_REGIME_DAYS)               # chart history only (hindsight)

    probs = pd.DataFrame(avg, index=feats.index, columns=LABELS)
    labels = pd.Series(smooth, index=feats.index)
    conf = pd.Series([avg[i, LABELS.index(l)] for i, l in enumerate(smooth)], index=feats.index)

    # Today's label: no min-run smoothing (it delayed every regime change), stacker if available.
    hmm_today = avg[-1].copy()
    today = hmm_today
    stacker = load_stacker() if source == "hmm" else None
    if stacker is not None:
        sf = stack_features(df).reindex(feats.index).iloc[[-1]]
        x = np.r_[hmm_today, sf[["mom5", "mom10", "mom20", "mom60"]].values[0]][None, :]
        today = apply_stacker(stacker, x)[0]
        source = "hmm+stacker"
    today_label = LABELS[int(np.argmax(today))]
    labels.iloc[-1] = today_label
    conf.iloc[-1] = float(today[LABELS.index(today_label)])
    probs.iloc[-1] = today

    last_votes = [LABELS[r[-1].argmax()] for r in runs]
    agreement = float(np.mean([v == today_label for v in last_votes]))

    res = {"labels": labels, "conf": conf, "probs": probs, "agreement": agreement,
           "n_models": len(runs) if source != "trend_rule_fallback" else 0,
           "decision_source": source,
           "hmm_probs_today": {l: round(float(hmm_today[i]), 4) for i, l in enumerate(LABELS)}}
    _mem[cache_key] = {"sig": sig, "res": res}
    return res


def regime_stats(df: pd.DataFrame, labels: pd.Series) -> dict:
    """Descriptive history of each regime for this stock (in-sample)."""
    from . import price_adjust
    close = price_adjust.adjust_prices(df)["close"].reindex(labels.index)   # no fake split-day returns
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
