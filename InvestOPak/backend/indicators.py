"""Technical indicators. Every function takes/returns pandas Series aligned to the input index."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

# Parameter presets by investment horizon. The GA searches these indicator families and parameters.
PRESETS: Dict[str, dict] = {
    "short":  dict(rsi=9,  macd=(8, 17, 9),  bb=(14, 2.0), ema=(10, 30),  adx=10, atr=10, stoch=(9, 3)),
    "medium": dict(rsi=14, macd=(12, 26, 9), bb=(20, 2.0), ema=(20, 50),  adx=14, atr=14, stoch=(14, 3)),
    "long":   dict(rsi=21, macd=(19, 39, 9), bb=(30, 2.0), ema=(50, 200), adx=20, atr=20, stoch=(21, 5)),
}


def _wilder(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing (RMA)."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    avg_gain = _wilder(delta.clip(lower=0), n)
    avg_loss = _wilder((-delta).clip(lower=0), n)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out[(avg_loss == 0) & avg_gain.notna()] = 100.0
    return out


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    upper, lower = mid + k * sd, mid - k * sd
    return pd.DataFrame({
        "upper": upper, "lower": lower, "mid": mid,
        "pctb": (close - lower) / (upper - lower).replace(0, np.nan),
        "bandwidth": (upper - lower) / mid,
    })


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return _wilder(true_range(df), n)


def adx(df: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    atr_ = _wilder(true_range(df), n)
    plus_di = 100 * _wilder(plus_dm, n) / atr_
    minus_di = 100 * _wilder(minus_dm, n) / atr_
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return pd.DataFrame({"adx": _wilder(dx.dropna(), n).reindex(df.index), "plus_di": plus_di, "minus_di": minus_di})


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["close"].diff().fillna(0))
    return (direction * df["volume"]).cumsum()


def stochastic(df: pd.DataFrame, n: int = 14, d: int = 3) -> pd.DataFrame:
    ll = df["low"].rolling(n, min_periods=n).min()
    hh = df["high"].rolling(n, min_periods=n).max()
    k = 100 * (df["close"] - ll) / (hh - ll).replace(0, np.nan)
    return pd.DataFrame({"k": k, "d": k.rolling(d, min_periods=d).mean()})


def roc(close: pd.Series, n: int = 10) -> pd.Series:
    """Rate of Change (%) over n trading sessions (used by Stage 4 ML models)."""
    return close.pct_change(n) * 100.0


def relative_volume(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Volume relative to its n-day rolling average (volume_ratio / rel_vol_20d)."""
    v = df["volume"].astype(float)
    avg = v.rolling(n, min_periods=1).mean().replace(0, np.nan)
    return (v / avg).fillna(1.0)


def realized_volatility(close: pd.Series, n: int = 20) -> pd.Series:
    """Annualized rolling realized volatility (%) over n sessions (vol_20d)."""
    rets = close.pct_change()
    return rets.rolling(n, min_periods=n).std() * np.sqrt(252.0) * 100.0


def dist_from_ema(close: pd.Series, n: int = 200) -> pd.Series:
    """Percentage distance of close from EMA(n) (dist_ema_200)."""
    base = ema(close, n).replace(0, np.nan)
    return ((close / base) - 1.0) * 100.0


def compute_all(df: pd.DataFrame, p: dict) -> Dict[str, dict]:
    """Compute every indicator once. Returns {id: {"label", "panel", "lines": {name: Series}, "params"}}.

    The ORDER of keys in "lines" matters: the frontend draws the first line as the main line
    and the following ones as secondary lines.
    """
    c = df["close"]
    fast, slow = p["ema"]
    mf, ms, msig = p["macd"]
    bn, bk = p["bb"]
    sk, sd = p["stoch"]
    m = macd(c, mf, ms, msig)
    b = bollinger(c, bn, bk)
    a = adx(df, p["adx"])
    st = stochastic(df, sk, sd)
    s50 = sma(c, 50)
    s200 = sma(c, 200)
    roc10 = roc(c, 10)
    rvol20 = realized_volatility(c, 20)
    relv20 = relative_volume(df, 20)
    d_ema200 = dist_from_ema(c, 200)
    return {
        "rsi":  dict(label=f"RSI ({p['rsi']})", panel="oscillator", params={"period": p["rsi"]},
                     lines={"rsi": rsi(c, p["rsi"])}),
        "macd": dict(label=f"MACD ({mf},{ms},{msig})", panel="oscillator", params={"fast": mf, "slow": ms, "signal": msig},
                     lines={"macd": m["macd"], "signal": m["signal"]}),
        "bb":   dict(label=f"Bollinger ({bn}, {bk:g}\u03c3)", panel="overlay", params={"period": bn, "std": bk},
                     lines={"upper": b["upper"], "lower": b["lower"], "mid": b["mid"]}),
        "ema":  dict(label=f"EMA ({fast}/{slow})", panel="overlay", params={"fast": fast, "slow": slow},
                     lines={f"ema{fast}": ema(c, fast), f"ema{slow}": ema(c, slow)}),
        "sma":  dict(label="SMA (50/200)", panel="overlay", params={"fast": 50, "slow": 200},
                     lines={"sma50": s50, "sma200": s200}),
        "adx":  dict(label=f"ADX ({p['adx']})", panel="oscillator", params={"period": p["adx"]},
                     lines={"adx": a["adx"], "plus_di": a["plus_di"], "minus_di": a["minus_di"]}),
        "obv":  dict(label="OBV", panel="oscillator", params={}, lines={"obv": obv(df)}),
        "atr":  dict(label=f"ATR ({p['atr']})", panel="oscillator", params={"period": p["atr"]},
                     lines={"atr": atr(df, p["atr"])}),
        "stoch": dict(label=f"Stochastic ({sk},{sd})", panel="oscillator", params={"k": sk, "d": sd},
                      lines={"k": st["k"], "d": st["d"]}),
        "roc": dict(label="ROC (10D %)", panel="oscillator", params={"period": 10},
                    lines={"roc10": roc10}),
        "relvol": dict(label="Rel Volume (20D)", panel="oscillator", params={"period": 20},
                       lines={"rel_vol_20d": relv20}),
        "rvol": dict(label="Volatility (20D Ann %)", panel="oscillator", params={"period": 20},
                     lines={"vol_20d": rvol20}),
        "bb_pctb": dict(label="Bollinger %B", panel="oscillator", params={"period": bn},
                        lines={"pctb": b["pctb"]}),
        "dist_ema": dict(label="Dist EMA-200 (%)", panel="oscillator", params={"period": 200},
                         lines={"dist_ema200": d_ema200}),
        # helper series used by the signal/recommendation logic (not drawn)
        "_bb": dict(frame=b), "_adx": dict(frame=a), "_macd": dict(frame=m),
    }
