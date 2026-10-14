"""Load and clean per-stock OHLCV CSV files (2000-2026) from backend/data/stocks/.

One file per ticker, named after the ticker (LUCK.csv, OGDC.csv ...).
Column names are matched case-insensitively and a few common aliases are accepted
(Date/Time, Close/Last/Price, Vol/Volume ...). Numbers with thousands separators
("1,234.50") are handled.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from . import config

ALIASES = {
    "date": ["date", "time", "datetime", "timestamp", "day"],
    "open": ["open", "opening", "open_price", "openprice"],
    "high": ["high", "highest", "high_price", "highprice"],
    "low": ["low", "lowest", "low_price", "lowprice"],
    "close": ["close", "closing", "close_price", "closeprice", "adj close", "adj_close", "last", "price", "ltp"],
    "volume": ["volume", "vol", "qty", "quantity", "turnover", "shares_traded"],
}



class DataError(Exception):
    pass


SYMBOL_ALIASES = ["symbol", "ticker", "code", "scrip", "stock", "company", "name"]
_index_cache: dict = {"sig": None, "map": {}, "skipped": [], "info": []}
_frames: Dict[str, pd.DataFrame] = {}           # ticker -> cleaned frame
_multi_loaded: Dict[str, tuple] = {}            # path -> signature (so a big file is parsed once)


def _ticker_from_path(p: Path) -> str:
    return re.split(r"[ _]", p.stem.upper().strip())[0]       # "LUCK_2000-2026" -> "LUCK"


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip(),
        errors="coerce",
    )


def _find_col(columns, key, aliases=None):
    lowered = {c.lower().strip(): c for c in columns}
    for alias in (aliases or ALIASES[key]):
        if alias in lowered:
            return lowered[alias]
    return None


_DATE_FORMATS = [
    "%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%m-%d-%Y",
    "%d-%b-%Y", "%d %b %Y", "%b %d, %Y", "%d-%b-%y", "%d/%m/%y", "%m/%d/%y",
    "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S",
]


def _detect_date_format(s: pd.Series):
    """Return the strptime format that parses the most rows, or None if nothing fits well."""
    s = s.astype(str).str.strip()
    best, best_n = None, -1
    for fmt in _DATE_FORMATS:
        n = int(pd.to_datetime(s, format=fmt, errors="coerce").notna().sum())
        if n > best_n:
            best, best_n = fmt, n
    return best if best_n >= 0.8 * len(s) else None


def _parse_dates(s: pd.Series, fmt=None) -> pd.Series:
    """Parse dates. pandas' own guessing reads 03/01/2000 as March 1st, which silently corrupts
    DD/MM/YYYY files, so we pick the format ourselves (ties prefer day-first)."""
    s = s.astype(str).str.strip()
    fmt = fmt or _detect_date_format(s)
    if fmt:
        return pd.to_datetime(s, format=fmt, errors="coerce")
    return pd.to_datetime(s, errors="coerce", format="mixed")


def _scan() -> dict:
    """Find every CSV, work out what it contains and which tickers it provides.

    * one stock per file  -> ticker = file name
    * many stocks per file -> a Symbol/Ticker column splits it
    * no price columns (e.g. financial statements) -> skipped, reported by check_data
    """
    files = sorted(config.DATA_DIR.rglob("*.csv")) if config.DATA_DIR.exists() else []
    sig = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)
    if sig == _index_cache["sig"]:
        return _index_cache
    tmap, skipped, info = {}, [], []
    for p in files:
        try:
            cols = list(pd.read_csv(p, nrows=0, dtype=str).columns)
        except Exception as e:                                          # noqa
            skipped.append((p.name, f"unreadable: {e}", [])); continue
        c = {k: _find_col(cols, k) for k in ALIASES}
        sym = _find_col(cols, "symbol", SYMBOL_ALIASES)
        if c["date"] is None or c["close"] is None:
            skipped.append((p.name, "no Date/Close columns (not a price file; maybe financial statements)", cols[:12]))
            continue
        if sym is not None:
            symbols = pd.read_csv(p, usecols=[sym], dtype=str)[sym].dropna().str.strip().str.upper().unique()
            is_legacy = (p.name.lower() == "psx.csv")
            for t in symbols:
                clean_t = re.sub(r"^PSX:", "", t).strip()
                if clean_t not in tmap or not is_legacy:
                    tmap[clean_t] = (p, sym)
                if t not in tmap or not is_legacy:
                    tmap[t] = (p, sym)
            info.append((p.name, f"{len(symbols)} symbols (split by column '{sym}')", c))
        else:
            t_name = _ticker_from_path(p)
            clean_t = re.sub(r"^PSX:", "", t_name).strip()
            tmap[clean_t] = (p, None)
            tmap[t_name] = (p, None)
            info.append((p.name, "single stock", c))
    _index_cache.update(sig=sig, map=tmap, skipped=skipped, info=info)
    return _index_cache


def list_tickers() -> List[str]:
    keys = _scan()["map"].keys()
    cleaned = {re.sub(r"^PSX:", "", k).strip() for k in keys if not k.startswith("PSX:")}
    return sorted(cleaned)


def skipped_files() -> list:
    return _scan()["skipped"]


def file_info() -> list:
    return _scan()["info"]


def _finish(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Clean a frame that already has numeric date/open/high/low/close/volume columns."""
    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] > 0]
    if df.empty:
        empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume"], index=pd.DatetimeIndex([], name="date"))
        return empty.astype(float)
    df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    # PSX files often contain 0 / blank for open, high, low on some days -> fall back to close
    for k in ("open", "high", "low"):
        df.loc[~(df[k] > 0), k] = np.nan
        df[k] = df[k].fillna(df["close"])
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df["volume"] = df["volume"].fillna(0).clip(lower=0)
    df = df.set_index("date")
    df.index.name = "date"
    return df


def _load_single(path: Path, ticker: str) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype=str, skipinitialspace=True)
    c = {k: _find_col(raw.columns, k) for k in ALIASES}
    df = pd.DataFrame({"date": _parse_dates(raw[c["date"]])})
    for k in ("open", "high", "low", "close", "volume"):
        df[k] = _num(raw[c[k]]) if c[k] is not None else np.nan
    return _finish(df, ticker)


def _load_multi(path: Path, symcol: str, sig) -> None:
    """Parse a many-stocks-in-one-file CSV in chunks and cache one clean frame per symbol."""
    head = pd.read_csv(path, nrows=0, dtype=str).columns
    c = {k: _find_col(head, k) for k in ALIASES}
    use = [x for x in dict.fromkeys([symcol, *c.values()]) if x]
    fmt, parts = None, {}
    for chunk in pd.read_csv(path, usecols=use, dtype=str, chunksize=250_000, skipinitialspace=True):
        if fmt is None:
            fmt = _detect_date_format(chunk[c["date"]])
        sub = pd.DataFrame({"sym": chunk[symcol].astype(str).str.strip().str.upper(),
                            "date": _parse_dates(chunk[c["date"]], fmt)})
        for k in ("open", "high", "low", "close", "volume"):
            sub[k] = _num(chunk[c[k]]) if c[k] is not None else np.nan
        for sym, g in sub.groupby("sym"):
            parts.setdefault(sym, []).append(g.drop(columns="sym"))
    for sym, gs in parts.items():
        clean_df = _finish(pd.concat(gs, ignore_index=True), sym)
        _frames[sym] = clean_df
        clean_sym = re.sub(r"^PSX:", "", sym).strip()
        _frames[clean_sym] = clean_df
    _multi_loaded[str(path)] = sig


def load_stock(ticker: str) -> pd.DataFrame:
    """Return a clean OHLCV DataFrame indexed by date (ascending)."""
    if not isinstance(ticker, str) or not ticker.strip():
        raise KeyError(ticker)
    raw_ticker = ticker.upper().strip()
    clean_ticker = re.sub(r"^PSX:", "", raw_ticker).strip()
    idx = _scan()
    key = clean_ticker if clean_ticker in idx["map"] else raw_ticker
    if key not in idx["map"]:
        raise KeyError(ticker)
    path, symcol = idx["map"][key]
    st = path.stat()
    sig = (str(path), st.st_mtime_ns, st.st_size)
    if symcol is None:
        hit = _frames.get(key)
        if hit is None:
            hit = _frames.get(raw_ticker)
        if hit is not None and _multi_loaded.get(str(path)) == sig:
            return hit
        df = _load_single(path, key)
        _frames[key] = df
        _frames[raw_ticker] = df
        _multi_loaded[str(path)] = sig
        return df
    if _multi_loaded.get(str(path)) != sig:
        _load_multi(path, symcol, sig)
    hit = _frames.get(key)
    if hit is None:
        hit = _frames.get(raw_ticker)
    if hit is None:
        hit = _frames.get(f"PSX:{key}")
    if hit is None:
        raise KeyError(ticker)
    return hit


def data_quality(df: pd.DataFrame) -> dict:
    """Small report shown in the UI/console so bad data is noticed early."""
    if df.empty:
        return {"rows": 0, "first_date": None, "last_date": None, "extreme_moves": 0, "gaps_over_10_days": 0, "zero_volume_days": 0}
    ret = np.log(df["close"]).diff().dropna()
    gaps = df.index.to_series().diff().dt.days.dropna()
    return {
        "rows": int(len(df)),
        "first_date": df.index[0].strftime("%Y-%m-%d"),
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "extreme_moves": int((ret.abs() > config.RETURN_CLIP).sum()),   # possible unadjusted splits/bonus
        "gaps_over_10_days": int((gaps > 10).sum()),
        "zero_volume_days": int((df["volume"] == 0).sum()),
    }
