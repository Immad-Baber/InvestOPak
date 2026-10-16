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
_chosen: Dict[str, str] = {}
_duplicates: Dict[str, list] = {}


def reset_cache() -> None:
    """Clear all in-memory scan, index, frame, and duplicate caches."""
    global _DISK_STORE
    _DISK_STORE = None
    _index_cache["sig"] = None
    _index_cache["map"] = {}
    _index_cache["skipped"] = []
    _index_cache["info"] = []
    _frames.clear()
    _multi_loaded.clear()
    _chosen.clear()
    _duplicates.clear()


def duplicates() -> Dict[str, list]:
    return dict(_duplicates)


def chosen_source(ticker: str) -> Optional[str]:
    return _chosen.get(re.sub(r"^PSX:", "", ticker.upper().strip()))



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


def _check_dates(bad: int, total: int, label: str) -> None:
    if total and bad / total > 0.2:
        raise DataError(f"{label}: {bad} of {total} dates ({bad / total:.0%}) could not be parsed")


def _scan() -> dict:
    """Find every CSV, work out what it contains and which tickers it provides."""
    files = sorted(config.DATA_DIR.rglob("*.csv")) if config.DATA_DIR.exists() else []
    sig = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)
    if sig == _index_cache["sig"]:
        return _index_cache
    tmap: Dict[str, list] = {}
    skipped, info = [], []
    for p in files:
        try:
            cols = list(pd.read_csv(p, nrows=0, dtype=str).columns)
        except pd.errors.EmptyDataError:
            skipped.append((p.name, "empty file", [])); continue
        except Exception as e:                                          # noqa
            skipped.append((p.name, f"unreadable: {e}", [])); continue
        c = {k: _find_col(cols, k) for k in ALIASES}
        sym = _find_col(cols, "symbol", SYMBOL_ALIASES)
        if c["date"] is None or c["close"] is None:
            missing = [k for k in ("date", "close") if c[k] is None]
            skipped.append((p.name, f"missing column(s): {', '.join(missing)} (not a price file; maybe financial statements)", cols[:12]))
            continue
        if sym is not None:
            try:
                symbols = pd.read_csv(p, usecols=[sym], dtype=str)[sym].dropna().str.strip().str.upper().unique()
            except Exception:
                symbols = []
            is_legacy = (p.name.lower() == "psx.csv")
            for t in symbols:
                clean_t = re.sub(r"^PSX:", "", t).strip()
                if clean_t not in tmap:
                    tmap[clean_t] = [(p, sym, t)]
                elif not is_legacy:
                    tmap[clean_t] = [c for c in tmap[clean_t] if c[0].name.lower() != "psx.csv"] + [(p, sym, t)]
                if t != clean_t:
                    if t not in tmap:
                        tmap[t] = [(p, sym, t)]
                    elif not is_legacy:
                        tmap[t] = [c for c in tmap[t] if c[0].name.lower() != "psx.csv"] + [(p, sym, t)]
            info.append((p.name, f"{len(symbols)} symbols (split by column '{sym}')", c))
        else:
            t_name = _ticker_from_path(p)
            clean_t = re.sub(r"^PSX:", "", t_name).strip()
            tmap.setdefault(clean_t, []).append((p, None, clean_t))
            if t_name != clean_t:
                tmap.setdefault(t_name, []).append((p, None, t_name))
            info.append((p.name, "single stock", c))
    _index_cache.update(sig=sig, map=tmap, skipped=skipped, info=info)
    return _index_cache



def list_tickers() -> List[str]:
    if config.USE_DISK_CACHE:
        store = _get_disk_store()
        if store:
            cleaned = {re.sub(r"^PSX:", "", k[0] if isinstance(k, tuple) else k).strip() for k in store.keys()}
            return sorted([t for t in cleaned if t and not t.startswith("PSX:")])
    keys = _scan()["map"].keys()
    cleaned = {re.sub(r"^PSX:", "", k).strip() for k in keys if not k.startswith("PSX:")}
    return sorted(cleaned)


def skipped_files() -> list:
    return _scan()["skipped"]


def file_info() -> list:
    return _scan()["info"]


def _finish(df: pd.DataFrame, ticker: str = "") -> pd.DataFrame:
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


def _load_single(path: Path, ticker: str = "") -> pd.DataFrame:
    raw = pd.read_csv(path, dtype=str, skipinitialspace=True)
    c = {k: _find_col(raw.columns, k) for k in ALIASES}
    d = _parse_dates(raw[c["date"]]) if len(raw) else pd.Series([], dtype="datetime64[ns]")
    _check_dates(int(d.isna().sum()), len(raw), path.name)
    df = pd.DataFrame({"date": d})
    for k in ("open", "high", "low", "close", "volume"):
        df[k] = _num(raw[c[k]]) if c[k] is not None else np.nan
    return _finish(df, ticker)


def _load_multi(path: Path, symcol: str, sig: tuple) -> None:
    """Parse a many-stocks-in-one-file CSV in chunks and cache one clean frame per symbol."""
    head = pd.read_csv(path, nrows=0, dtype=str).columns
    c = {k: _find_col(head, k) for k in ALIASES}
    use = [x for x in dict.fromkeys([symcol, *c.values()]) if x]
    fmt, parts, total, bad = None, {}, 0, 0
    for chunk in pd.read_csv(path, usecols=use, dtype=str, chunksize=250_000, skipinitialspace=True):
        chunk_fmt = _detect_date_format(chunk[c["date"]])
        d = _parse_dates(chunk[c["date"]], chunk_fmt)
        total += len(chunk)
        bad += int(d.isna().sum())
        sub = pd.DataFrame({
            "sym": chunk[symcol].astype(str).str.strip().str.upper(),
            "date": d,
        })
        for k in ("open", "high", "low", "close", "volume"):
            sub[k] = _num(chunk[c[k]]) if c[k] is not None else np.nan
        for sym, g in sub.groupby("sym"):
            parts.setdefault(sym, []).append(g.drop(columns="sym"))
    _check_dates(bad, total, path.name)
    for sym, gs in parts.items():
        clean_df = _finish(pd.concat(gs, ignore_index=True), sym)
        _frames[(str(path), sym)] = clean_df
    _multi_loaded[str(path)] = sig



_DISK_STORE: Optional[dict] = None


def _get_disk_store() -> dict:
    global _DISK_STORE
    if _DISK_STORE is not None:
        return _DISK_STORE
    cache_path = config.CACHE_DIR / "prices_store.pkl"
    if config.USE_DISK_CACHE and cache_path.exists():
        try:
            blob = pd.read_pickle(cache_path)
            _DISK_STORE = blob.get("store", {}) if isinstance(blob, dict) else {}
        except Exception:
            _DISK_STORE = {}
    else:
        _DISK_STORE = {}
    return _DISK_STORE


def load_stock(ticker: str, prefix: Optional[str] = None) -> pd.DataFrame:
    """Return a clean OHLCV DataFrame indexed by date (ascending)."""
    if not isinstance(ticker, str) or not ticker.strip():
        raise KeyError(ticker)
    raw_ticker = ticker.upper().strip()
    clean_ticker = re.sub(r"^PSX:", "", raw_ticker).strip()
    base_ticker = re.sub(r"(NC|XD|XR|XB|SPOT)$", "", clean_ticker).strip()

    if config.USE_DISK_CACHE:
        store = _get_disk_store()
        for t_cand in (clean_ticker, base_ticker, raw_ticker):
            if (t_cand, None) in store:
                return store[(t_cand, None)]
            if t_cand in store:
                return store[t_cand]

    # Fast direct file check (avoids heavy scan of all multi-stock files)
    for t_cand in (clean_ticker, base_ticker):
        direct_file = config.DATA_DIR / f"{t_cand}.csv"
        if direct_file.is_file():
            try:
                df = _load_single(direct_file, t_cand)
                if not df.empty:
                    if config.USE_DISK_CACHE:
                        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
                        cache_path = config.CACHE_DIR / "prices_store.pkl"
                        store_dict = {t_cand: df, (t_cand, None): df}
                        if cache_path.exists():
                            try:
                                existing = pd.read_pickle(cache_path)
                                if isinstance(existing, dict) and "store" in existing:
                                    existing["store"].update(store_dict)
                                    store_dict = existing["store"]
                            except Exception:
                                pass
                        pd.to_pickle({"store": store_dict}, cache_path)
                        _DISK_STORE = store_dict
                    return df
            except Exception:
                pass

    # If in production with disk cache enabled, fail fast on unknown tickers
    if config.USE_DISK_CACHE:
        raise KeyError(ticker)

    idx = _scan()
    candidates = idx["map"].get(clean_ticker) or idx["map"].get(base_ticker) or idx["map"].get(raw_ticker)
    if not candidates:
        raise KeyError(ticker)
    if prefix:
        candidates = [c for c in candidates if c[2].startswith(prefix.upper())]
        if not candidates:
            raise KeyError(ticker)

    by_raw: Dict[str, list] = {}
    for p, symcol, raw_sym in candidates:
        st = p.stat()
        sig = (str(p), st.st_mtime_ns, st.st_size)
        if symcol is None:
            frame_key = (str(p), None)
            if frame_key not in _frames or _multi_loaded.get(str(p)) != sig:
                _frames[frame_key] = _load_single(p, clean_ticker)
                _multi_loaded[str(p)] = sig
            fr = _frames[frame_key]
        else:
            frame_key = (str(p), raw_sym)
            if frame_key not in _frames or _multi_loaded.get(str(p)) != sig:
                _load_multi(p, symcol, sig)
            fr = _frames.get(frame_key)
            if fr is None:
                fr = _frames.get((str(p), clean_ticker))
        if fr is not None and not fr.empty:
            by_raw.setdefault(raw_sym, []).append(fr)

    if not by_raw:
        raise DataError(f"{ticker}: no valid price rows")

    merged_by_raw = {}
    for raw_sym, fr_list in by_raw.items():
        if len(fr_list) == 1:
            merged_by_raw[raw_sym] = fr_list[0]
        else:
            sorted_frs = sorted(fr_list, key=len, reverse=True)
            comb = pd.concat(sorted_frs)
            merged_by_raw[raw_sym] = comb[~comb.index.duplicated(keep="first")].sort_index()

    ranked = sorted(
        [(df.index[-1], len(df), raw_sym, df) for raw_sym, df in merged_by_raw.items()],
        key=lambda x: (x[0], x[1]),
        reverse=True
    )
    if len(ranked) > 1:
        _duplicates[clean_ticker] = [(r, last.strftime("%Y-%m-%d"), n) for last, n, r, _ in ranked]
    else:
        _duplicates.pop(clean_ticker, None)

    winning_raw = ranked[0][2]
    winning_df = ranked[0][3]
    _chosen[clean_ticker] = winning_raw

    if config.USE_DISK_CACHE:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = config.CACHE_DIR / "prices_store.pkl"
        store_dict = {clean_ticker: winning_df, (clean_ticker, None): winning_df}
        if cache_path.exists():
            try:
                existing = pd.read_pickle(cache_path)
                if isinstance(existing, dict) and "store" in existing:
                    existing["store"].update(store_dict)
                    store_dict = existing["store"]
            except Exception:
                pass
        pd.to_pickle({"store": store_dict}, cache_path)

    return winning_df


def data_quality(df: Optional[pd.DataFrame]) -> dict:
    """Small report shown in the UI/console so bad data is noticed early."""
    if df is None or len(df) == 0:
        return {
            "rows": 0, "first_date": None, "last_date": None,
            "extreme_moves": 0, "extreme_pct": 0.0,
            "gaps_over_10_days": 0, "zero_volume_days": 0
        }
    ret = np.log(df["close"]).diff().dropna()
    gaps = df.index.to_series().diff().dt.days.dropna()
    n_ext = int((ret.abs() > config.RETURN_CLIP).sum())
    return {
        "rows": int(len(df)),
        "first_date": df.index[0].strftime("%Y-%m-%d"),
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "extreme_moves": n_ext,
        "extreme_pct": round(n_ext / len(ret) * 100, 3) if len(ret) else 0.0,
        "gaps_over_10_days": int((gaps > 10).sum()),
        "zero_volume_days": int((df["volume"] == 0).sum()),
    }


def assess(q: dict, today: Optional[pd.Timestamp] = None) -> dict:
    """Turn data_quality numbers into {"status": OK|WARN|FAIL, "reasons": [...], "stale": bool}.

    FAIL: no valid rows or fewer than MIN_HISTORY_ROWS.
    WARN: extreme moves above WARN_EXTREME_PCT of days, more than WARN_GAP_COUNT long gaps,
          or last row older than STALE_DAYS.
    """
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    if q["rows"] == 0:
        return {"status": "FAIL", "reasons": ["no valid price rows"], "stale": False}
    if q["rows"] < config.MIN_HISTORY_ROWS:
        return {"status": "FAIL", "reasons": [f"only {q['rows']} rows (need {config.MIN_HISTORY_ROWS})"], "stale": False}
    reasons, stale = [], False
    if q.get("extreme_pct", 0.0) > config.WARN_EXTREME_PCT:
        reasons.append(f"{q['extreme_moves']} extreme moves ({q.get('extreme_pct', 0.0)}% of days): possible splits/bonus or illiquidity")
    if q["gaps_over_10_days"] > config.WARN_GAP_COUNT:
        reasons.append(f"{q['gaps_over_10_days']} gaps longer than 10 days")
    if q.get("last_date"):
        age = (today - pd.Timestamp(q["last_date"])).days
        if age > config.STALE_DAYS:
            stale = True
            reasons.append(f"stale: last date {q['last_date']} is {age} days old")
    return {"status": "WARN" if reasons else "OK", "reasons": reasons, "stale": stale}

