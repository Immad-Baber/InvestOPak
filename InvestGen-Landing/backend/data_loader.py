"""Load, clean and validate per-stock OHLCV CSV files from backend/data/stocks/.

Supported layouts
  * one stock per file         -> ticker = file name (LUCK.csv)
  * many stocks in one file    -> a Symbol/Ticker column splits it
  * "PSX:FFC" style symbols    -> exposed as "FFC" (see config.SYMBOL_PREFIX_STRIP)
  * the same ticker in two sources -> the one with the later last date wins (listed in duplicates())

Column names are matched case-insensitively with common aliases; numbers with thousands
separators ("1,234.50") and several date formats are handled. Problems never crash a whole
scan: a bad file is reported as skipped, a bad ticker raises DataError for that ticker only.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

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
SYMBOL_ALIASES = ["symbol", "ticker", "code", "scrip", "stock", "company", "name"]

_DATE_FORMATS = [
    "%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%m-%d-%Y",
    "%d-%b-%Y", "%d %b %Y", "%b %d, %Y", "%d-%b-%y", "%d/%m/%y", "%m/%d/%y",
    "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S",
]


class DataError(Exception):
    """A file or ticker cannot be used; the message says why."""


_index_cache: dict = {"sig": None, "map": {}, "skipped": [], "info": []}
_frames: Dict[tuple, pd.DataFrame] = {}      # (path, raw symbol or None) -> cleaned frame
_loaded: Dict[str, tuple] = {}               # (unused, kept for compatibility)
_duplicates: Dict[str, list] = {}            # ticker -> [(raw symbol, last date, rows)], first = kept
_chosen: Dict[str, str] = {}                 # ticker -> raw symbol that was used
_store: Dict[tuple, pd.DataFrame] = {}       # (ticker, raw symbol) -> merged clean frame
_file_errors: Dict[str, str] = {}            # file name -> why it could not be parsed
_store_sig = None
STORE_VERSION = 2


def reset_cache() -> None:
    """Forget everything (used by tests and when the data folder changes)."""
    _index_cache.update(sig=None, map={}, skipped=[], info=[])
    global _store_sig
    _frames.clear(); _loaded.clear(); _duplicates.clear(); _chosen.clear()
    _store.clear(); _file_errors.clear(); _store_sig = None


# ----------------------------------------------------------------------------- small helpers
def normalize_symbol(sym: str) -> str:
    s = str(sym).strip().upper()
    for p in config.SYMBOL_PREFIX_STRIP:
        if s.startswith(p.upper()):
            s = s[len(p):]
    return s


def _ticker_from_path(p: Path) -> str:
    return re.split(r"[ _]", p.stem.upper().strip())[0]          # "LUCK_2000-2026" -> "LUCK"


def _num(s: pd.Series) -> pd.Series:
    """Text -> numbers. Fast path first; strip thousands commas / % signs only if that lost values."""
    out = pd.to_numeric(s, errors="coerce")
    if out.isna().sum() > s.isna().sum():
        cleaned = s.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip()
        out = out.fillna(pd.to_numeric(cleaned, errors="coerce"))
    return out


def _find_col(columns, key, aliases=None):
    lowered = {c.lower().strip(): c for c in columns}
    for alias in (aliases or ALIASES[key]):
        if alias in lowered:
            return lowered[alias]
    return None


def _detect_date_format(s: pd.Series):
    """strptime format that parses the most rows, or None if nothing fits well."""
    s = s.dropna().astype(str).str.strip()
    if len(s) > 4000:
        s = s.iloc[:: len(s) // 4000]                    # spread-out sample, includes days > 12
    best, best_n = None, -1
    for fmt in _DATE_FORMATS:
        n = int(pd.to_datetime(s, format=fmt, errors="coerce").notna().sum())
        if n > best_n:
            best, best_n = fmt, n
    return best if best_n >= 0.8 * len(s) else None


def _parse_dates(s: pd.Series, fmt=None) -> pd.Series:
    """pandas' own guessing reads 03/01/2000 as March 1st and silently corrupts DD/MM/YYYY files,
    so we choose the format ourselves (ties prefer day-first, the Pakistani convention).
    Rows that do not fit the chosen format get a second chance as ISO dates, because some files
    mix "2000-08-15" and "2000-08-15 00:00:00"."""
    s = s.astype(str).str.strip()
    fmt = fmt or _detect_date_format(s)
    d = pd.to_datetime(s, format=fmt, errors="coerce") if fmt else pd.to_datetime(s, errors="coerce", format="mixed")
    miss = d.isna()
    if miss.any():
        d[miss] = pd.to_datetime(s[miss], errors="coerce", format="ISO8601")
    return d


def _check_dates(bad: int, total: int, label: str) -> None:
    if total and bad / total > 0.2:
        raise DataError(f"{label}: {bad} of {total} dates ({bad / total:.0%}) could not be parsed")


# ----------------------------------------------------------------------------- scanning
def _scan() -> dict:
    """Find every CSV and decide which tickers it provides. Cheap: only headers and the symbol column."""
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
            skipped.append((p.name, f"missing column(s): {', '.join(missing)} (not a price file? maybe financial statements)", cols[:12]))
            continue
        if sym is not None:
            raw = pd.read_csv(p, usecols=[sym], dtype=str)[sym].dropna().str.strip().str.upper().unique()
            for r in raw:
                tmap.setdefault(normalize_symbol(r), []).append((p, sym, r))
            info.append((p.name, f"{len(raw)} symbols (split by column '{sym}')", c))
        else:
            r = _ticker_from_path(p)
            tmap.setdefault(normalize_symbol(r), []).append((p, None, r))
            info.append((p.name, "single stock", c))
    _index_cache.update(sig=sig, map=tmap, skipped=skipped, info=info)
    return _index_cache


def list_tickers() -> List[str]:
    return sorted(_scan()["map"].keys())


def skipped_files() -> list:
    return _scan()["skipped"]


def file_info() -> list:
    return _scan()["info"]


def raw_symbols(ticker: str) -> List[str]:
    """All source symbols behind a ticker, e.g. ['PACE', 'PSX:PACE']."""
    return [r for _, _, r in _scan()["map"].get(normalize_symbol(ticker), [])]


def duplicates() -> Dict[str, list]:
    return dict(_duplicates)


def chosen_source(ticker: str) -> Optional[str]:
    return _chosen.get(normalize_symbol(ticker))


# ----------------------------------------------------------------------------- cleaning / loading
def _finish(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a frame that already has numeric date/open/high/low/close/volume columns."""
    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] > 0]
    df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    for k in ("open", "high", "low"):                     # 0 / blank OHL on some days -> use close
        df.loc[~(df[k] > 0), k] = np.nan
        df[k] = df[k].fillna(df["close"])
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df["volume"] = df["volume"].fillna(0).clip(lower=0)
    df = df.set_index("date")
    df.index.name = "date"
    return df


def _load_single(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype=str, skipinitialspace=True)
    c = {k: _find_col(raw.columns, k) for k in ALIASES}
    d = _parse_dates(raw[c["date"]]) if len(raw) else pd.Series([], dtype="datetime64[ns]")
    _check_dates(int(d.isna().sum()), len(raw), path.name)
    df = pd.DataFrame({"date": d})
    for k in ("open", "high", "low", "close", "volume"):
        df[k] = _num(raw[c[k]]) if c[k] is not None else np.nan
    return _finish(df)


def _load_multi(path: Path, symcol: str) -> None:
    """Parse a many-stocks-in-one-file CSV in chunks; cache one clean frame per source symbol."""
    head = pd.read_csv(path, nrows=0, dtype=str).columns
    c = {k: _find_col(head, k) for k in ALIASES}
    use = [x for x in dict.fromkeys([symcol, *c.values()]) if x]
    fmt, parts, total, bad = None, {}, 0, 0
    for chunk in pd.read_csv(path, usecols=use, dtype=str, chunksize=250_000, skipinitialspace=True):
        if fmt is None:
            fmt = _detect_date_format(chunk[c["date"]])
        d = _parse_dates(chunk[c["date"]], fmt)
        total += len(chunk); bad += int(d.isna().sum())
        sub = pd.DataFrame({"sym": chunk[symcol].astype(str).str.strip().str.upper(), "date": d})
        for k in ("open", "high", "low", "close", "volume"):
            sub[k] = _num(chunk[c[k]]) if c[k] is not None else np.nan
        for sym, g in sub.groupby("sym"):
            parts.setdefault(sym, []).append(g.drop(columns="sym"))
    _check_dates(bad, total, path.name)
    for sym, gs in parts.items():
        _frames[(str(path), sym)] = _finish(pd.concat(gs, ignore_index=True))


def _parse_file(path: Path, symcol: Optional[str]) -> None:
    """Parse one CSV completely into _frames (keyed by (path, raw symbol))."""
    if symcol is None:
        _frames[(str(path), None)] = _load_single(path)
    else:
        _load_multi(path, symcol)


def _merge_same_symbol(frames: List[pd.DataFrame]) -> pd.DataFrame:
    """Yearly slices of one symbol are stitched together; on duplicate dates the row from the
    largest file wins (the full-history file is more trustworthy than a slice)."""
    frames = sorted(frames, key=len, reverse=True)
    if len(frames) == 1:
        return frames[0]
    out = pd.concat(frames)
    return out[~out.index.duplicated(keep="first")].sort_index()


def _signature() -> tuple:
    return (STORE_VERSION, _scan()["sig"], config.SYMBOL_PREFIX_STRIP)


def _build_store(log=print) -> None:
    idx = _scan()
    paths = {}
    for cands in idx["map"].values():
        for p, symcol, _ in cands:
            paths[str(p)] = (p, symcol)
    log(f"Building the price store from {len(paths)} file(s). One-time job, the result is cached on disk...")
    _frames.clear(); _file_errors.clear(); _store.clear()
    for k, (p, symcol) in enumerate(sorted(paths.values(), key=lambda x: str(x[0])), 1):
        try:
            _parse_file(p, symcol)
        except DataError as e:
            _file_errors[p.name] = str(e)
        except Exception as e:                                           # noqa
            _file_errors[p.name] = f"unreadable: {e}"
        if k % 5 == 0 or k == len(paths):
            log(f"  parsed {k}/{len(paths)} files")
    for t, cands in idx["map"].items():
        by_raw: Dict[str, list] = {}
        for p, symcol, raw in cands:
            fr = _frames.get((str(p), None if symcol is None else raw))
            if fr is not None and not fr.empty:
                by_raw.setdefault(raw, []).append(fr)
        for raw, frs in by_raw.items():
            _store[(t, raw)] = _merge_same_symbol(frs)
    _frames.clear()
    log(f"Store ready: {len(_store)} symbol series.")


def ensure_store(log=print) -> None:
    """Make the merged price store available: memory -> disk cache -> build (and save)."""
    global _store_sig
    sig = _signature()
    if _store_sig == sig and _store:
        return
    cache = config.CACHE_DIR / "prices_store.pkl"
    if config.USE_DISK_CACHE and cache.exists():
        try:
            blob = pd.read_pickle(cache)
            if blob["sig"] == sig:
                _store.clear(); _store.update(blob["store"]); _file_errors.update(blob["errors"])
                _store_sig = sig
                return
        except Exception:                                                # noqa: stale/corrupt cache -> rebuild
            pass
    _build_store(log)
    _store_sig = sig
    if config.USE_DISK_CACHE:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        pd.to_pickle({"sig": sig, "store": dict(_store), "errors": dict(_file_errors)}, cache)


def file_errors() -> Dict[str, str]:
    ensure_store()
    return dict(_file_errors)


def load_stock(ticker: str, prefix: Optional[str] = None) -> pd.DataFrame:
    """Clean OHLCV frame indexed by date (ascending).

    KeyError  -> unknown ticker.   DataError -> known ticker but no usable rows.
    prefix    -> only use source symbols starting with it (e.g. "PSX:" to ignore stale plain symbols).
    If a ticker exists under several source symbols (PACE and PSX:PACE) the one with the later
    last date wins (then more rows); the others are listed in duplicates().
    """
    t = normalize_symbol(ticker)
    cands = _scan()["map"].get(t)
    if cands and prefix:
        cands = [x for x in cands if x[2].startswith(prefix.upper())]
    if not cands:
        raise KeyError(t)
    ensure_store()
    usable = [(df.index[-1], len(df), raw, df) for raw in dict.fromkeys(c[2] for c in cands)
              if (df := _store.get((t, raw))) is not None]
    if not usable:
        why = "; ".join(f"{n}: {m}" for n, m in _file_errors.items() if t in n.upper()) or ""
        raise DataError(why or f"{t}: no valid price rows")
    usable.sort(key=lambda x: (x[0], x[1]), reverse=True)
    if len(usable) > 1:
        _duplicates[t] = [(r, last.strftime("%Y-%m-%d"), n) for last, n, r, _ in usable]
    else:
        _duplicates.pop(t, None)
    _chosen[t] = usable[0][2]
    return usable[0][3]


# ----------------------------------------------------------------------------- quality
def data_quality(df: Optional[pd.DataFrame]) -> dict:
    """Numbers describing a frame. Safe on an empty frame (rows = 0)."""
    if df is None or len(df) == 0:
        return {"rows": 0, "first_date": None, "last_date": None, "extreme_moves": 0,
                "extreme_pct": 0.0, "gaps_over_10_days": 0, "zero_volume_days": 0}
    ret = np.log(df["close"]).diff().dropna()
    gaps = df.index.to_series().diff().dt.days.dropna()
    n_ext = int((ret.abs() > config.RETURN_CLIP).sum())
    return {
        "rows": int(len(df)),
        "first_date": df.index[0].strftime("%Y-%m-%d"),
        "last_date": df.index[-1].strftime("%Y-%m-%d"),
        "extreme_moves": n_ext,                                       # possible unadjusted splits/bonus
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
    if q["extreme_pct"] > config.WARN_EXTREME_PCT:
        reasons.append(f"{q['extreme_moves']} extreme moves ({q['extreme_pct']}% of days): possible splits/bonus or illiquidity")
    if q["gaps_over_10_days"] > config.WARN_GAP_COUNT:
        reasons.append(f"{q['gaps_over_10_days']} gaps longer than 10 days")
    age = (today - pd.Timestamp(q["last_date"])).days
    if age > config.STALE_DAYS:
        stale = True
        reasons.append(f"stale: last date {q['last_date']} is {age} days old")
    return {"status": "WARN" if reasons else "OK", "reasons": reasons, "stale": stale}
