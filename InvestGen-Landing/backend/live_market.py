"""Optional pyPSX live-market adapter.

Live quotes and intraday candles are kept separate from daily historical CSVs so
live ticks cannot silently contaminate backtests or calibration datasets.

Notes:
- Stock quotes and index quotes can have different provider payload shapes.
- This adapter recognizes common top-level and nested price fields, including
  index-specific fields, without inventing a price when none is supplied.
- Failed quotes are briefly cached to avoid hammering the provider for symbols
  it does not support (for example, an index symbol on a stock-only endpoint).
"""
from __future__ import annotations

import importlib.util
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional


class ProviderNotConfigured(RuntimeError):
    """Raised when pyPSX credentials or package are unavailable."""


class ProviderError(RuntimeError):
    """Raised when the provider cannot supply a usable quote."""


_CACHE_TTL = max(2, int(os.getenv("INVESTOPAK_QUOTE_CACHE_TTL", "10")))
_ERROR_CACHE_TTL = max(2, int(os.getenv("INVESTOPAK_QUOTE_ERROR_CACHE_TTL", "15")))
_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_error_cache: dict[str, tuple[float, str]] = {}
_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=5, thread_name_prefix="psx-quote")
_stream = None
_stream_thread = None
_stream_error = None


def _as_number(value: Any) -> float | None:
    """Convert a scalar price/metric to float; reject blanks and non-numeric values."""
    if value is None or isinstance(value, (dict, list, tuple, set, bool)):
        return None
    try:
        if isinstance(value, str):
            value = value.replace(",", "").strip()
            if not value:
                return None
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _find_number(payload: Any, keys: tuple[str, ...], depth: int = 0) -> float | None:
    """Find the first numeric value for known keys in a nested provider payload."""
    if depth > 5:
        return None
    if isinstance(payload, Mapping):
        # Prefer direct fields so nested metadata cannot override the main quote.
        for key in keys:
            if key in payload:
                value = _as_number(payload.get(key))
                if value is not None:
                    return value
        for child in payload.values():
            if isinstance(child, Mapping):
                value = _find_number(child, keys, depth + 1)
                if value is not None:
                    return value
    elif isinstance(payload, (list, tuple)):
        for child in payload:
            value = _find_number(child, keys, depth + 1)
            if value is not None:
                return value
    return None


def _tick_to_quote(tick: Any) -> dict[str, Any]:
    def attr(*names):
        for name in names:
            value = getattr(tick, name, None)
            if value is not None:
                return value
        return None

    symbol = str(attr("symbol") or "").upper()
    raw = {
        "last": attr("price", "last", "current", "index_value"),
        "bid": attr("bid", "bid_price"),
        "ask": attr("ask", "ask_price"),
        "change": attr("change"),
        "change_pct": attr("change_percent", "change_pct"),
        "volume": attr("volume"),
        "high": attr("high"),
        "low": attr("low"),
    }
    quote = _normalise_quote(symbol, raw)
    ts = attr("timestamp")
    quote["timestamp"] = ts.isoformat() if hasattr(ts, "isoformat") else datetime.now(timezone.utc).isoformat()
    quote["source"] = "pyPSX WebSocket"
    quote["stream"] = True
    return quote


def start_stream() -> None:
    """Start one shared provider WebSocket for configured symbols in a daemon thread.

    Set INVESTOPAK_LIVE_SYMBOLS to a comma-separated list after checking provider
    symbol/entitlement limits. REST snapshots remain available if unset.
    """
    global _stream, _stream_thread, _stream_error
    symbols = [s.strip().upper() for s in os.getenv("INVESTOPAK_LIVE_SYMBOLS", "").split(",") if s.strip()]
    if not symbols or not (os.getenv("PYPSX_API_KEY_ID", "").strip() and os.getenv("PYPSX_API_SECRET_KEY", "").strip()):
        return
    if _stream_thread and _stream_thread.is_alive():
        return
    try:
        from pypsx import LiveFeed

        feed = LiveFeed(
            api_key=os.environ["PYPSX_API_KEY_ID"],
            secret_key=os.environ["PYPSX_API_SECRET_KEY"],
            symbols=list(dict.fromkeys(symbols)),
            paper=os.getenv("PYPSX_MODE", "paper").lower() != "live",
        )

        def on_tick(tick):
            try:
                quote = _tick_to_quote(tick)
                if quote["symbol"]:
                    with _lock:
                        _cache[quote["symbol"]] = (time.monotonic(), quote)
                        _error_cache.pop(quote["symbol"], None)
            except Exception as exc:
                print(f"InvestOPak: ignored malformed live tick: {exc}")

        feed.on_tick(on_tick)
        _stream = feed
        _stream_error = None
        _stream_thread = threading.Thread(target=feed.start, name="psx-live-feed", daemon=True)
        _stream_thread.start()
    except Exception as exc:
        _stream_error = str(exc)
        print(f"InvestOPak: live WebSocket could not start: {exc}")


def stop_stream() -> None:
    global _stream, _stream_thread
    feed = _stream
    if feed is not None:
        try:
            feed.stop()
        except Exception:
            pass
    _stream = None
    _stream_thread = None


def _provider():
    key_id = os.getenv("PYPSX_API_KEY_ID", "").strip()
    secret = os.getenv("PYPSX_API_SECRET_KEY", "").strip()
    if not key_id or not secret:
        raise ProviderNotConfigured(
            "Live market data is not configured. Set PYPSX_API_KEY_ID and "
            "PYPSX_API_SECRET_KEY on the backend, then restart it."
        )
    try:
        import pypsx
    except ImportError as exc:
        raise ProviderNotConfigured("Install the pypsx package from backend/requirements.txt.") from exc
    return pypsx


def provider_status() -> dict[str, Any]:
    configured = bool(os.getenv("PYPSX_API_KEY_ID", "").strip() and os.getenv("PYPSX_API_SECRET_KEY", "").strip())
    try:
        installed = importlib.util.find_spec("pypsx") is not None
    except (ImportError, ValueError):
        installed = False
    return {
        "provider": "pyPSX" if configured and installed else None,
        "configured": configured and installed,
        "credentials_present": configured,
        "sdk_installed": installed,
        "quote_cache_ttl_seconds": _CACHE_TTL,
        "quote_error_cache_ttl_seconds": _ERROR_CACHE_TTL,
        "websocket_configured": bool(os.getenv("INVESTOPAK_LIVE_SYMBOLS", "").strip()),
        "websocket_running": bool(_stream_thread and _stream_thread.is_alive()),
        "websocket_error": _stream_error,
        "historical_data_mutated": False,
        "index_source_mode": _index_source_mode(),
        "index_portal_enabled": _index_source_mode() in {"auto", "portal"},
        "market_open_now": market_is_open(),
        "index_last_error": _index_last_error,
        "note": (
            "A quote is only marked live when returned successfully by the configured provider. "
            "Index symbols may require a provider-specific index endpoint or entitlement. "
            "Confirm that your provider plan and PSX licence permit your intended display/redistribution."
        ),
    }


def _normalise_quote(symbol: str, raw: Any) -> dict[str, Any]:
    """Normalize stock or index quote data without fabricating a last price."""
    if not isinstance(raw, Mapping):
        try:
            raw = dict(raw)
        except Exception as exc:
            raise ProviderError(f"Provider returned an unsupported quote payload for {symbol} ({type(raw).__name__}).") from exc

    # Common pyPSX stock quote keys, plus aliases seen in index-style responses.
    price_keys = ("last", "price", "current", "current_price", "currentPrice", "last_price", "lastPrice", "close")
    if symbol in {"KSE100", "KSE-100", "KSE 100", "KSE100INDEX", "KSE-100-INDEX"}:
        price_keys = (
            "index_value", "current_index", "index_level", "current_value", "last_value",
            "last", "price", "current", "current_price", "currentPrice", "last_price",
            "lastPrice", "close", "value", "index",
        ) + price_keys

    last = _find_number(raw, tuple(dict.fromkeys(price_keys)))
    if last is None:
        if os.getenv("INVESTOPAK_DEBUG_QUOTES", "").strip().lower() in {"1", "true", "yes", "on"}:
            print(f"[pyPSX DEBUG] symbol={symbol}, type={type(raw).__name__}, response={raw!r}")
        raise ProviderError(
            f"Provider quote for {symbol} did not contain a recognizable last price. "
            "The provider may not support this index through get_quote()."
        )

    def num(*keys):
        return _find_number(raw, keys)

    timestamp = None
    for container in (raw, raw.get("raw") if isinstance(raw.get("raw"), Mapping) else {},
                      raw.get("tick") if isinstance(raw.get("tick"), Mapping) else {}):
        timestamp = container.get("timestamp") or container.get("timestamp_ms") or container.get("time")
        if timestamp is not None:
            break
    if isinstance(timestamp, (int, float)):
        # pyPSX commonly provides epoch milliseconds; handle seconds too.
        seconds = timestamp / 1000 if timestamp > 10_000_000_000 else timestamp
        try:
            timestamp = datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()
        except (ValueError, OSError, OverflowError):
            timestamp = None
    elif hasattr(timestamp, "isoformat"):
        timestamp = timestamp.isoformat()
    elif timestamp is not None:
        timestamp = str(timestamp)

    return {
        "symbol": symbol,
        "last": last,
        "bid": num("bid", "bid_price"),
        "ask": num("ask", "ask_price"),
        "change": num("change", "change_value", "index_change"),
        "change_pct": num("change_pct", "change_percent", "changePercent", "percent_change"),
        "volume": num("volume", "total_volume"),
        "high": num("high", "day_high"),
        "low": num("low", "day_low"),
        "open": num("open", "day_open", "open_price"),
        "as_of_date": _pkt_now().date().isoformat(),     # pyPSX quotes are for the current session
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "source": "pyPSX",
        "is_live": True,
    }


def get_quote(symbol: str) -> dict[str, Any]:
    symbol = symbol.strip().upper()
    if not symbol or len(symbol) > 24:
        raise ProviderError("Invalid ticker symbol.")
    # Indices are not stocks: pyPSX's get_quote() is a stock endpoint, so index levels go through
    # get_index_quote(), which knows about the index-capable sources.
    if symbol in _INDEX_ALIASES:
        return get_index_quote(_INDEX_ALIASES[symbol])

    now = time.monotonic()
    with _lock:
        item = _cache.get(symbol)
        if item and now - item[0] < _CACHE_TTL:
            return {**item[1], "cache_hit": True}
        failed = _error_cache.get(symbol)
        if failed and now - failed[0] < _ERROR_CACHE_TTL:
            raise ProviderError(failed[1])
        if failed:
            _error_cache.pop(symbol, None)

    sdk = _provider()
    try:
        raw = sdk.get_quote(symbol)
        if os.getenv("INVESTOPAK_DEBUG_QUOTES", "").strip().lower() in {"1", "true", "yes", "on"}:
            print(f"[pyPSX DEBUG] symbol={symbol}, type={type(raw).__name__}, response={raw!r}")
        quote = _normalise_quote(symbol, raw)
    except ProviderNotConfigured:
        raise
    except Exception as exc:
        message = str(exc) if isinstance(exc, ProviderError) else f"Could not fetch quote for {symbol}: {exc}"
        with _lock:
            _error_cache[symbol] = (time.monotonic(), message)
        raise ProviderError(message) from exc

    with _lock:
        _cache[symbol] = (time.monotonic(), quote)
        _error_cache.pop(symbol, None)
    return {**quote, "cache_hit": False}


def get_quotes(symbols: list[str]) -> dict[str, Any]:
    # Deduplicate while preserving order; callers should keep batches bounded.
    symbols = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
    _provider()  # fail fast if credentials/SDK are missing
    quotes, errors = {}, {}
    futures = {_executor.submit(get_quote, symbol): symbol for symbol in symbols}
    for future in as_completed(futures):
        symbol = futures[future]
        try:
            quotes[symbol] = future.result()
        except Exception as exc:
            errors[symbol] = str(exc)
    return {
        "quotes": [quotes[s] for s in symbols if s in quotes],
        "errors": errors,
        "requested": symbols,
        "received_at": datetime.now(timezone.utc).isoformat(),
        "source": "pyPSX",
    }


def get_intraday(symbol: str, period: str = "1d", interval: str = "5m") -> dict[str, Any]:
    symbol = symbol.strip().upper()
    sdk = _provider()
    try:
        frame = sdk.get_intraday(symbol, period=period, interval=interval)
    except Exception as exc:
        raise ProviderError(f"Could not fetch intraday candles for {symbol}: {exc}") from exc
    if frame is None or getattr(frame, "empty", True):
        return {
            "symbol": symbol,
            "candles": [],
            "source": "pyPSX",
            "is_live": False,
            "note": "Provider returned no intraday candles for this symbol/window.",
        }

    candles = []
    for _, row in frame.iterrows():
        def value(key):
            return _as_number(row.get(key))

        dt = row.get("datetime", row.name)
        if hasattr(dt, "isoformat"):
            dt = dt.isoformat()
        candles.append({
            "time": str(dt),
            "open": value("open"),
            "high": value("high"),
            "low": value("low"),
            "close": value("close"),
            "volume": value("volume"),
        })
    return {
        "symbol": symbol,
        "candles": candles,
        "source": "pyPSX",
        "is_live": True,
        "interval": interval,
        "period": period,
        "received_at": datetime.now(timezone.utc).isoformat(),
        "historical_data_mutated": False,
    }


# ---------------------------------------------------------------------------------------------
# Index levels (KSE-100 and friends)
#
# Why a separate path: the pyPSX SDK exposes stock quotes and index *constituents* (get_index_symbols),
# but no index level, so get_quote("KSE100") can never succeed and the dashboard stayed on "unavailable".
# Sources, in order (INVESTOPAK_INDEX_SOURCE = auto | pypsx | portal | off, default auto):
#   1. pyPSX get_quote(), tried once and then not retried for 10 minutes if it does not understand the index.
#   2. PSX Data Portal public time-series (dps.psx.com.pk/timeseries/int|eod/<INDEX>), the same feed the
#      portal's own charts use. It is undocumented, so every field is parsed defensively.
# LICENSING: PSX requires a data licence to redistribute live/delayed market data in a public product.
# Keep this for local/academic use, or set INVESTOPAK_INDEX_SOURCE=off (or get a licensed feed) before
# exposing it publicly. Requests are one at a time, cached, and stop for 5 minutes if PSX answers 429/503.
# ---------------------------------------------------------------------------------------------
_INDEX_ALIASES = {
    "KSE100": "KSE100", "KSE-100": "KSE100", "KSE 100": "KSE100", "KSE100INDEX": "KSE100", "KSE-100-INDEX": "KSE100",
    "KSE30": "KSE30", "KSE-30": "KSE30", "KMI30": "KMI30", "KMI-30": "KMI30", "ALLSHR": "ALLSHR",
}
_PKT = timezone(timedelta(hours=5))
_PORTAL = os.getenv("INVESTOPAK_PORTAL_URL", "https://dps.psx.com.pk").rstrip("/")
_INDEX_TTL_OPEN = max(5, int(os.getenv("INVESTOPAK_INDEX_CACHE_TTL", "20")))      # seconds while PSX trades
_INDEX_TTL_CLOSED = 300                                                           # nothing changes after the bell
_EOD_TTL = 3600
_index_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_eod_cache: dict[str, tuple[float, list]] = {}
_index_lock = threading.Lock()
_pypsx_index_block_until = 0.0
_portal_block_until = 0.0
_index_last_error: Optional[str] = None


def _index_source_mode() -> str:
    mode = os.getenv("INVESTOPAK_INDEX_SOURCE", "auto").strip().lower()
    return mode if mode in {"auto", "pypsx", "portal", "off"} else "auto"


def _pkt_now() -> datetime:
    return datetime.now(_PKT)


def market_is_open(now: Optional[datetime] = None) -> bool:
    """PSX regular session in Pakistan time. Mon-Thu 09:15-15:30, Fri 09:15-16:30 (split session, the
    Jummah break is not modelled). Public holidays are not modelled either: on a holiday inside these
    hours the stale tick age keeps the quote from being labelled live."""
    now = (now or _pkt_now()).astimezone(_PKT)
    if now.weekday() >= 5:
        return False
    minutes = now.hour * 60 + now.minute
    end = 16 * 60 + 30 if now.weekday() == 4 else 15 * 60 + 30
    return 9 * 60 + 15 <= minutes <= end


def _http_json(url: str, timeout: float = 6.0) -> Any:
    """GET a JSON document from the portal. 429/503 start a 5 minute cooldown (we stand down, never retry)."""
    global _portal_block_until
    if time.monotonic() < _portal_block_until:
        raise ProviderError("PSX Data Portal asked us to slow down; pausing requests for a few minutes.")
    req = urllib.request.Request(url, headers={
        "User-Agent": "InvestOPak-FYP/1.0 (academic project; low-rate cached index poll)",
        "Accept": "application/json,text/plain,*/*",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        if exc.code in (429, 503):
            _portal_block_until = time.monotonic() + 300
        raise ProviderError(f"PSX Data Portal returned HTTP {exc.code} for {url.rsplit('/', 3)[-3]}.") from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise ProviderError(f"PSX Data Portal is not reachable: {exc}") from exc


def _rows(payload: Any) -> list:
    """Pull the list of series rows out of {"status":1,"data":[...]} (or a bare list)."""
    if isinstance(payload, Mapping):
        payload = payload.get("data", payload.get("rows", []))
    return payload if isinstance(payload, list) else []


def _row_ts_value(row: Any, value_keys: tuple[str, ...]) -> Optional[tuple[float, float]]:
    """(epoch seconds, value) from [ts, value, ...] or {"timestamp":..., "price":...}."""
    ts = val = None
    if isinstance(row, (list, tuple)) and len(row) >= 2:
        ts, val = _as_number(row[0]), _as_number(row[1])
    elif isinstance(row, Mapping):
        ts = _as_number(row.get("timestamp", row.get("time", row.get("date"))))
        for k in value_keys:
            val = _as_number(row.get(k))
            if val is not None:
                break
    if ts is None or val is None or val <= 0:
        return None
    return (ts / 1000.0 if ts > 1e11 else ts), val


def _epoch_to_instant(ts: float, now_utc: datetime) -> datetime:
    """The portal's epoch may be a true instant or Pakistan wall-clock written as if it were UTC. A tick
    cannot be from the future, so a timestamp more than an hour ahead of now is the wall-clock kind."""
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    if dt - now_utc > timedelta(hours=1):
        dt -= timedelta(hours=5)
    return dt


def _previous_close(index: str, session_day) -> Optional[float]:
    """Last official close before the session day: portal EOD series, else the local daily CSV."""
    now = time.monotonic()
    cached = _eod_cache.get(index)
    rows = cached[1] if cached and now - cached[0] < _EOD_TTL else None
    if rows is None:
        try:
            parsed = []
            for r in _rows(_http_json(f"{_PORTAL}/timeseries/eod/{index}")):
                tv = _row_ts_value(r, ("close", "price", "value"))
                if tv:
                    parsed.append((datetime.fromtimestamp(tv[0], tz=timezone.utc).date(), tv[1]))
            rows = sorted(parsed)
            _eod_cache[index] = (now, rows)
        except ProviderError:
            rows = []
    prior = [v for d, v in rows if d < session_day]
    if prior:
        return prior[-1]
    # Local fallback: only trust the CSV if its newest row is the previous trading day (within a long weekend).
    try:
        from . import data_loader
        df = data_loader.load_stock(index)
        before = df[df.index.date < session_day]
        if len(before) and (session_day - before.index[-1].date()).days <= 5:
            return float(before["close"].iloc[-1])
    except Exception:
        pass
    return None


def _portal_index_quote(index: str) -> dict[str, Any]:
    raw = _rows(_http_json(f"{_PORTAL}/timeseries/int/{index}"))
    ticks = [tv for tv in (_row_ts_value(r, ("price", "value", "close", "last")) for r in raw) if tv]
    if not ticks:
        raise ProviderError(f"PSX Data Portal returned no intraday ticks for {index}.")
    ticks.sort(key=lambda t: t[0])
    now_utc = datetime.now(timezone.utc)
    last_ts, last = ticks[-1]
    instant = _epoch_to_instant(last_ts, now_utc)
    session_day = datetime.fromtimestamp(last_ts, tz=timezone.utc).date()
    today = [v for ts, v in ticks if datetime.fromtimestamp(ts, tz=timezone.utc).date() == session_day]
    prev = _previous_close(index, session_day)
    change = (last - prev) if prev else None
    age = max(0.0, (now_utc - instant).total_seconds())
    live = market_is_open() and age <= 20 * 60
    return {
        "symbol": index, "last": last,
        "open": today[0] if today else None, "high": max(today) if today else None, "low": min(today) if today else None,
        "previous_close": prev, "change": change,
        "change_pct": (change / prev * 100) if prev else None,
        "timestamp": instant.isoformat(), "as_of_date": session_day.isoformat(),
        "age_seconds": int(age), "is_live": live, "market_open": market_is_open(),
        "status": "live" if live else "last_close",
        "source": "PSX Data Portal", "is_index": True,
    }


def _pypsx_index_quote(index: str) -> dict[str, Any]:
    global _pypsx_index_block_until
    if time.monotonic() < _pypsx_index_block_until:
        raise ProviderError("pyPSX does not provide index levels (skipped).")
    try:
        quote = _normalise_quote(index, _provider().get_quote(index))
    except ProviderNotConfigured:
        raise
    except Exception as exc:
        _pypsx_index_block_until = time.monotonic() + 600       # stop asking every request; try again in 10 min
        raise ProviderError(f"pyPSX has no index quote for {index}: {exc}") from exc
    quote.update(is_index=True, status="live" if quote.get("is_live") else "last_close", market_open=market_is_open())
    return quote


def get_index_quote(index: str = "KSE100") -> dict[str, Any]:
    """Latest KSE-100 (or other index) level. Raises ProviderError if no source can supply one."""
    global _index_last_error
    index = _INDEX_ALIASES.get(index.strip().upper(), index.strip().upper())
    mode = _index_source_mode()
    if mode == "off":
        raise ProviderNotConfigured("Live index data is switched off (INVESTOPAK_INDEX_SOURCE=off).")
    now = time.monotonic()
    ttl = _INDEX_TTL_OPEN if market_is_open() else _INDEX_TTL_CLOSED
    with _index_lock:
        hit = _index_cache.get(index)
        if hit and now - hit[0] < ttl:
            return {**hit[1], "cache_hit": True}

    errors = []
    sources = {"auto": ("pypsx", "portal"), "pypsx": ("pypsx",), "portal": ("portal",)}[mode]
    for name in sources:
        try:
            quote = _pypsx_index_quote(index) if name == "pypsx" else _portal_index_quote(index)
        except ProviderNotConfigured as exc:
            errors.append(str(exc))
            continue
        except ProviderError as exc:
            errors.append(str(exc))
            continue
        with _index_lock:
            _index_cache[index] = (time.monotonic(), quote)
        _index_last_error = None
        return {**quote, "cache_hit": False}
    _index_last_error = " | ".join(dict.fromkeys(errors)) or "no index source available"
    # A stale-but-real previous answer beats an error while the market is closed.
    with _index_lock:
        hit = _index_cache.get(index)
    if hit and not market_is_open():
        return {**hit[1], "cache_hit": True, "stale": True}
    raise ProviderError(f"No live {index} level available: {_index_last_error}")
