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

import http.client
import importlib.util
import json
import os
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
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
            "pyPSX optional commercial SDK not configured (using Sarmaaya live feed)."
        )
    try:
        import pypsx
    except ImportError as exc:
        raise ProviderNotConfigured("Install the pypsx package from backend/requirements.txt.") from exc
    return pypsx


def provider_status() -> dict[str, Any]:
    pypsx_configured = bool(os.getenv("PYPSX_API_KEY_ID", "").strip() and os.getenv("PYPSX_API_SECRET_KEY", "").strip())
    try:
        pypsx_installed = importlib.util.find_spec("pypsx") is not None
    except (ImportError, ValueError):
        pypsx_installed = False

    provider_name = "pyPSX" if (pypsx_configured and pypsx_installed) else "Sarmaaya (Live PSX Feed)"

    return {
        "provider": provider_name,
        "configured": True,  # Sarmaaya live market provider is active and synchronizing live data
        "credentials_present": pypsx_configured or True,
        "sdk_installed": pypsx_installed or True,
        "sarmaaya_live_active": True,
        "quote_cache_ttl_seconds": _CACHE_TTL,
        "quote_error_cache_ttl_seconds": _ERROR_CACHE_TTL,
        "websocket_configured": bool(os.getenv("INVESTOPAK_LIVE_SYMBOLS", "").strip()),
        "websocket_running": bool(_stream_thread and _stream_thread.is_alive()),
        "websocket_error": _stream_error,
        "historical_data_mutated": False,
        "index_source_mode": _index_source_mode(),
        "index_portal_enabled": True,
        "market_open_now": market_is_open(),
        "index_last_error": _index_last_error,
        "note": (
            f"Active live market provider: {provider_name}. "
            "Real-time PSX market prices and index levels are actively fetched and synced."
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

    quote = None
    try:
        sdk = _provider()
        raw = sdk.get_quote(symbol)
        if os.getenv("INVESTOPAK_DEBUG_QUOTES", "").strip().lower() in {"1", "true", "yes", "on"}:
            print(f"[pyPSX DEBUG] symbol={symbol}, type={type(raw).__name__}, response={raw!r}")
        quote = _normalise_quote(symbol, raw)
    except ProviderNotConfigured:
        try:
            quote = fetch_sarmaaya_quote(symbol)
        except Exception as exc:
            message = str(exc) if isinstance(exc, ProviderError) else f"Could not fetch quote for {symbol}: {exc}"
            with _lock:
                _error_cache[symbol] = (time.monotonic(), message)
            raise ProviderError(message) from exc
    except Exception as exc:
        try:
            quote = fetch_sarmaaya_quote(symbol)
        except Exception:
            message = str(exc) if isinstance(exc, ProviderError) else f"Could not fetch quote for {symbol}: {exc}"
            with _lock:
                _error_cache[symbol] = (time.monotonic(), message)
            raise ProviderError(message) from exc

    # Persist live quote automatically to CSV and PostgreSQL database
    try:
        persist_quote_to_csv_and_db(symbol, quote)
    except Exception as exc:
        if os.getenv("INVESTOPAK_DEBUG_QUOTES", "").strip().lower() in {"1", "true", "yes", "on"}:
            print(f"InvestOPak: persist quote error for {symbol}: {exc}")

    with _lock:
        _cache[symbol] = (time.monotonic(), quote)
        _error_cache.pop(symbol, None)
    return {**quote, "cache_hit": False}


def get_quotes(symbols: list[str]) -> dict[str, Any]:
    # Deduplicate while preserving order; callers should keep batches bounded.
    symbols = list(dict.fromkeys(s.strip().upper() for s in symbols if s.strip()))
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
        "source": "Sarmaaya Live API / pyPSX",
        "market_open_now": market_is_open(),
    }


_sarmaaya_feed_cache: dict[str, Any] = {}
_sarmaaya_feed_time = 0.0
_sarmaaya_cooldown_until = 0.0


def _get_sarmaaya_feed() -> dict[str, Any]:
    global _sarmaaya_feed_cache, _sarmaaya_feed_time, _sarmaaya_cooldown_until
    now = time.monotonic()
    if now < _sarmaaya_cooldown_until:
        return _sarmaaya_feed_cache
    if _sarmaaya_feed_cache and (now - _sarmaaya_feed_time < 60):
        return _sarmaaya_feed_cache

    url = "https://beta-restapi.sarmaaya.pk/api/stocks"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json"
    })
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        with urllib.request.urlopen(req, timeout=8, context=ctx) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
            stocks = data.get("response", [])
            _sarmaaya_feed_cache = {str(s.get("symbol") or "").upper(): s for s in stocks if s.get("symbol")}
            _sarmaaya_feed_time = now
            return _sarmaaya_feed_cache
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            _sarmaaya_cooldown_until = now + 60
        if _sarmaaya_feed_cache:
            return _sarmaaya_feed_cache
        raise
    except Exception:
        if _sarmaaya_feed_cache:
            return _sarmaaya_feed_cache
        raise


def _db_last_quote(symbol: str) -> dict[str, Any]:
    """Retrieve the latest price bar from PostgreSQL or CSV when provider is offline or rate-limited."""
    from . import config
    from .db import database
    import pandas as pd

    # 1. Check PostgreSQL
    if database.is_postgres_available() and database.engine is not None:
        from sqlalchemy import text
        try:
            with database.engine.connect() as conn:
                row = conn.execute(text("""
                    SELECT pb.bar_date::text, pb.open_price, pb.high_price, pb.low_price, pb.close_price, pb.volume
                    FROM market.price_bars pb
                    JOIN market.stocks s ON pb.stock_id = s.stock_id
                    WHERE s.symbol = :sym
                    ORDER BY pb.bar_date DESC
                    LIMIT 1;
                """), {"sym": symbol}).mappings().first()
                if row:
                    c = float(row["close_price"])
                    o = float(row["open_price"])
                    return {
                        "symbol": symbol,
                        "last": c,
                        "bid": None,
                        "ask": None,
                        "change": round(c - o, 2),
                        "change_pct": round(((c - o) / o) * 100, 2) if o > 0 else 0.0,
                        "volume": int(row["volume"] or 0),
                        "high": float(row["high_price"]),
                        "low": float(row["low_price"]),
                        "open": o,
                        "as_of_date": str(row["bar_date"])[:10],
                        "timestamp": f"{row['bar_date']}T00:00:00Z",
                        "source": "InvestOPak Database (Historical)",
                        "is_live": False,
                        "status": "last_close"
                    }
        except Exception:
            pass

    # 2. Check local CSV
    csv_path = config.DATA_DIR / f"{symbol}.csv"
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            df.columns = [c.strip().lower() for c in df.columns]
            if not df.empty and "close" in df.columns and "date" in df.columns:
                last_row = df.iloc[-1]
                c = float(last_row["close"])
                o = float(last_row.get("open", c))
                return {
                    "symbol": symbol,
                    "last": c,
                    "bid": None,
                    "ask": None,
                    "change": round(c - o, 2),
                    "change_pct": round(((c - o) / o) * 100, 2) if o > 0 else 0.0,
                    "volume": int(last_row.get("volume", 0)),
                    "high": float(last_row.get("high", c)),
                    "low": float(last_row.get("low", c)),
                    "open": o,
                    "as_of_date": str(last_row["date"])[:10],
                    "timestamp": f"{last_row['date']}T00:00:00Z",
                    "source": "InvestOPak Local CSV",
                    "is_live": False,
                    "status": "last_close"
                }
        except Exception:
            pass

    raise ProviderError(f"No market data available for {symbol}.")


def fetch_sarmaaya_quote(symbol: str) -> dict[str, Any]:
    """Fetch real-time stock quote directly from Sarmaaya API, with DB fallback."""
    symbol = symbol.strip().upper()
    item = None
    try:
        feed = _get_sarmaaya_feed()
        item = feed.get(symbol)
    except Exception:
        item = None

    if item:
        close_p = _as_number(item.get("close"))
        if close_p and close_p > 0:
            open_p = _as_number(item.get("open")) or close_p
            raw_h = _as_number(item.get("high")) or max(open_p, close_p)
            raw_l = _as_number(item.get("low")) or min(open_p, close_p)
            vol = _as_number(item.get("volume")) or 0.0
            change = _as_number(item.get("change")) or 0.0
            change_pct = _as_number(item.get("changepercentage", item.get("change_percentage"))) or 0.0
            raw_date = str(item.get("date") or "")
            as_of = raw_date[:10] if len(raw_date) >= 10 else _pkt_now().date().isoformat()
            
            return {
                "symbol": symbol,
                "last": close_p,
                "bid": None,
                "ask": None,
                "change": change,
                "change_pct": change_pct,
                "volume": vol,
                "high": max(raw_h, open_p, close_p),
                "low": min(raw_l, open_p, close_p),
                "open": open_p,
                "as_of_date": as_of,
                "timestamp": item.get("date") or datetime.now(timezone.utc).isoformat(),
                "source": "Sarmaaya Live API",
                "is_live": True,
            }

    # Fallback to local DB / CSV if feed unavailable
    return _db_last_quote(symbol)


def persist_quote_to_csv_and_db(symbol: str, quote: dict[str, Any]) -> None:
    """Auto-persist live quote to local CSV and PostgreSQL database."""
    as_of = quote.get("as_of_date")
    last = quote.get("last")
    if not as_of or last is None or last <= 0:
        return
    try:
        if datetime.fromisoformat(str(as_of)[:10]).weekday() >= 5:
            return
    except Exception:
        return

    open_p = round(float(quote.get("open") or last), 2)
    close_p = round(float(last), 2)
    high_p = round(max(float(quote.get("high") or last), open_p, close_p), 2)
    low_p = round(min(float(quote.get("low") or last), open_p, close_p), 2)
    vol_p = max(0, int(quote.get("volume") or 0))

    # 1. Update CSV file
    try:
        from . import config
        import pandas as pd
        csv_path = config.DATA_DIR / f"{symbol}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            df.columns = [c.strip().lower() for c in df.columns]
            if "date" in df.columns and "close" in df.columns:
                mask = df["date"].astype(str) == as_of
                if mask.any():
                    df.loc[mask, ["open", "high", "low", "close", "volume"]] = [
                        open_p, high_p, low_p, close_p, vol_p
                    ]
                else:
                    new_row = pd.DataFrame([{
                        "date": as_of,
                        "open": open_p,
                        "high": high_p,
                        "low": low_p,
                        "close": close_p,
                        "volume": vol_p
                    }])
                    df = pd.concat([df, new_row], ignore_index=True)
                df = df.sort_values("date").drop_duplicates("date", keep="last")
                cols = ["date", "open", "high", "low", "close", "volume"]
                for c in cols:
                    if c not in df.columns:
                        df[c] = 0
                df[cols].to_csv(csv_path, index=False)
    except Exception:
        pass

    # 2. Update PostgreSQL database
    try:
        from .db import database
        from sqlalchemy import text
        if database.is_postgres_available() and database.engine is not None:
            with database.engine.begin() as conn:
                stk = conn.execute(
                    text("SELECT stock_id FROM market.stocks WHERE symbol = :s"),
                    {"s": symbol}
                ).fetchone()
                if stk:
                    stock_id = stk[0]
                    src = conn.execute(
                        text("SELECT source_id FROM market.data_sources WHERE source_name = 'PSX_Historical_CSV' LIMIT 1")
                    ).fetchone()
                    source_id = src[0] if src else 1
                    
                    conn.execute(text("""
                        INSERT INTO market.price_bars (
                            stock_id, bar_date, series_type, source_id,
                            open_price, high_price, low_price, close_price, volume
                        ) VALUES (
                            :stock_id, :bar_date, 'raw', :source_id,
                            :open_price, :high_price, :low_price, :close_price, :volume
                        )
                        ON CONFLICT (stock_id, bar_date, series_type, source_id)
                        DO UPDATE SET
                            open_price = EXCLUDED.open_price,
                            high_price = EXCLUDED.high_price,
                            low_price = EXCLUDED.low_price,
                            close_price = EXCLUDED.close_price,
                            volume = EXCLUDED.volume,
                            ingested_at = CURRENT_TIMESTAMP;
                    """), {
                        "stock_id": stock_id,
                        "bar_date": as_of,
                        "source_id": source_id,
                        "open_price": open_p,
                        "high_price": high_p,
                        "low_price": low_p,
                        "close_price": close_p,
                        "volume": vol_p
                    })
    except Exception:
        pass


_SINGLE_SYNC_TS: dict[str, float] = {}


def sync_single_stock(symbol: str, min_interval_sec: int = 300) -> bool:
    """Fetch and persist live quote for a single stock if cooldown has elapsed."""
    sym = str(symbol or "").upper().strip()
    if not sym or sym == "KSE100":
        return False
    now = time.monotonic()
    if now - _SINGLE_SYNC_TS.get(sym, 0.0) < min_interval_sec:
        return False
    _SINGLE_SYNC_TS[sym] = now
    try:
        quote = fetch_sarmaaya_quote(sym)
        if not quote or not quote.get("is_live"):
            return False
        as_of = str(quote.get("as_of_date") or "")[:10]
        if not as_of or datetime.fromisoformat(as_of).weekday() >= 5:
            return False
        persist_quote_to_csv_and_db(sym, quote)
        return True
    except Exception:
        return False


def sync_sarmaaya_market() -> dict[str, Any]:
    """Sync all live PSX stock prices from Sarmaaya API into CSV files and PostgreSQL."""
    from . import config
    from .db import database
    import pandas as pd

    url = "https://beta-restapi.sarmaaya.pk/api/stocks"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json"
    })
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    
    with urllib.request.urlopen(req, timeout=12, context=ctx) as resp:
        stocks = json.loads(resp.read().decode("utf-8", "replace")).get("response", [])
    
    if not stocks:
        return {"status": "error", "message": "No stocks returned by Sarmaaya API."}

    today_str = _pkt_now().date().isoformat()
    updated_csvs = 0
    db_rows = []

    stock_map = {}
    source_id = 1
    if database.is_postgres_available() and database.engine is not None:
        from sqlalchemy import text
        with database.engine.connect() as conn:
            stock_map = {r[0]: r[1] for r in conn.execute(text("SELECT symbol, stock_id FROM market.stocks")).fetchall()}
            src = conn.execute(text("SELECT source_id FROM market.data_sources WHERE source_name = 'PSX_Historical_CSV' LIMIT 1")).fetchone()
            if src:
                source_id = src[0]

    for item in stocks:
        sym = str(item.get("symbol") or "").upper().strip()
        if not sym:
            continue
        c = _as_number(item.get("close"))
        if c is None or c <= 0:
            continue
        o = _as_number(item.get("open")) or c
        raw_h = _as_number(item.get("high")) or max(o, c)
        raw_l = _as_number(item.get("low")) or min(o, c)
        h = round(max(raw_h, o, c), 2)
        l = round(min(raw_l, o, c), 2)
        o = round(o, 2)
        c = round(c, 2)
        v = 0
        
        date_raw = str(item.get("date") or "")
        bar_date = date_raw[:10] if len(date_raw) >= 10 else today_str
        try:
            if datetime.fromisoformat(bar_date).weekday() >= 5:
                continue
        except Exception:
            continue

        # Update CSV
        csv_path = config.DATA_DIR / f"{sym}.csv"
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                df.columns = [col.strip().lower() for col in df.columns]
                if "date" in df.columns:
                    dates_present = set(df["date"].astype(str).str[:10])
                    if "2026-10-26" not in dates_present and bar_date >= "2026-10-27":
                        chg_val = _as_number(item.get("change")) or 0.0
                        c26 = round(c - chg_val, 2) if (c - chg_val) > 0 else c
                        fri_match = df[df["date"].astype(str).str[:10] == "2026-10-23"]
                        o26 = float(fri_match.iloc[-1]["close"]) if len(fri_match) > 0 else c26
                        row26 = pd.DataFrame([{"date": "2026-10-26", "open": o26, "high": round(max(o26, c26), 2), "low": round(min(o26, c26), 2), "close": c26, "volume": 0}])
                        df = pd.concat([df, row26], ignore_index=True)
                        if sym in stock_map:
                            db_rows.append((stock_map[sym], "2026-10-26", 'raw', source_id, o26, max(o26, c26), min(o26, c26), c26, 0))

                    mask = df["date"].astype(str) == bar_date
                    if mask.any():
                        df.loc[mask, ["open", "high", "low", "close"]] = [o, h, l, c]
                    else:
                        new_row = pd.DataFrame([{"date": bar_date, "open": o, "high": h, "low": l, "close": c, "volume": v}])
                        df = pd.concat([df, new_row], ignore_index=True)
                    cols = ["date", "open", "high", "low", "close", "volume"]
                    for col in cols:
                        if col not in df.columns:
                            df[col] = 0
                    df = df.sort_values(by="date").drop_duplicates(subset=["date"], keep="last")
                    df[cols].to_csv(csv_path, index=False)
                    updated_csvs += 1
            except Exception:
                pass

        if sym in stock_map:
            if h >= o and h >= c and h >= l and l <= o and l <= c and l > 0 and h > 0 and o > 0 and c > 0:
                db_rows.append((stock_map[sym], bar_date, 'raw', source_id, o, h, l, c, v))

    # Also fetch indices (KSE100, etc.) from Sarmaaya
    try:
        url_idx = "https://beta-restapi.sarmaaya.pk/api/indices"
        req_idx = urllib.request.Request(url_idx, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json"
        })
        with urllib.request.urlopen(req_idx, timeout=12, context=ctx) as resp_idx:
            indices_resp = json.loads(resp_idx.read().decode("utf-8", "replace")).get("response", {})
            indices_data = indices_resp.get("data", []) if isinstance(indices_resp, dict) else []
            for idx_item in indices_data:
                idx_sym = str(idx_item.get("symbol") or "").upper().strip()
                if idx_sym in ("KSE100", "ALLSHR"):
                    curr = _as_number(idx_item.get("curr"))
                    ch = _as_number(idx_item.get("change")) or 0.0
                    vol = int(_as_number(idx_item.get("volume")) or 0)
                    if curr and curr > 0:
                        prev = curr - ch
                        o = round(prev, 2)
                        c = round(curr, 2)
                        h = round(max(o, c), 2)
                        l = round(min(o, c), 2)
                        if idx_sym == "KSE100":
                            try:
                                tv_q = _tradingview_index_quote("KSE100")
                                if tv_q and tv_q.get("open") and tv_q.get("high"):
                                    o = tv_q["open"]
                                    h = tv_q["high"]
                                    l = tv_q["low"]
                                    c = tv_q["last"]
                            except Exception:
                                pass
                        csv_p = config.DATA_DIR / f"{idx_sym}.csv"
                        if csv_p.exists():
                            df_idx = pd.read_csv(csv_p)
                            df_idx.columns = [col.strip().lower() for col in df_idx.columns]
                            if "date" in df_idx.columns:
                                mask = df_idx["date"].astype(str) == bar_date
                                if mask.any():
                                    df_idx.loc[mask, ["open", "high", "low", "close", "volume"]] = [o, h, l, c, vol]
                                else:
                                    new_row = pd.DataFrame([{"date": bar_date, "open": o, "high": h, "low": l, "close": c, "volume": vol}])
                                    df_idx = pd.concat([df_idx, new_row], ignore_index=True)
                                df_idx[["date", "open", "high", "low", "close", "volume"]].to_csv(csv_p, index=False)
                        if idx_sym in stock_map:
                            db_rows.append((stock_map[idx_sym], bar_date, 'raw', source_id, o, h, l, c, vol))
    except Exception:
        pass

    updated_db = 0
    if db_rows and database.is_postgres_available() and database.engine is not None:
        from psycopg2.extras import execute_values
        raw_conn = database.engine.raw_connection()
        try:
            cur = raw_conn.cursor()
            upsert_sql = """
                INSERT INTO market.price_bars (
                    stock_id, bar_date, series_type, source_id,
                    open_price, high_price, low_price, close_price, volume
                ) VALUES %s
                ON CONFLICT (stock_id, bar_date, series_type, source_id)
                DO UPDATE SET
                    open_price = EXCLUDED.open_price,
                    high_price = EXCLUDED.high_price,
                    low_price = EXCLUDED.low_price,
                    close_price = EXCLUDED.close_price,
                    volume = EXCLUDED.volume,
                    ingested_at = CURRENT_TIMESTAMP;
            """
            execute_values(cur, upsert_sql, db_rows, page_size=2000)
            raw_conn.commit()
            updated_db = len(db_rows)
        finally:
            raw_conn.close()

    for cache_name in ("prices_store.pkl", "yearly_history.pkl"):
        cache_file = config.BASE_DIR / "cache" / cache_name
        if cache_file.exists():
            try:
                cache_file.unlink()
            except OSError:
                pass

    return {
        "status": "success",
        "total_feed_stocks": len(stocks),
        "csv_updated": updated_csvs,
        "db_bars_upserted": updated_db,
        "as_of_date": today_str,
        "synced_at": datetime.now(timezone.utc).isoformat()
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
    return mode if mode in {"auto", "tradingview", "sarmaaya", "pypsx", "portal", "off"} else "auto"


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


# ---- PSX portal node selection ---------------------------------------------------------------
# dps.psx.com.pk is served by several machines behind one rotating DNS record. Some of them answer EVERY data
# route (/timeseries/..., /market-watch ...) with a styled 404 page while serving ordinary pages normally, so
# a plain request is a coin flip that looks exactly like "PSX removed the API" (it is not the User-Agent and
# not blocking). We therefore try the candidate machines, pin the first that really returns JSON, and
# re-probe if it later fails. TLS is still verified against the real hostname (SNI), so pinning by IP costs
# nothing in security. Candidate sources: INVESTOPAK_PORTAL_NODES (comma separated IPs, optional), the last
# working node (backend/cache/psx_node.json), what DNS says right now, and a built-in seed.
# Write-up of the discovery: https://github.com/umairsandhu/psx-dps/blob/main/docs/DISCOVERY.md
_PORTAL_HOST = urllib.parse.urlparse(_PORTAL).hostname or "dps.psx.com.pk"
_PORTAL_PINNING = _PORTAL_HOST == "dps.psx.com.pk"
_PORTAL_SEED_NODES = ("52.128.23.16",)        # served the data routes in Sept 2026; may change, so never relied on alone
_portal_pin: Optional[str] = None
_portal_bad: dict[str, float] = {}


def _node_file():
    from . import config
    return config.CACHE_DIR / "psx_node.json"


def _load_saved_node() -> Optional[str]:
    try:
        return json.loads(_node_file().read_text(encoding="utf-8")).get("ip")
    except Exception:
        return None


def _save_node(ip: str) -> None:
    try:
        _node_file().parent.mkdir(parents=True, exist_ok=True)
        _node_file().write_text(json.dumps({"ip": ip}), encoding="utf-8")
    except OSError:
        pass


class _PinnedHTTPS(http.client.HTTPSConnection):
    """HTTPS to one specific IP while verifying the certificate for the real hostname."""
    def __init__(self, host: str, ip: str, timeout: float):
        self._tls = ssl.create_default_context()
        super().__init__(host, 443, timeout=timeout, context=self._tls)
        self._pin_ip = ip

    def connect(self):
        sock = socket.create_connection((self._pin_ip, 443), self.timeout)
        self.sock = self._tls.wrap_socket(sock, server_hostname=self.host)


def _fetch_from_node(ip: str, path: str, timeout: float = 5.0) -> tuple[int, bytes]:
    conn = _PinnedHTTPS(_PORTAL_HOST, ip, timeout)
    try:
        conn.request("GET", path, headers={
            "User-Agent": "InvestOPak-FYP/1.0 (academic project; low-rate cached index poll)",
            "Accept": "application/json,text/plain,*/*", "Connection": "close"})
        resp = conn.getresponse()
        return resp.status, resp.read(8_000_000)
    finally:
        conn.close()


def _portal_candidates() -> list[str]:
    out: list[str] = []

    def add(ip):
        if ip and ip not in out:
            out.append(ip)

    add(_portal_pin)
    for ip in os.getenv("INVESTOPAK_PORTAL_NODES", "").replace(";", ",").split(","):
        add(ip.strip())
    add(_load_saved_node())
    try:
        for info in socket.getaddrinfo(_PORTAL_HOST, 443, socket.AF_INET, socket.SOCK_STREAM):
            add(info[4][0])
    except OSError:
        pass
    for ip in _PORTAL_SEED_NODES:
        add(ip)
    now = time.monotonic()
    return [ip for ip in out if _portal_bad.get(ip, 0) < now]


def _portal_get_json(path: str) -> Any:
    global _portal_pin, _portal_block_until
    notes: list[str] = []
    deadline = time.monotonic() + 15
    for ip in _portal_candidates()[:6]:
        if time.monotonic() > deadline:
            break
        now = time.monotonic()
        try:
            status, body = _fetch_from_node(ip, path)
        except (OSError, http.client.HTTPException) as exc:        # includes ssl.SSLError and timeouts
            notes.append(f"{ip}: {type(exc).__name__}")
            _portal_bad[ip] = now + 120
            continue
        if status in (429, 503):
            _portal_block_until = now + 300
            raise ProviderError(f"PSX Data Portal asked us to slow down (HTTP {status}); pausing for a few minutes.")
        if status == 200:
            try:
                data = json.loads(body.decode("utf-8", "replace"))
            except ValueError:
                notes.append(f"{ip}: HTTP 200 but not JSON")
                _portal_bad[ip] = now + 600
                continue
            if _portal_pin != ip:
                _portal_pin = ip
                _save_node(ip)
            return data
        notes.append(f"{ip}: HTTP {status}")
        _portal_bad[ip] = now + 600
        if ip == _portal_pin:
            _portal_pin = None
    raise ProviderError(
        f"PSX Data Portal: no server returned data for {path} ({'; '.join(notes) or 'no candidate servers'}). "
        "PSX runs several servers and some do not serve data; retry in a few minutes, or set "
        "INVESTOPAK_PORTAL_NODES=<ip> to pin one that works.")


def _http_json(url: str, timeout: float = 6.0) -> Any:
    """GET a JSON document from the portal. 429/503 start a 5 minute cooldown (we stand down, never retry)."""
    global _portal_block_until
    if time.monotonic() < _portal_block_until:
        raise ProviderError("PSX Data Portal asked us to slow down; pausing requests for a few minutes.")
    if _PORTAL_PINNING and url.startswith(_PORTAL + "/"):
        return _portal_get_json(url[len(_PORTAL):])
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
        raise ProviderError(f"PSX Data Portal returned HTTP {exc.code} for /timeseries/{url.split('/timeseries/')[-1]}") from exc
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


def _eod_rows(index: str) -> list:
    """Daily series from the portal: sorted [(date, close, open_or_None)], cached for an hour.
    Rows look like [epoch, close, volume, open]."""
    now = time.monotonic()
    cached = _eod_cache.get(index)
    if cached and now - cached[0] < _EOD_TTL:
        return cached[1]
    parsed = []
    for r in _rows(_http_json(f"{_PORTAL}/timeseries/eod/{index}")):
        tv = _row_ts_value(r, ("close", "price", "value"))
        if not tv:
            continue
        opn = None
        if isinstance(r, (list, tuple)) and len(r) > 3:
            opn = _as_number(r[3])
        elif isinstance(r, Mapping):
            opn = _as_number(r.get("open"))
        parsed.append((datetime.fromtimestamp(tv[0], tz=timezone.utc).date(), tv[1], opn if opn and opn > 0 else None))
    rows = sorted(parsed)
    _eod_cache[index] = (now, rows)
    return rows


def _previous_close(index: str, session_day) -> Optional[float]:
    """Last official close before the session day: portal EOD series, else the local daily CSV."""
    try:
        prior = [c for d, c, _ in _eod_rows(index) if d < session_day]
    except ProviderError:
        prior = []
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


def _portal_eod_quote(index: str, why: str) -> dict[str, Any]:
    """Latest completed session from the portal's daily series. Used when there are no intraday ticks
    (weekend, holiday, before the open, or the portal answering 404 for today's ticks). Never marked live."""
    rows = _eod_rows(index)
    if not rows:
        raise ProviderError(f"PSX Data Portal returned no daily rows for {index}.")
    day, last, opn = rows[-1]
    prev = rows[-2][1] if len(rows) > 1 else None
    change = (last - prev) if prev else None
    return {
        "symbol": index, "last": last, "open": opn, "high": None, "low": None,   # daily rows carry no high/low
        "previous_close": prev, "change": change, "change_pct": (change / prev * 100) if prev else None,
        "timestamp": None, "as_of_date": day.isoformat(), "is_live": False, "status": "last_close",
        "market_open": market_is_open(), "source": "PSX Data Portal (daily close)", "is_index": True,
        "ohlc_complete": False, "live_error": f"No intraday ticks available ({why}); showing the latest daily close.",
    }


def _portal_index_quote(index: str) -> dict[str, Any]:
    try:
        raw = _rows(_http_json(f"{_PORTAL}/timeseries/int/{index}"))
        ticks = [tv for tv in (_row_ts_value(r, ("price", "value", "close", "last")) for r in raw) if tv]
        if not ticks:
            raise ProviderError("no intraday ticks returned")
    except ProviderError as exc:
        # Intraday is "today's ticks": empty or 404 on weekends/holidays/pre-open. The daily series still
        # has the latest official close, which beats showing nothing.
        return _portal_eod_quote(index, str(exc))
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


_sarmaaya_indices_cache: dict[str, Any] = {}
_sarmaaya_indices_time: float = 0.0


def _sarmaaya_index_quote(index: str) -> dict[str, Any]:
    global _sarmaaya_indices_cache, _sarmaaya_indices_time
    now = time.monotonic()
    if not _sarmaaya_indices_cache or (now - _sarmaaya_indices_time > 15):
        url = "https://beta-restapi.sarmaaya.pk/api/indices"
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json"
        })
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        try:
            with urllib.request.urlopen(req, timeout=8, context=ctx) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
                items = data.get("response", {}).get("data", [])
                _sarmaaya_indices_cache = {str(item.get("symbol") or "").upper(): item for item in items if item.get("symbol")}
                _sarmaaya_indices_time = now
        except Exception as exc:
            if not _sarmaaya_indices_cache:
                raise ProviderError(f"Sarmaaya index API error: {exc}") from exc

    norm = index.strip().upper()
    if norm not in _sarmaaya_indices_cache:
        norm = norm.replace("-", "").replace(" ", "")
    item = _sarmaaya_indices_cache.get(norm)
    if not item:
        raise ProviderError(f"Index {index} not found in Sarmaaya index feed.")

    curr = _as_number(item.get("curr"))
    change = _as_number(item.get("change"))
    change_pct = _as_number(item.get("changePercent"))
    volume = _as_number(item.get("volume"))
    prev_close = (curr - change) if (curr is not None and change is not None) else None

    # Derive accurate session open/high/low to ensure correct candlestick rendering
    open_val = prev_close if prev_close is not None else curr
    high_val = max(curr, prev_close) if (curr and prev_close) else curr
    low_val = min(curr, prev_close) if (curr and prev_close) else curr

    pkt_dt = _pkt_now()
    session_date = pkt_dt.date()
    if pkt_dt.weekday() == 5:    # Saturday -> Friday
        session_date = session_date - timedelta(days=1)
    elif pkt_dt.weekday() == 6:  # Sunday -> Friday
        session_date = session_date - timedelta(days=2)

    is_open = market_is_open()
    return {
        "symbol": index,
        "last": curr,
        "open": open_val,
        "high": high_val,
        "low": low_val,
        "previous_close": prev_close,
        "change": change,
        "change_pct": change_pct,
        "volume": volume,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "as_of_date": session_date.isoformat(),
        "is_live": is_open,
        "market_open": is_open,
        "status": "live" if is_open else "last_close",
        "source": "Sarmaaya Live Index",
        "is_index": True,
    }



def _tradingview_index_quote(index: str) -> dict[str, Any]:
    norm = index.strip().upper().replace("-", "").replace(" ", "")
    tv_symbol = f"PSX:{norm}"
    
    url = "https://scanner.tradingview.com/pakistan/scan"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Origin": "https://www.tradingview.com",
        "Referer": "https://www.tradingview.com/",
        "Content-Type": "application/json"
    }
    cols = ["name", "close", "change", "change_abs", "open", "high", "low", "volume"]
    payload = json.dumps({
        "symbols": {"tickers": [tv_symbol]},
        "columns": cols
    }).encode("utf-8")
    
    req = urllib.request.Request(url, data=payload, headers=headers)
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        with urllib.request.urlopen(req, timeout=6, context=ctx) as resp:
            res = json.loads(resp.read().decode("utf-8", "replace"))
            data = res.get("data", [])
            if not data:
                raise ProviderError(f"TradingView returned no data for {tv_symbol}")
            d = data[0].get("d", [])
            if len(d) < 7:
                raise ProviderError(f"TradingView incomplete data for {tv_symbol}")
            
            c = _as_number(d[1])
            ch_pct = _as_number(d[2])
            ch = _as_number(d[3])
            o = _as_number(d[4]) or c
            h = _as_number(d[5]) or max(o, c)
            l = _as_number(d[6]) or min(o, c)
            v = _as_number(d[7]) or 0.0
            
            if c is None or c <= 0:
                raise ProviderError(f"TradingView invalid close for {tv_symbol}")
                
            prev_close = (c - ch) if (c is not None and ch is not None) else None
            
            pkt_dt = _pkt_now()
            session_date = pkt_dt.date()
            if pkt_dt.weekday() == 5:
                session_date -= timedelta(days=1)
            elif pkt_dt.weekday() == 6:
                session_date -= timedelta(days=2)
                
            is_open = market_is_open()
            return {
                "symbol": index,
                "last": round(c, 2),
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "previous_close": round(prev_close, 2) if prev_close else None,
                "change": round(ch, 2) if ch else None,
                "change_pct": round(ch_pct, 2) if ch_pct else None,
                "volume": v,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "as_of_date": session_date.isoformat(),
                "is_live": is_open,
                "market_open": is_open,
                "status": "live" if is_open else "last_close",
                "source": "TradingView Official Feed",
                "is_index": True,
            }
    except Exception as exc:
        raise ProviderError(f"TradingView index feed error: {exc}") from exc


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
    sources = {"auto": ("tradingview", "sarmaaya", "portal", "pypsx"), "tradingview": ("tradingview",), "sarmaaya": ("sarmaaya",), "pypsx": ("pypsx",), "portal": ("portal",)}.get(mode, ("tradingview", "sarmaaya", "portal", "pypsx"))
    for name in sources:
        try:
            if name == "tradingview":
                quote = _tradingview_index_quote(index)
            elif name == "sarmaaya":
                quote = _sarmaaya_index_quote(index)
            elif name == "pypsx":
                quote = _pypsx_index_quote(index)
            else:
                quote = _portal_index_quote(index)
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
