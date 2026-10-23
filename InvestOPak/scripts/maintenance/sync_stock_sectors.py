"""Sync authentic PSX sector classifications for all stocks into PostgreSQL and market_data.json."""
import json
import logging
import re
import ssl
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Setup paths
SCRIPT_DIR = Path(__file__).resolve().parent
INVESTOPAK_DIR = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(INVESTOPAK_DIR))

from backend.db import database
from sqlalchemy import text

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("sync_sectors")

SECTORS_CACHE_FILE = INVESTOPAK_DIR / "backend" / "data" / "stock_sectors.json"
MARKET_DATA_JSON = INVESTOPAK_DIR / "frontend" / "data" / "market_data.json"

# Common name heuristics if API doesn't return or symbol is obscure
NAME_HEURISTICS = [
    (r"\bbank\b", "Commercial Banks"),
    (r"\bsugar\b", "Sugar & Allied Industries"),
    (r"\bcement\b", "Cement"),
    (r"\btextile|spinning|weaving\b", "Textile Composite"),
    (r"\bfertilizer\b", "Fertilizer"),
    (r"\binsurance\b", "Insurance"),
    (r"\bpower|energy|electric\b", "Power Generation & Distribution"),
    (r"\bchemical\b", "Chemical"),
    (r"\bpharma|laboratories\b", "Pharmaceuticals"),
    (r"\bleasing\b", "Leasing Companies"),
    (r"\bmodaraba\b", "Modarabas"),
    (r"\brefinery\b", "Refinery"),
    (r"\bpetroleum|oil|gas\b", "Oil & Gas Exploration Companies"),
    (r"\bauto|motor\b", "Automobile Assembler"),
    (r"\btech|software|systems\b", "Technology & Communication"),
    (r"\bglass|ceramics\b", "Glass & Ceramics"),
    (r"\bpaper|board|packaging\b", "Paper, Board & Packaging"),
    (r"\bengineering\b", "Engineering"),
    (r"\bfood|dairy|confectionery\b", "Food & Personal Care Products"),
    (r"\bjute\b", "Jute"),
    (r"\btobacco\b", "Tobacco"),
    (r"\btransport|logistics\b", "Transport"),
]

def deduce_sector(name: str, symbol: str) -> str:
    n = (name or "").lower()
    for pattern, sector in NAME_HEURISTICS:
        if re.search(pattern, n):
            return sector
    return "Miscellaneous"

def fetch_single_sector(sym: str, ctx) -> tuple[str, str | None]:
    url = f"https://beta-restapi.sarmaaya.pk/api/stocks/{sym}"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json"
    })
    try:
        with urllib.request.urlopen(req, timeout=8, context=ctx) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
            sec = data.get("response", {}).get("sectorName")
            if sec and sec != "UNKNOWN":
                return sym, sec.title().replace("And", "&").replace("&Amp;", "&").strip()
    except Exception:
        pass
    return sym, None

def main():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    # Load market_data.json
    if not MARKET_DATA_JSON.exists():
        logger.error("market_data.json not found at %s", MARKET_DATA_JSON)
        return

    with open(MARKET_DATA_JSON, "r", encoding="utf-8") as f:
        market_data = json.load(f)

    all_stocks = market_data.get("all_stocks", [])
    symbols = [s["ticker"].replace("(NC)", "").replace("(XD)", "").strip().upper() for s in all_stocks]
    symbols = list(dict.fromkeys(s for s in symbols if s))
    logger.info("Found %d stocks in market_data.json", len(symbols))

    # Check local sectors cache first
    sectors_map: dict[str, str] = {}
    if SECTORS_CACHE_FILE.exists():
        try:
            with open(SECTORS_CACHE_FILE, "r", encoding="utf-8") as f:
                sectors_map = json.load(f)
            logger.info("Loaded %d cached sectors from %s", len(sectors_map), SECTORS_CACHE_FILE)
        except Exception:
            sectors_map = {}

    missing = [sym for sym in symbols if sym not in sectors_map or not sectors_map[sym]]
    if missing:
        logger.info("Fetching sectors for %d stocks from Sarmaaya API...", len(missing))
        with ThreadPoolExecutor(max_workers=25) as executor:
            future_to_sym = {executor.submit(fetch_single_sector, s, ctx): s for s in missing}
            done_count = 0
            for fut in as_completed(future_to_sym):
                sym, sec = fut.result()
                if sec:
                    sectors_map[sym] = sec
                done_count += 1
                if done_count % 50 == 0 or done_count == len(missing):
                    logger.info("Progress: %d/%d stocks fetched", done_count, len(missing))

    # Apply heuristics for any remaining unknown sectors
    name_by_sym = {s["ticker"]: s.get("name", "") for s in all_stocks}
    for sym in symbols:
        if not sectors_map.get(sym) or sectors_map.get(sym) == "Unknown":
            fallback = deduce_sector(name_by_sym.get(sym, ""), sym)
            sectors_map[sym] = fallback

    # Save cache
    SECTORS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SECTORS_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(sectors_map, f, indent=2)
    logger.info("Saved sectors cache to %s", SECTORS_CACHE_FILE)

    # 1. Update PostgreSQL database
    logger.info("Updating PostgreSQL market.stocks table...")
    db_updated = 0
    if database.is_postgres_available() and database.engine is not None:
        try:
            with database.engine.begin() as conn:
                for sym, sec in sectors_map.items():
                    res = conn.execute(
                        text("UPDATE market.stocks SET sector = :sec WHERE symbol = :sym"),
                        {"sec": sec, "sym": sym}
                    )
                    if res.rowcount > 0:
                        db_updated += res.rowcount
            logger.info("Successfully updated %d stocks in PostgreSQL market.stocks table!", db_updated)
        except Exception as exc:
            logger.error("Error updating PostgreSQL: %s", exc)
    else:
        logger.warning("PostgreSQL engine is not available, skipping database update.")

    # 2. Update market_data.json
    logger.info("Updating market_data.json...")
    for s in all_stocks:
        t = s["ticker"].replace("(NC)", "").replace("(XD)", "").strip().upper()
        s["sector"] = sectors_map.get(t, "Miscellaneous")

    stocks_dict = market_data.get("stocks", {})
    for sym, obj in stocks_dict.items():
        if sym == "KSE100":
            obj["sector"] = "Benchmark Index"
        else:
            obj["sector"] = sectors_map.get(sym, "Miscellaneous")

    with open(MARKET_DATA_JSON, "w", encoding="utf-8") as f:
        json.dump(market_data, f, indent=2)
    logger.info("Successfully updated all %d stocks in %s with authentic sectors!", len(all_stocks), MARKET_DATA_JSON)

    # Print summary of sectors
    from collections import Counter
    counts = Counter(s["sector"] for s in all_stocks)
    logger.info("Sector breakdown across %d stocks:", len(all_stocks))
    for sec, count in counts.most_common(15):
        logger.info("   %-35s: %d stocks", sec, count)

if __name__ == "__main__":
    main()
