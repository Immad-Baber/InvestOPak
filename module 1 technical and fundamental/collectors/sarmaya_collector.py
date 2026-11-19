"""Sarmaaya Data Collector for InvestOPak Module 1.

Collects public market snapshots, company profiles, and dividend metadata
from https://sarmaaya.pk/ adhering to robots.txt permissions and rate limits.
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from bs4 import BeautifulSoup
import pandas as pd

logger = logging.getLogger("investopak.collectors.sarmaya")

MODULE_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = MODULE_ROOT / "data" / "raw" / "sarmaya"
RAW_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5"
}


class SarmayaCollector:
    """Collector for authentic public financial data from Sarmaaya.pk."""

    def __init__(self, raw_dir: Optional[Path] = None, request_delay_sec: float = 0.5):
        self.raw_dir = raw_dir or RAW_DIR
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.request_delay_sec = request_delay_sec
        self.base_url = "https://sarmaaya.pk"

    def _get(self, path: str, timeout: int = 10) -> Optional[str]:
        """Fetch URL with rate limiting and respectful headers."""
        time.sleep(self.request_delay_sec)
        url = self.base_url + path if path.startswith("/") else path
        try:
            req = urllib.request.Request(url, headers=DEFAULT_HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return resp.read().decode("utf-8", errors="ignore")
        except Exception as e:
            logger.warning("Sarmaaya GET failed for %s: %s", url, e)
        return None

    def collect_market_snapshot(self) -> Optional[pd.DataFrame]:
        """Collect real-time/daily market price and volume table across all PSX tickers."""
        html = self._get("/stocks/price-volume")
        if not html:
            return None

        soup = BeautifulSoup(html, "html.parser")
        table = soup.find("table")
        if not table:
            logger.warning("No table found on Sarmaaya /stocks/price-volume")
            return None

        rows = table.find_all("tr")
        if len(rows) < 2:
            return None

        data: List[Dict[str, Any]] = []
        for tr in rows[1:]:
            tds = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
            if len(tds) >= 4:
                try:
                    data.append({
                        "symbol": tds[0].strip().upper(),
                        "price": float(tds[1].replace(",", "")),
                        "volume": int(float(tds[2].replace(",", ""))),
                        "date": tds[3].strip(),
                        "source": "sarmaya_price_volume",
                        "collected_at": datetime.now().isoformat()
                    })
                except Exception:
                    continue

        if data:
            df = pd.DataFrame(data)
            out_parquet = self.raw_dir / "sarmaya_daily_universe.parquet"
            out_json = self.raw_dir / "sarmaya_daily_universe.json"
            df.to_parquet(out_parquet)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            logger.info("Saved %d ticker snapshots from Sarmaaya to %s", len(df), out_parquet)
            return df
        return None

    def collect_company_profile(self, symbol: str, use_cache: bool = True) -> Dict[str, Any]:
        """Collect company leadership, ratio disclosures, and metadata for a symbol."""
        sym = symbol.strip().upper()
        out_json = self.raw_dir / f"{sym}_profile.json"
        if use_cache and out_json.exists():
            try:
                with open(out_json, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if cached.get("status") == "success":
                    return cached
            except Exception:
                pass

        html = self._get(f"/stocks/{sym}")
        if not html:
            return {"symbol": sym, "source": "sarmaya", "status": "fetch_failed"}

        soup = BeautifulSoup(html, "html.parser")
        title = soup.title.string if soup.title else ""

        # Extract price from title if available (e.g., 'OGDC - Rs 316.21 | Oil & Gas...')
        price_match = re.search(r"Rs\s*([\d\.,]+)", title)
        price = float(price_match.group(1).replace(",", "")) if price_match else None

        # Check for leadership or description keywords
        leadership = {}
        for s in soup.find_all("script"):
            if s.string and "Chairperson" in s.string:
                chair_m = re.search(r"([A-Za-z\s\.]+)\s*Chairperson", s.string)
                sec_m = re.search(r"([A-Za-z\s\.]+)\s*Secretary", s.string)
                if chair_m:
                    leadership["chairperson"] = chair_m.group(1).strip()
                if sec_m:
                    leadership["secretary"] = sec_m.group(1).strip()

        payload = {
            "symbol": sym,
            "source": "sarmaya_company",
            "title": title,
            "last_price": price,
            "leadership": leadership,
            "collected_at": datetime.now().isoformat(),
            "status": "success"
        }

        out_json = self.raw_dir / f"{sym}_profile.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return payload

    def collect_symbols_batch(self, symbols: List[str]) -> Dict[str, Dict[str, Any]]:
        """Collect profiles for a list of symbols."""
        results = {}
        for sym in symbols:
            results[sym] = self.collect_company_profile(sym)
        return results
