"""Official PSX Data Portal Collector for InvestOPak Module 1.

Collects authentic company announcements, quarterly financial statements,
annual reports, official EPS, revenue, PAT, margin, and risk/margin metrics
from https://dps.psx.com.pk/.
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

logger = logging.getLogger("investopak.collectors.psx_portal")

MODULE_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = MODULE_ROOT / "data" / "raw" / "psx_portal"
RAW_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5"
}


class PSXPortalCollector:
    """Collector for authentic official disclosures and statements from DPS PSX."""

    def __init__(self, raw_dir: Optional[Path] = None, request_delay_sec: float = 0.5):
        self.raw_dir = raw_dir or RAW_DIR
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.request_delay_sec = request_delay_sec
        self.base_url = "https://dps.psx.com.pk"

    def _get(self, url: str, timeout: int = 10, max_retries: int = 3) -> Optional[str]:
        """Fetch URL with retries, exponential backoff, and respectful rate limiting."""
        delay = self.request_delay_sec
        for attempt in range(max_retries):
            time.sleep(delay)
            try:
                req = urllib.request.Request(url, headers=DEFAULT_HEADERS)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if resp.status == 200:
                        return resp.read().decode("utf-8", errors="ignore")
            except Exception as e:
                logger.debug("DPS fetch attempt %d failed for %s: %s", attempt + 1, url, e)
                delay *= 1.5
        return None

    def collect_company_data(self, symbol: str, use_cache: bool = True) -> Dict[str, Any]:
        """Collect full authentic financial disclosures and tables for a ticker from DPS."""
        sym = symbol.strip().upper()
        out_path = self.raw_dir / f"{sym}_dps.json"
        if use_cache and out_path.exists():
            try:
                with open(out_path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if cached.get("status") == "success" and (cached.get("annual_financials") or cached.get("announcements")):
                    logger.debug("Loaded %s DPS data from cache.", sym)
                    return cached
            except Exception:
                pass

        url = f"{self.base_url}/company/{sym}"
        html = self._get(url)

        if not html:
            return {"symbol": sym, "source": "dps_psx", "status": "fetch_failed", "url": url}

        soup = BeautifulSoup(html, "html.parser")
        tables = soup.find_all("table")

        payload: Dict[str, Any] = {
            "symbol": sym,
            "source": "dps_psx",
            "collected_at": datetime.now().isoformat(),
            "url": url,
            "management": {},
            "announcements": [],
            "annual_financials": {},
            "quarterly_financials": {},
            "ratios": {},
            "risk_and_metrics": {},
            "status": "success"
        }

        # 1. Leadership / Officers (usually Table 0)
        if len(tables) > 0:
            for tr in tables[0].find_all("tr"):
                tds = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                if len(tds) >= 2:
                    payload["management"][tds[1]] = tds[0]

        # 2. Announcements & Publication Timestamps (usually Table 1)
        if len(tables) > 1:
            for tr in tables[1].find_all("tr")[1:]:
                tds = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                a_tag = tr.find("a")
                doc_url = a_tag.get("href") if a_tag else None
                if len(tds) >= 2:
                    payload["announcements"].append({
                        "date": tds[0],
                        "title": tds[1],
                        "document": doc_url
                    })

        # 3. Financial Statements & Ratios across remaining tables
        for t in tables[2:]:
            th = [h.get_text(strip=True) for h in t.find_all("th")]
            if not th:
                continue

            # Annual Financials (Headers are years like 2026, 2025, 2024...)
            if any(re.match(r"^20\d\d$", h) for h in th[1:]):
                years = th[1:]
                for tr in t.find_all("tr"):
                    tds = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                    if len(tds) >= len(years) + 1:
                        metric_name = tds[0]
                        # Clean metric values
                        values = {}
                        for yr, val_str in zip(years, tds[1:]):
                            clean_val = val_str.replace(",", "")
                            # Handle negative in parentheses: (12.43) -> -12.43
                            if clean_val.startswith("(") and clean_val.endswith(")"):
                                clean_val = "-" + clean_val[1:-1]
                            try:
                                values[yr] = float(clean_val)
                            except ValueError:
                                values[yr] = val_str
                        if any(k in metric_name.lower() for k in ["margin", "peg", "growth"]):
                            payload["ratios"][metric_name] = values
                        else:
                            payload["annual_financials"][metric_name] = values

            # Quarterly Financials (Headers are quarters like Q1 2027, Q3 2026...)
            elif any("Q" in h for h in th[1:]):
                quarters = th[1:]
                for tr in t.find_all("tr"):
                    tds = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                    if len(tds) >= len(quarters) + 1:
                        metric_name = tds[0]
                        values = {}
                        for qtr, val_str in zip(quarters, tds[1:]):
                            clean_val = val_str.replace(",", "")
                            if clean_val.startswith("(") and clean_val.endswith(")"):
                                clean_val = "-" + clean_val[1:-1]
                            try:
                                values[qtr] = float(clean_val)
                            except ValueError:
                                values[qtr] = val_str
                        payload["quarterly_financials"][metric_name] = values

        # 4. Extract Risk, Haircut, and Valuation Badges from Header Cards
        for div in soup.find_all("div"):
            txt = div.get_text(strip=True)
            if "LDCP" in txt and "VAR" in txt:
                ldcp_m = re.search(r"LDCP\s*([\d\.]+)", txt)
                var_m = re.search(r"VAR\s*([\d\.]+)", txt)
                haircut_m = re.search(r"HAIRCUT\s*([\d\.]+)", txt)
                pe_m = re.search(r"P/E\s*Ratio\s*\(TTM\)[^\d]*([\d\.]+)", txt)
                if ldcp_m:
                    payload["risk_and_metrics"]["ldcp"] = float(ldcp_m.group(1))
                if var_m:
                    payload["risk_and_metrics"]["var_pct"] = float(var_m.group(1))
                if haircut_m:
                    payload["risk_and_metrics"]["haircut_pct"] = float(haircut_m.group(1))
                if pe_m:
                    payload["risk_and_metrics"]["pe_ttm"] = float(pe_m.group(1))
                break

        # Save authentic JSON payload
        out_path = self.raw_dir / f"{sym}_dps.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return payload

    def collect_symbols_batch(self, symbols: List[str]) -> Dict[str, Dict[str, Any]]:
        """Batch collection of official disclosures across tickers."""
        results = {}
        for i, sym in enumerate(symbols):
            logger.info("Collecting DPS data for %s (%d/%d)...", sym, i + 1, len(symbols))
            results[sym] = self.collect_company_data(sym)
        return results
