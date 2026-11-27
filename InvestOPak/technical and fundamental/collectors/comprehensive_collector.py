"""Comprehensive PSX Data Collector with Checkpoints & Rate Limiting.

Collects authentic company announcements, financial statements, ratios,
and corporate disclosures across the entire PSX universe.
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from bs4 import BeautifulSoup
import pandas as pd

logger = logging.getLogger("investopak.collectors.comprehensive")

MODULE_ROOT = Path(__file__).resolve().parent.parent
RAW_DPS_DIR = MODULE_ROOT / "data" / "raw" / "psx_portal"
CHECKPOINT_DIR = MODULE_ROOT / "data" / "metadata"
RAW_DPS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5"
}


class ComprehensivePSXCollector:
    """Production-grade restartable collector for DPS PSX financial statements and disclosures."""

    def __init__(
        self,
        raw_dir: Optional[Path] = None,
        checkpoint_dir: Optional[Path] = None,
        delay_sec: float = 0.4
    ):
        self.raw_dir = raw_dir or RAW_DPS_DIR
        self.checkpoint_dir = checkpoint_dir or CHECKPOINT_DIR
        self.checkpoint_file = self.checkpoint_dir / "collection_checkpoint.json"
        self.delay_sec = delay_sec
        self.base_url = "https://dps.psx.com.pk"
        self.checkpoint_data = self._load_checkpoint()

    def _load_checkpoint(self) -> Dict[str, Any]:
        if self.checkpoint_file.exists():
            try:
                with open(self.checkpoint_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"completed_symbols": {}, "failed_symbols": {}, "last_updated": None}

    def _save_checkpoint(self) -> None:
        self.checkpoint_data["last_updated"] = datetime.now().isoformat()
        with open(self.checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(self.checkpoint_data, f, indent=2)

    def _fetch_html(self, url: str, max_retries: int = 3) -> Optional[str]:
        delay = self.delay_sec
        for attempt in range(max_retries):
            time.sleep(delay)
            try:
                req = urllib.request.Request(url, headers=DEFAULT_HEADERS)
                with urllib.request.urlopen(req, timeout=10) as resp:
                    if resp.status == 200:
                        return resp.read().decode("utf-8", errors="ignore")
            except Exception as e:
                logger.debug("Fetch attempt %d failed for %s: %s", attempt + 1, url, e)
                delay *= 1.5
        return None

    def collect_symbol(self, symbol: str, force: bool = False) -> Dict[str, Any]:
        """Collect complete disclosures for a single ticker."""
        sym = symbol.strip().upper()
        out_path = self.raw_dir / f"{sym}_dps.json"

        # Check local cache or checkpoint
        if not force and out_path.exists():
            try:
                with open(out_path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if cached.get("status") == "success":
                    self.checkpoint_data["completed_symbols"][sym] = {
                        "status": "cached",
                        "timestamp": cached.get("collected_at", datetime.now().isoformat()),
                        "announcements_count": len(cached.get("announcements", [])),
                        "has_annual": bool(cached.get("annual_financials")),
                        "has_quarterly": bool(cached.get("quarterly_financials"))
                    }
                    return cached
            except Exception:
                pass

        url = f"{self.base_url}/company/{sym}"
        html = self._fetch_html(url)

        if not html:
            self.checkpoint_data["failed_symbols"][sym] = {
                "error": "http_fetch_failed",
                "timestamp": datetime.now().isoformat()
            }
            self._save_checkpoint()
            return {"symbol": sym, "status": "failed", "url": url}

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

        # 1. Management table
        if len(tables) > 0:
            for tr in tables[0].find_all("tr"):
                tds = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                if len(tds) >= 2:
                    payload["management"][tds[1]] = tds[0]

        # 2. Announcements table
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

        # 3. Financial Statements & Ratios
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
                        values = {}
                        for yr, val_str in zip(years, tds[1:]):
                            clean_val = val_str.replace(",", "")
                            try:
                                values[yr] = float(clean_val)
                            except ValueError:
                                values[yr] = clean_val
                        payload["annual_financials"][metric_name] = values

            # Quarterly Financials (Headers like 1Q26, 2Q26, 3Q26...)
            elif any(re.match(r"^\dQ\d\d$", h) or "Quarter" in h for h in th[1:]):
                quarters = th[1:]
                for tr in t.find_all("tr"):
                    tds = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                    if len(tds) >= len(quarters) + 1:
                        metric_name = tds[0]
                        values = {}
                        for qtr, val_str in zip(quarters, tds[1:]):
                            clean_val = val_str.replace(",", "")
                            try:
                                values[qtr] = float(clean_val)
                            except ValueError:
                                values[qtr] = clean_val
                        payload["quarterly_financials"][metric_name] = values

            # Ratios
            elif any("Ratio" in h or "Margin" in h or "Growth" in h or "PEG" in h for h in th):
                years = th[1:]
                for tr in t.find_all("tr"):
                    tds = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                    if len(tds) >= len(years) + 1:
                        metric_name = tds[0]
                        values = {}
                        for yr, val_str in zip(years, tds[1:]):
                            clean_val = val_str.replace(",", "")
                            try:
                                values[yr] = float(clean_val)
                            except ValueError:
                                values[yr] = clean_val
                        payload["ratios"][metric_name] = values

        # Save to raw JSON
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        has_ann = bool(payload["annual_financials"])
        has_qtr = bool(payload["quarterly_financials"])

        self.checkpoint_data["completed_symbols"][sym] = {
            "status": "success",
            "timestamp": payload["collected_at"],
            "announcements_count": len(payload["announcements"]),
            "has_annual": has_ann,
            "has_quarterly": has_qtr
        }
        if sym in self.checkpoint_data["failed_symbols"]:
            del self.checkpoint_data["failed_symbols"][sym]

        return payload

    def collect_batch(
        self,
        symbols: List[str],
        max_count: Optional[int] = None,
        save_checkpoint_every: int = 10
    ) -> Dict[str, Any]:
        """Collect statements for a batch of symbols with checkpointing."""
        target_symbols = symbols[:max_count] if max_count else symbols
        logger.info("Starting batch collection for %d symbols...", len(target_symbols))

        success_count = 0
        cached_count = 0
        failed_count = 0

        for i, sym in enumerate(target_symbols):
            try:
                res = self.collect_symbol(sym)
                status = res.get("status")
                if status == "success":
                    success_count += 1
                elif status == "cached":
                    cached_count += 1
                else:
                    failed_count += 1
            except Exception as e:
                logger.error("Error collecting %s: %s", sym, e)
                failed_count += 1
                self.checkpoint_data["failed_symbols"][sym] = {
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                }

            if (i + 1) % save_checkpoint_every == 0 or (i + 1) == len(target_symbols):
                self._save_checkpoint()
                logger.info(
                    "Progress: %d/%d (%.1f%%) | Success: %d, Cached: %d, Failed: %d",
                    i + 1, len(target_symbols), ((i + 1) / len(target_symbols)) * 100,
                    success_count, cached_count, failed_count
                )

        self._save_checkpoint()
        return {
            "total_processed": len(target_symbols),
            "success": success_count,
            "cached": cached_count,
            "failed": failed_count,
            "checkpoint_summary": {
                "total_completed": len(self.checkpoint_data["completed_symbols"]),
                "total_failed": len(self.checkpoint_data["failed_symbols"])
            }
        }
