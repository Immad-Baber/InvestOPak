"""
Probe news sources for PSX News Sentiment Analysis:
1. Business Recorder (brecorder.com)
2. DAWN (dawn.com)
3. The Express Tribune (tribune.com.pk)
4. Mettis Global (mettisglobal.news)
5. Profit by Pakistan Today (profit.pakistantoday.com.pk)

Checks connectivity, robots.txt, sitemaps, archive patterns, and RSS/APIs.
"""

import requests
import json
import re
from bs4 import BeautifulSoup

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.9'
}

sources = {
    "Business Recorder": {
        "home": "https://www.brecorder.com/",
        "markets": "https://www.brecorder.com/markets",
        "archive_probe": "https://www.brecorder.com/archive",
        "sitemap": "https://www.brecorder.com/sitemap.xml",
        "robots": "https://www.brecorder.com/robots.txt"
    },
    "DAWN": {
        "home": "https://www.dawn.com/",
        "business": "https://www.dawn.com/business",
        "archive_probe": "https://www.dawn.com/archive",
        "sitemap": "https://www.dawn.com/sitemap.xml",
        "robots": "https://www.dawn.com/robots.txt"
    },
    "The Express Tribune": {
        "home": "https://tribune.com.pk/",
        "business": "https://tribune.com.pk/business",
        "archive_probe": "https://tribune.com.pk/archive",
        "sitemap": "https://tribune.com.pk/sitemap.xml",
        "robots": "https://tribune.com.pk/robots.txt"
    },
    "Mettis Global": {
        "home": "https://mettisglobal.news/",
        "sitemap": "https://mettisglobal.news/sitemap.xml",
        "robots": "https://mettisglobal.news/robots.txt"
    },
    "Profit by Pakistan Today": {
        "home": "https://profit.pakistantoday.com.pk/",
        "sitemap": "https://profit.pakistantoday.com.pk/sitemap.xml",
        "robots": "https://profit.pakistantoday.com.pk/robots.txt"
    }
}

session = requests.Session()
session.headers.update(HEADERS)

results = {}
for name, urls in sources.items():
    print(f"\n--- Probing {name} ---")
    results[name] = {}
    for endpoint_type, url in urls.items():
        try:
            resp = session.get(url, timeout=12, allow_redirects=True)
            results[name][endpoint_type] = {
                "status_code": resp.status_code,
                "final_url": resp.url,
                "content_type": resp.headers.get("Content-Type", ""),
                "length": len(resp.text),
                "snippet": resp.text[:200].replace('\n', ' ')
            }
            print(f"  {endpoint_type} ({url}) -> {resp.status_code} ({len(resp.text)} bytes)")
        except Exception as e:
            results[name][endpoint_type] = {"error": str(e)}
            print(f"  {endpoint_type} ({url}) -> ERROR: {e}")

with open("PSX-prototype-/InvestOPak/news data/metadata/source_connectivity.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("\nResults saved to news data/metadata/source_connectivity.json")
