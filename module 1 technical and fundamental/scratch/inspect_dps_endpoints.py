"""Inspect DPS PSX historical and financial-reports structure."""
import urllib.request
import re
from bs4 import BeautifulSoup

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

for page in ["historical", "financial-reports", "announcements"]:
    url = f"https://dps.psx.com.pk/{page}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    soup = BeautifulSoup(html, "html.parser")
    forms = soup.find_all("form")
    inputs = [inp.get("name") for inp in soup.find_all("input") if inp.get("name")]
    selects = [sel.get("name") for sel in soup.find_all("select") if sel.get("name")]
    print(f"\n=== {page} ===")
    print("Forms:", len(forms))
    for f in forms:
        print("  Form action:", f.get("action"), "method:", f.get("method"))
    print("Inputs:", inputs)
    print("Selects:", selects)
    apis = set(re.findall(r'["\'](/[^"\']+)["\']', html))
    api_candidates = [a for a in apis if any(k in a.lower() for k in ["api", "data", "hist", "report", "symbol", "quote", "ajax"])]
    print("API candidates in page:", api_candidates[:10])
