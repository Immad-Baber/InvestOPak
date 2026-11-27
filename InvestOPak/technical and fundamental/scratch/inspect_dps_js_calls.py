import urllib.request
import re

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}
url = 'https://dps.psx.com.pk/static/script.js?v=1.81'
req = urllib.request.Request(url, headers=headers)
with urllib.request.urlopen(req, timeout=10) as resp:
    js_text = resp.read().decode('utf-8', errors='ignore')

for pattern in [r'/payouts[^\s\"\'`]*', r'/timeseries/[^\s\"\'`]*', r'/historical[^\s\"\'`]*']:
    matches = re.finditer(pattern, js_text)
    for m in matches:
        start = max(0, m.start() - 100)
        end = min(len(js_text), m.end() + 100)
        print(f"Match [{pattern}]:")
        print("  ...", js_text[start:end], "...")
        print("-" * 50)
