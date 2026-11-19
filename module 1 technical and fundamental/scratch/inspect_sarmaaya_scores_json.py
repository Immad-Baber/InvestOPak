import urllib.request
from bs4 import BeautifulSoup
import re
import json

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
url = 'https://sarmaaya.pk/stocks/sarmaaya-scores'
req = urllib.request.Request(url, headers=headers)
with urllib.request.urlopen(req, timeout=10) as resp:
    html = resp.read().decode('utf-8')

soup = BeautifulSoup(html, 'html.parser')
scripts = soup.find_all('script')
for i, s in enumerate(scripts):
    if s.string and len(s.string) > 200:
        # Check if contains score, valuation, or symbols
        if any(w in s.string.lower() for w in ['valuation', 'growth', 'profitability', 'score', 'ogdc']):
            print(f"Script {i} (len={len(s.string)}) matched keywords!")
            print(s.string[:300])
