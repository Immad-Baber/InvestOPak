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

for s in scripts:
    if s.string and 'OGDC' in s.string:
        # Search for JSON objects containing OGDC
        print('Found OGDC in script of length:', len(s.string))
        # Find matches of {"symbol": or "ticker":
        matches = re.findall(r'\{[^{}]*OGDC[^{}]*\}', s.string)
        print(f"Found {len(matches)} JSON matches with OGDC:")
        for m in matches[:5]:
            print('  ', m)
