import urllib.request
from bs4 import BeautifulSoup
import re

url = 'https://dps.psx.com.pk/company/OGDC'
headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
req = urllib.request.Request(url, headers=headers)
with urllib.request.urlopen(req, timeout=10) as resp:
    html = resp.read().decode('utf-8')

# Search for all scripts or fetch / $.get / axios calls
endpoints = set(re.findall(r'[\'\"`](/(?:api|company|timeseries|symbols|historical|payouts)[^\'\"`\s]*)[\'\"`]', html))
print('Endpoints found:', endpoints)

# Also search for words around "payouts"
for line in html.split('\n'):
    if 'payout' in line.lower():
        print('Line with payout:', line.strip()[:150])
