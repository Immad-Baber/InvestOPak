import urllib.request
from bs4 import BeautifulSoup
import json

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}
url = 'https://dps.psx.com.pk/payouts'
req = urllib.request.Request(url, headers=headers)
with urllib.request.urlopen(req, timeout=10) as resp:
    html = resp.read().decode('utf-8')

soup = BeautifulSoup(html, 'html.parser')
tables = soup.find_all('table')
print(f'Found {len(tables)} tables on /payouts')
for i, t in enumerate(tables):
    th = [h.get_text(strip=True) for h in t.find_all('th')]
    print(f'Table {i} headers: {th}')
    rows = t.find_all('tr')
    print(f'Table {i} rows: {len(rows)}')
    for r in rows[1:4]:
        tds = [td.get_text(strip=True) for td in r.find_all(['td', 'th'])]
        print('   ', tds)
