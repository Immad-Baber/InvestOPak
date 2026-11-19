import urllib.request
from bs4 import BeautifulSoup
import re
import json

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

for path in ['/stocks/sarmaaya-scores', '/stocks/price-volume']:
    url = 'https://sarmaaya.pk' + path
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as resp:
        html = resp.read().decode('utf-8')
    
    soup = BeautifulSoup(html, 'html.parser')
    tables = soup.find_all('table')
    print(f"=== {path} ===")
    print(f"Title: {soup.title.string if soup.title else 'No title'}")
    print(f"Tables: {len(tables)}")
    if tables:
        for t in tables[:2]:
            headers_list = [th.get_text(strip=True) for th in t.find_all('th')]
            print('  Table headers:', headers_list)
            first_row = [td.get_text(strip=True) for td in t.find_all('tr')[1].find_all(['td', 'th'])] if len(t.find_all('tr')) > 1 else []
            print('  First row:', first_row)
    else:
        # Check text snippet or scripts
        print('  Snippet:', html[:300])
