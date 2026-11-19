import urllib.request
from bs4 import BeautifulSoup
import re
import json

url = 'https://dps.psx.com.pk/company/OGDC'
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}
req = urllib.request.Request(url, headers=headers)
with urllib.request.urlopen(req, timeout=10) as resp:
    html = resp.read().decode('utf-8')

soup = BeautifulSoup(html, 'html.parser')

# Check text for payout or dividend
for h in soup.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'div', 'span', 'a']):
    txt = h.get_text(strip=True)
    if any(k in txt.lower() for k in ['payout', 'dividend', 'ratio', 'financial report', 'corporate action']):
        if len(txt) < 80:
            print(f"Header/Label: {h.name} -> {txt}")

# Check all links
links = [a.get('href') for a in soup.find_all('a') if a.get('href')]
print('Sample links:', [l for l in links if 'dps.psx' in l or l.startswith('/')][:15])
