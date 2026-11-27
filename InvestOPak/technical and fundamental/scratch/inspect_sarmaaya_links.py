import urllib.request
from bs4 import BeautifulSoup
import re

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

req_ogdc = urllib.request.Request('https://sarmaaya.pk/stocks/OGDC', headers=headers)
with urllib.request.urlopen(req_ogdc, timeout=10) as resp:
    html = resp.read().decode('utf-8')

soup = BeautifulSoup(html, 'html.parser')
links = [a.get('href') for a in soup.find_all('a') if a.get('href')]
print('All unique links on Sarmaaya OGDC page:')
for l in sorted(set(links)):
    if 'stocks' in l or 'financial' in l or 'ratio' in l or 'company' in l:
        print('  ', l)
