import urllib.request
from bs4 import BeautifulSoup

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

# 1. robots.txt
req_rob = urllib.request.Request('https://sarmaaya.pk/robots.txt', headers=headers)
with urllib.request.urlopen(req_rob, timeout=5) as resp:
    print('=== ROBOTS.TXT ===')
    print(resp.read().decode('utf-8'))

# 2. Inspect OGDC page on sarmaaya
req_ogdc = urllib.request.Request('https://sarmaaya.pk/stocks/OGDC', headers=headers)
with urllib.request.urlopen(req_ogdc, timeout=10) as resp:
    html = resp.read().decode('utf-8')

soup = BeautifulSoup(html, 'html.parser')
print('=== SARMAAYA OGDC TITLE ===')
print(soup.title.string if soup.title else 'No title')

tables = soup.find_all('table')
print(f'Found {len(tables)} tables on Sarmaaya OGDC')
for i, t in enumerate(tables[:10]):
    th = [h.get_text(strip=True) for h in t.find_all('th')]
    print(f'Table {i} headers: {th}')
