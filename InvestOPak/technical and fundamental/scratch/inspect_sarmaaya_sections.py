import urllib.request
from bs4 import BeautifulSoup

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

req_ogdc = urllib.request.Request('https://sarmaaya.pk/stocks/OGDC', headers=headers)
with urllib.request.urlopen(req_ogdc, timeout=10) as resp:
    html = resp.read().decode('utf-8')

soup = BeautifulSoup(html, 'html.parser')

for section_id in ['financials', 'ratios', 'company-reports', 'company-info']:
    el = soup.find(id=section_id)
    if el:
        print(f"=== FOUND SECTION #{section_id} ===")
        # print text content
        lines = [line.strip() for line in el.get_text().split('\n') if line.strip()]
        print('Sample text lines:', lines[:20])
    else:
        print(f"Section #{section_id} not found by id. Searching elements containing id or class...")
