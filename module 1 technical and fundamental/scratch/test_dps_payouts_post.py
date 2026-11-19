import urllib.request
import urllib.parse
from bs4 import BeautifulSoup

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8',
    'X-Requested-With': 'XMLHttpRequest'
}

for sym in ['OGDC', 'DOL', 'SYS', 'ENGRO']:
    url = 'https://dps.psx.com.pk/company/payouts'
    data = urllib.parse.urlencode({'symbol': sym}).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode('utf-8')
            soup = BeautifulSoup(html, 'html.parser')
            tables = soup.find_all('table')
            print(f"=== {sym} PAYOUTS (len={len(html)}) ===")
            print(f"Found {len(tables)} tables")
            for i, t in enumerate(tables):
                th = [h.get_text(strip=True) for h in t.find_all('th')]
                print(f"  Table {i} headers: {th}")
                rows = t.find_all('tr')
                for r in rows[1:4]:
                    tds = [td.get_text(strip=True) for td in r.find_all(['td', 'th'])]
                    print('     ', tds)
    except Exception as e:
        print(f"Error for {sym}: {e}")
