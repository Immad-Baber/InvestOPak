import requests
from bs4 import BeautifulSoup

s = requests.Session()
s.headers.update({
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': '*/*',
    'X-Requested-With': 'XMLHttpRequest',
    'Referer': 'https://dps.psx.com.pk/company/OGDC',
    'Origin': 'https://dps.psx.com.pk'
})

# 1. Visit company page first to obtain session cookies
resp1 = s.get('https://dps.psx.com.pk/company/OGDC', timeout=10)
print('Page visit status:', resp1.status_code, 'Cookies:', s.cookies.get_dict())

# 2. Now attempt POST /company/payouts
resp2 = s.post('https://dps.psx.com.pk/company/payouts', data={'symbol': 'OGDC'}, timeout=10)
print('Payouts status:', resp2.status_code, 'Length:', len(resp2.text))
if resp2.status_code == 200:
    soup = BeautifulSoup(resp2.text, 'html.parser')
    tables = soup.find_all('table')
    print(f'Found {len(tables)} tables')
    for i, t in enumerate(tables):
        th = [h.get_text(strip=True) for h in t.find_all('th')]
        print(f"Table {i} headers: {th}")
        for r in t.find_all('tr')[1:5]:
            print('  ', [td.get_text(strip=True) for td in r.find_all(['td', 'th'])])
