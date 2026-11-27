import urllib.request
from bs4 import BeautifulSoup

url = 'https://dps.psx.com.pk/company/OGDC'
headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
req = urllib.request.Request(url, headers=headers)
with urllib.request.urlopen(req, timeout=10) as resp:
    html = resp.read().decode('utf-8')

soup = BeautifulSoup(html, 'html.parser')

payouts_div = soup.find(id=lambda x: x and 'payout' in x.lower())
if payouts_div:
    print('Found payouts div by id:', payouts_div.get('id'))
    print(payouts_div.prettify()[:2000])
else:
    # Look for container with text Payouts
    for div in soup.find_all(['div', 'section']):
        h = div.find(['h1', 'h2', 'h3', 'h4'])
        if h and 'payout' in h.get_text().lower():
            print('Found payouts container:', h.get_text())
            print(div.prettify()[:2000])
            break
