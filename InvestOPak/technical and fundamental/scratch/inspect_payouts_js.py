import urllib.request
from bs4 import BeautifulSoup
import re

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}
url = 'https://dps.psx.com.pk/payouts'
req = urllib.request.Request(url, headers=headers)
with urllib.request.urlopen(req, timeout=10) as resp:
    html = resp.read().decode('utf-8')

soup = BeautifulSoup(html, 'html.parser')
scripts = [s.get('src') for s in soup.find_all('script') if s.get('src')]
print('External scripts on /payouts:', scripts)

inline = [s.string for s in soup.find_all('script') if s.string]
for s in inline:
    # search for api, fetch, ajax
    matches = re.findall(r'[\'\"`](/[^\'\"`\s]*)[\'\"`]', s)
    if matches:
        print('Path matches:', matches[:10])
