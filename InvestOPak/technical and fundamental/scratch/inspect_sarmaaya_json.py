import urllib.request
from bs4 import BeautifulSoup
import json
import re

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

req_ogdc = urllib.request.Request('https://sarmaaya.pk/stocks/OGDC', headers=headers)
with urllib.request.urlopen(req_ogdc, timeout=10) as resp:
    html = resp.read().decode('utf-8')

soup = BeautifulSoup(html, 'html.parser')

next_data = soup.find('script', id='__NEXT_DATA__')
if next_data:
    print('Found __NEXT_DATA__!')
    try:
        data = json.loads(next_data.string)
        print('NEXT_DATA keys:', list(data.keys()))
        props = data.get('props', {})
        print('Props keys:', list(props.keys()))
        pageProps = props.get('pageProps', {})
        print('PageProps keys:', list(pageProps.keys()))
        for k in pageProps.keys():
            val = pageProps[k]
            if isinstance(val, dict):
                print(f"  pageProps['{k}'] keys: {list(val.keys())[:10]}")
            elif isinstance(val, list):
                print(f"  pageProps['{k}'] len: {len(val)}")
            else:
                print(f"  pageProps['{k}']: {str(val)[:80]}")
    except Exception as e:
        print('Error parsing JSON:', e)
else:
    print('No __NEXT_DATA__ found. Checking other script tags...')
    for s in soup.find_all('script'):
        if s.string and len(s.string) > 100:
            if 'OGDC' in s.string or 'financial' in s.string or 'balance' in s.string:
                print('Found script with keyword, length:', len(s.string))
                print('Snippet:', s.string[:200])
