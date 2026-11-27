import urllib.request
import json

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5'
}

test_urls = [
    'https://sarmaaya.pk/',
    'https://sarmaaya.pk/stocks/OGDC',
    'https://sarmaaya.pk/stocks/OGDC/financials',
    'https://sarmaaya.pk/api/stocks/OGDC',
    'https://sarmaaya.pk/robots.txt'
]

for u in test_urls:
    try:
        req = urllib.request.Request(u, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            content = resp.read()
            print(f"{u} -> {resp.status} ({resp.headers.get_content_type()}) len={len(content)}")
    except Exception as e:
        print(f"{u} -> Error: {e}")
