import urllib.request
import re

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

# Scan first 10 chunks
base = 'https://sarmaaya.pk'
chunks = [
    '/_next/static/chunks/0emj-zu5175fx.js',
    '/_next/static/chunks/1gf07vx1gsj6s.js',
    '/_next/static/chunks/1pvqu1r27uupv.js',
    '/_next/static/chunks/0dxydkwljwkhz.js',
    '/_next/static/chunks/0y6r63vjbw5eu.js',
    '/_next/static/chunks/3lw8nqanc0-km.js',
    '/_next/static/chunks/43fh8casxiwo5.js',
    '/_next/static/chunks/44teyuzdw4ik7.js',
    '/_next/static/chunks/3c-1p73kbkznj.js',
    '/_next/static/chunks/28o3p-wvrx8yk.js'
]

found_apis = set()

for c in chunks:
    try:
        url = base + c
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            text = resp.read().decode('utf-8', errors='ignore')
            matches = re.findall(r'\"(/[^\"]*(?:api|stock|financial|ratio|company)[^\"]*)\"', text)
            for m in matches:
                found_apis.add(m)
    except Exception as e:
        pass

print('Found API/path patterns in JS chunks:')
for p in sorted(found_apis):
    print('  ', p)
