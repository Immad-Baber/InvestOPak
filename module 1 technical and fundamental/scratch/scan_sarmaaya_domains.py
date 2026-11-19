import urllib.request
import re

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

base = 'https://sarmaaya.pk'
chunks = [
    '/_next/static/chunks/0emj-zu5175fx.js',
    '/_next/static/chunks/1gf07vx1gsj6s.js',
    '/_next/static/chunks/43fh8casxiwo5.js',
    '/_next/static/chunks/44teyuzdw4ik7.js',
    '/_next/static/chunks/3c-1p73kbkznj.js'
]

urls = set()
for c in chunks:
    try:
        req = urllib.request.Request(base + c, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            text = resp.read().decode('utf-8', errors='ignore')
            m = re.findall(r'https?://[a-zA-Z0-9_\-\.]+(?:/api[^\s\"\'`]*)?', text)
            for u in m:
                if 'sarmaaya' in u or 'psx' in u:
                    urls.add(u)
    except Exception:
        pass

print('Found domain/API references:')
for u in sorted(urls):
    print('  ', u)
