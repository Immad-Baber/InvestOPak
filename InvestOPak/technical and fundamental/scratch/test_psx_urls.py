import urllib.request
import json

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

test_urls = [
    'https://dps.psx.com.pk/payouts',
    'https://dps.psx.com.pk/payouts/OGDC',
    'https://dps.psx.com.pk/historical',
    'https://dps.psx.com.pk/historical/OGDC',
    'https://dps.psx.com.pk/api/payouts',
    'https://dps.psx.com.pk/announcements/companies'
]

for u in test_urls:
    try:
        req = urllib.request.Request(u, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            content = resp.read()
            print(f"{u} -> {resp.status} ({resp.headers.get_content_type()}) len={len(content)}")
            if 'json' in resp.headers.get_content_type():
                print('   JSON preview:', content[:200])
            elif resp.status == 200:
                print('   HTML preview:', content[:150])
    except Exception as e:
        print(f"{u} -> Error: {e}")
