import urllib.request
from bs4 import BeautifulSoup
import re
import json

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

req_ogdc = urllib.request.Request('https://sarmaaya.pk/stocks/OGDC', headers=headers)
with urllib.request.urlopen(req_ogdc, timeout=10) as resp:
    html = resp.read().decode('utf-8')

soup = BeautifulSoup(html, 'html.parser')

pushes = []
for s in soup.find_all('script'):
    if s.string and 'self.__next_f.push' in s.string:
        # extract the string inside push([1, "..."])
        matches = re.findall(r'self\.__next_f\.push\(\[1,\s*"(.*?)"\]\)', s.string, re.DOTALL)
        for m in matches:
            pushes.append(m)

print(f'Found {len(pushes)} next_f chunks')
combined = "\n".join(pushes)

# Search for financial terms in combined
for term in ['revenue', 'sales', 'eps', 'pe_ratio', 'p_e', 'dividend', 'profit', 'balance', 'equity', 'liabilities']:
    matches = [m.start() for m in re.finditer(term, combined, re.I)]
    print(f"Term '{term}': {len(matches)} occurrences")
    if matches:
        idx = matches[0]
        # show surrounding 200 chars, decoding escape sequences
        raw_snippet = combined[max(0, idx - 50):min(len(combined), idx + 200)]
        print(f"   Snippet for {term}: {repr(raw_snippet)}")
