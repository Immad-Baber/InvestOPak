import requests
from bs4 import BeautifulSoup

headers = {'User-Agent': 'Mozilla/5.0'}
resp = requests.get('https://mettisglobal.news/', headers=headers, timeout=10)
soup = BeautifulSoup(resp.text, 'html.parser')
links = soup.find_all('a', href=True)
nav_links = set()
for a in links:
    href = a['href']
    if 'mettisglobal.news' in href or href.startswith('/'):
        nav_links.add(href)

print(f"Total internal links on Mettis homepage: {len(nav_links)}")
for l in sorted(list(nav_links))[:30]:
    print(' ', l)
