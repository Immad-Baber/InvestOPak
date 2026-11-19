import requests
from bs4 import BeautifulSoup

r = requests.get('https://mettisglobal.news/Equity', timeout=8, headers={'User-Agent': 'Mozilla/5.0'})
soup = BeautifulSoup(r.text, 'html.parser')
anchors = soup.find_all('a', href=True)
count = 0
for a in anchors:
    txt = a.get_text(strip=True)
    href = a['href']
    if len(txt) > 25 and not href.startswith('#') and not 'javascript' in href and not 'mailto' in href:
        print(f"[{txt}] -> {href}")
        count += 1
        if count >= 8:
            break
