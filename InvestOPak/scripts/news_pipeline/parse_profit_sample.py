import requests
from bs4 import BeautifulSoup
import re

r = requests.get('https://profit.pakistantoday.com.pk/category/markets/', timeout=8, headers={'User-Agent': 'Mozilla/5.0'})
soup = BeautifulSoup(r.text, 'html.parser')
for a in soup.find_all('a', href=True):
    href = a['href']
    txt = a.get_text(strip=True)
    if re.search(r'/\d{4}/\d{2}/\d{2}/', href) and len(txt) > 20:
        print(f"[{txt}] -> {href}")
