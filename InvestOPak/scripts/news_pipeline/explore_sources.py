"""
Deep inspection of the 5 news sources:
1. Business Recorder
2. DAWN
3. The Express Tribune
4. Mettis Global
5. Profit by Pakistan Today
"""

import requests
import re
from bs4 import BeautifulSoup
import feedparser

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}

def test_dawn_newspaper():
    print("\n--- Testing DAWN Newspaper 2005 & 2015 & 2024 ---")
    for d in ['2005-02-12', '2015-06-10', '2024-01-15']:
        url = f"https://www.dawn.com/newspaper/{d}"
        resp = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(resp.text, 'html.parser')
        # check links
        story_links = []
        for a in soup.find_all('a', href=True):
            href = a['href']
            text = a.get_text(strip=True)
            if '/news/' in href:
                story_links.append((text, href))
        print(f"Date {d}: status {resp.status_code}, found {len(story_links)} /news/ links")
        for txt, h in story_links[:3]:
            print(f"   [{txt[:50]}] -> {h}")

def test_brecorder_categories():
    print("\n--- Testing Business Recorder Categories & Archives ---")
    urls = [
        "https://www.brecorder.com/markets",
        "https://www.brecorder.com/business-finance",
        "https://www.brecorder.com/br-research",
        "https://www.brecorder.com/stocks"
    ]
    for u in urls:
        resp = requests.get(u, headers=headers, timeout=10)
        soup = BeautifulSoup(resp.text, 'html.parser')
        news_links = []
        for a in soup.find_all('a', href=True):
            href = a['href']
            text = a.get_text(strip=True)
            if '/news/' in href and len(text) > 15:
                news_links.append((text, href))
        print(f"BR URL {u}: status {resp.status_code}, found {len(news_links)} story links")
        for txt, h in news_links[:2]:
            print(f"   [{txt[:50]}] -> {h}")

def test_profit_articles():
    print("\n--- Testing Profit by Pakistan Today ---")
    url = "https://profit.pakistantoday.com.pk/category/markets/"
    resp = requests.get(url, headers=headers, timeout=10)
    soup = BeautifulSoup(resp.text, 'html.parser')
    links = []
    for a in soup.find_all('a', href=True):
        href = a['href']
        text = a.get_text(strip=True)
        if re.search(r'/\d{4}/\d{2}/\d{2}/', href) and len(text) > 15:
            links.append((text, href))
    print(f"Profit Markets: status {resp.status_code}, found {len(links)} dated articles")
    for txt, h in links[:3]:
        print(f"   [{txt[:50]}] -> {h}")

def test_mettis_categories():
    print("\n--- Testing Mettis Global Categories ---")
    urls = [
        "https://mettisglobal.news/category/stock-exchange/",
        "https://mettisglobal.news/category/corporate-announcements/",
        "https://mettisglobal.news/category/economy/"
    ]
    for u in urls:
        resp = requests.get(u, headers=headers, timeout=10)
        soup = BeautifulSoup(resp.text, 'html.parser')
        links = []
        for a in soup.find_all('a', href=True):
            href = a['href']
            text = a.get_text(strip=True)
            if 'mettisglobal.news/' in href and not '/category/' in href and len(text) > 15:
                links.append((text, href))
        print(f"Mettis {u.split('/')[-2]}: status {resp.status_code}, found {len(links)} articles")
        for txt, h in links[:2]:
            print(f"   [{txt[:50]}] -> {h}")

if __name__ == '__main__':
    test_dawn_newspaper()
    test_brecorder_categories()
    test_profit_articles()
    test_mettis_categories()
