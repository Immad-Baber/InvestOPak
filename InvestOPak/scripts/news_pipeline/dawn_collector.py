"""
DAWN News Collector
Extracts articles from DAWN business feeds, category pages, and historical newspaper archives (2002-2026).
"""

import os
import json
import time
import requests
import feedparser
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from typing import List, Dict

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

class DAWNCollector:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        
    def fetch_feeds(self) -> List[Dict]:
        """Fetches latest articles from DAWN RSS feeds."""
        feed_urls = [
            "https://www.dawn.com/feeds/business",
            "https://www.dawn.com/feeds/latest-news"
        ]
        articles = []
        seen_urls = set()
        
        for feed_url in feed_urls:
            try:
                feed = feedparser.parse(feed_url)
                for entry in feed.entries:
                    link = entry.get('link', '')
                    if not link or link in seen_urls:
                        continue
                    seen_urls.add(link)
                    
                    title = entry.get('title', '').strip()
                    summary = entry.get('summary', '').strip()
                    summary = BeautifulSoup(summary, 'html.parser').get_text(strip=True) if summary else ""
                    pub_date = entry.get('published', '')
                    
                    articles.append({
                        "news_id": f"dawn_{link.rstrip('/').split('/')[-1]}",
                        "source": "DAWN",
                        "url": link,
                        "headline": title,
                        "summary": summary,
                        "content": summary,
                        "published_at": pub_date,
                        "collected_at": datetime.now().isoformat()
                    })
            except Exception as e:
                print(f"Error fetching DAWN feed {feed_url}: {e}")
                
        return articles

    def fetch_historical_newspaper_dates(self, dates: List[str]) -> List[Dict]:
        """
        Scrapes historical newspaper edition archives by date across 2002-2026.
        URL format: https://www.dawn.com/newspaper/YYYY-MM-DD
        """
        articles = []
        seen_urls = set()
        
        for date_str in dates:
            url = f"https://www.dawn.com/newspaper/{date_str}"
            try:
                resp = self.session.get(url, timeout=12)
                if resp.status_code != 200:
                    continue
                soup = BeautifulSoup(resp.text, 'html.parser')
                
                # Extract all story links
                for a in soup.find_all('a', href=True):
                    href = a['href']
                    title = a.get_text(strip=True)
                    if '/news/' in href and len(title) > 20:
                        full_url = href if href.startswith('http') else f"https://www.dawn.com{href}"
                        if full_url in seen_urls:
                            continue
                        seen_urls.add(full_url)
                        
                        articles.append({
                            "news_id": f"dawn_{full_url.rstrip('/').split('/')[-1]}",
                            "source": "DAWN",
                            "url": full_url,
                            "headline": title,
                            "summary": "",
                            "content": "",
                            "published_at": date_str,
                            "collected_at": datetime.now().isoformat()
                        })
                time.sleep(0.15)
            except Exception as e:
                print(f"Error scraping DAWN newspaper {date_str}: {e}")
                
        return articles

    def enrich_article_details(self, article: Dict) -> Dict:
        """Fetches full body text and exact publication timestamp."""
        if article.get('content') and len(article['content']) > 150:
            return article
            
        try:
            resp = self.session.get(article['url'], timeout=10)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, 'html.parser')
                # Time metadata
                time_meta = soup.find('meta', property='article:published_time') or soup.find('time')
                if time_meta:
                    if time_meta.get('content'):
                        article['published_at'] = time_meta['content']
                    elif time_meta.get('datetime'):
                        article['published_at'] = time_meta['datetime']
                        
                # Story content
                story_body = soup.find('div', class_='story__content') or soup.find('div', class_='story-body') or soup.find('article')
                if story_body:
                    paras = [p.get_text(strip=True) for p in story_body.find_all('p') if len(p.get_text(strip=True)) > 20]
                    if paras:
                        article['content'] = " ".join(paras)
                        if not article.get('summary'):
                            article['summary'] = paras[0]
        except Exception:
            pass
        return article

    def run(self, historical_sample_dates: List[str] = None, max_enrich: int = 40) -> List[Dict]:
        print("Collecting from DAWN feeds and archives...")
        feed_items = self.fetch_feeds()
        
        hist_items = []
        if historical_sample_dates:
            print(f"Fetching historical DAWN archives for {len(historical_sample_dates)} dates across 2002-2026...")
            hist_items = self.fetch_historical_newspaper_dates(historical_sample_dates)
            
        all_items = {item['url']: item for item in feed_items + hist_items}.values()
        print(f"Discovered {len(all_items)} articles from DAWN.")
        
        enriched = []
        for i, item in enumerate(all_items):
            if i < max_enrich and (not item.get('content') or len(item['content']) < 100):
                item = self.enrich_article_details(item)
                time.sleep(0.1)
            enriched.append(item)
            
        batch_file = os.path.join(self.output_dir, f"dawn_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl")
        with open(batch_file, 'w', encoding='utf-8') as f:
            for item in enriched:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"Saved {len(enriched)} DAWN articles to {batch_file}")
        return enriched

if __name__ == '__main__':
    collector = DAWNCollector("PSX-prototype-/InvestOPak/news data/raw/dawn")
    sample_dates = ["2005-03-15", "2010-06-20", "2015-10-14", "2020-04-10", "2024-01-15"]
    items = collector.run(historical_sample_dates=sample_dates, max_enrich=10)
    print("Done. Sample:", items[0]['headline'] if items else 'None')
