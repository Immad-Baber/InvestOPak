"""
The Express Tribune News Collector
Extracts articles from Express Tribune business feed and chronological post sitemaps (2011-2026).
"""

import os
import json
import time
import requests
import feedparser
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup
from datetime import datetime
from typing import List, Dict

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

# Relevant keywords in Tribune URLs to pre-filter business, market, and sector stories
BUSINESS_URL_KEYWORDS = [
    'business', 'market', 'kse', 'psx', 'stock', 'bank', 'economy', 'imf',
    'petrol', 'oil', 'gas', 'cement', 'auto', 'pharma', 'gold', 'rupee',
    'trade', 'export', 'sbp', 'tax', 'energy', 'power', 'cpec', 'kibor'
]

class TribuneCollector:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        
    def fetch_feeds(self) -> List[Dict]:
        """Fetches latest articles from Tribune business feed."""
        feed_url = "https://tribune.com.pk/feed/business"
        articles = []
        try:
            feed = feedparser.parse(feed_url)
            for entry in feed.entries:
                link = entry.get('link', '')
                if not link:
                    continue
                title = entry.get('title', '').strip()
                summary = entry.get('summary', '').strip()
                summary = BeautifulSoup(summary, 'html.parser').get_text(strip=True) if summary else ""
                pub_date = entry.get('published', '')
                
                articles.append({
                    "news_id": f"tribune_{link.rstrip('/').split('/')[-1]}",
                    "source": "The Express Tribune",
                    "url": link,
                    "headline": title,
                    "summary": summary,
                    "content": summary,
                    "published_at": pub_date,
                    "collected_at": datetime.now().isoformat()
                })
        except Exception as e:
            print(f"Error fetching Tribune feed: {e}")
            
        return articles

    def fetch_sitemap_articles(self, sitemap_indices: List[int], max_per_sitemap: int = 50) -> List[Dict]:
        """
        Extracts historical business articles from post sitemaps spanning 2011 to 2026.
        """
        articles = []
        for idx in sitemap_indices:
            sitemap_url = f"https://tribune.com.pk/sitemap/posts-{idx}.xml"
            try:
                resp = self.session.get(sitemap_url, timeout=12)
                if resp.status_code != 200:
                    continue
                root = ET.fromstring(resp.text)
                urls = root.findall("{http://www.sitemaps.org/schemas/sitemap/0.9}url")
                
                count = 0
                for u in urls:
                    loc = u.find("{http://www.sitemaps.org/schemas/sitemap/0.9}loc")
                    lastmod = u.find("{http://www.sitemaps.org/schemas/sitemap/0.9}lastmod")
                    if loc is None or not loc.text:
                        continue
                    url_str = loc.text.lower()
                    
                    # Filter for business / finance / PSX keywords in URL slug
                    if any(kw in url_str for kw in BUSINESS_URL_KEYWORDS):
                        # Extract clean title from slug
                        slug = loc.text.rstrip('/').split('/')[-1]
                        title = slug.replace('-', ' ').capitalize()
                        
                        articles.append({
                            "news_id": f"tribune_{slug}",
                            "source": "The Express Tribune",
                            "url": loc.text,
                            "headline": title,
                            "summary": "",
                            "content": "",
                            "published_at": lastmod.text if lastmod is not None else "",
                            "collected_at": datetime.now().isoformat()
                        })
                        count += 1
                        if count >= max_per_sitemap:
                            break
                print(f"Tribune sitemap posts-{idx}.xml: matched {count} sector/business articles.")
            except Exception as e:
                print(f"Error reading Tribune sitemap {sitemap_url}: {e}")
                
        return articles

    def enrich_article_details(self, article: Dict) -> Dict:
        """Fetches full content for selected articles."""
        if article.get('content') and len(article['content']) > 150:
            return article
            
        try:
            resp = self.session.get(article['url'], timeout=10)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, 'html.parser')
                h1 = soup.find('h1')
                if h1:
                    article['headline'] = h1.get_text(strip=True)
                    
                story_body = soup.find('div', class_='story-text') or soup.find('div', class_='story__content') or soup.find('article')
                if story_body:
                    paras = [p.get_text(strip=True) for p in story_body.find_all('p') if len(p.get_text(strip=True)) > 20]
                    if paras:
                        article['content'] = " ".join(paras)
                        if not article.get('summary'):
                            article['summary'] = paras[0]
        except Exception:
            pass
        return article

    def run(self, sitemap_indices: List[int] = None, max_enrich: int = 30) -> List[Dict]:
        print("Collecting from The Express Tribune...")
        feed_items = self.fetch_feeds()
        
        if sitemap_indices is None:
            sitemap_indices = [1, 5, 10, 15, 20, 25, 30, 33] # Spans 2011 to 2026
            
        sitemap_items = self.fetch_sitemap_articles(sitemap_indices, max_per_sitemap=30)
        
        all_items = {item['url']: item for item in feed_items + sitemap_items}.values()
        print(f"Discovered {len(all_items)} articles from The Express Tribune.")
        
        enriched = []
        for i, item in enumerate(all_items):
            if i < max_enrich and (not item.get('content') or len(item['content']) < 100):
                item = self.enrich_article_details(item)
                time.sleep(0.1)
            enriched.append(item)
            
        batch_file = os.path.join(self.output_dir, f"tribune_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl")
        with open(batch_file, 'w', encoding='utf-8') as f:
            for item in enriched:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"Saved {len(enriched)} Tribune articles to {batch_file}")
        return enriched

if __name__ == '__main__':
    collector = TribuneCollector("PSX-prototype-/InvestOPak/news data/raw/tribune")
    items = collector.run(sitemap_indices=[1, 10, 25], max_enrich=10)
    print("Done. Sample:", items[0]['headline'] if items else 'None')
