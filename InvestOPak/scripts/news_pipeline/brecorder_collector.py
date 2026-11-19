"""
Business Recorder Collector
Extracts articles from Business Recorder feeds, market sections, research, and story pages.
"""

import os
import json
import time
import requests
import feedparser
from bs4 import BeautifulSoup
from datetime import datetime
from typing import List, Dict

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

class BRecorderCollector:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        
    def fetch_feeds(self) -> List[Dict]:
        """Fetches latest articles from BR RSS feeds."""
        feed_urls = [
            "https://www.brecorder.com/feeds/markets",
            "https://www.brecorder.com/feeds/business-finance",
            "https://www.brecorder.com/feeds/br-research",
            "https://www.brecorder.com/feeds/latest-news"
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
                    # Clean html from summary if any
                    summary = BeautifulSoup(summary, 'html.parser').get_text(strip=True) if summary else ""
                    pub_date = entry.get('published', '')
                    
                    articles.append({
                        "news_id": f"brecorder_{link.rstrip('/').split('/')[-1]}",
                        "source": "Business Recorder",
                        "url": link,
                        "headline": title,
                        "summary": summary,
                        "content": summary,
                        "published_at": pub_date,
                        "collected_at": datetime.now().isoformat()
                    })
            except Exception as e:
                print(f"Error fetching feed {feed_url}: {e}")
                
        return articles

    def fetch_section_pages(self, max_pages: int = 3) -> List[Dict]:
        """Scrapes section pages for recent articles."""
        sections = [
            "https://www.brecorder.com/markets",
            "https://www.brecorder.com/business-finance",
            "https://www.brecorder.com/br-research"
        ]
        articles = []
        seen_urls = set()
        
        for section in sections:
            try:
                resp = self.session.get(section, timeout=12)
                if resp.status_code != 200:
                    continue
                soup = BeautifulSoup(resp.text, 'html.parser')
                for a in soup.find_all('a', href=True):
                    href = a['href']
                    title = a.get_text(strip=True)
                    if '/news/' in href and len(title) > 20:
                        full_url = href if href.startswith('http') else f"https://www.brecorder.com{href}"
                        if full_url in seen_urls:
                            continue
                        seen_urls.add(full_url)
                        
                        articles.append({
                            "news_id": f"brecorder_{full_url.rstrip('/').split('/')[-1]}",
                            "source": "Business Recorder",
                            "url": full_url,
                            "headline": title,
                            "summary": "",
                            "content": "",
                            "published_at": "",
                            "collected_at": datetime.now().isoformat()
                        })
            except Exception as e:
                print(f"Error scraping BR section {section}: {e}")
                
        return articles

    def enrich_article_details(self, article: Dict) -> Dict:
        """Fetches full article content and publication timestamp if missing."""
        if article.get('content') and len(article['content']) > 150 and article.get('published_at'):
            return article
            
        try:
            resp = self.session.get(article['url'], timeout=10)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, 'html.parser')
                # Try finding time tag
                time_tag = soup.find('time') or soup.find('meta', property='article:published_time')
                if time_tag:
                    if time_tag.get('datetime'):
                        article['published_at'] = time_tag['datetime']
                    elif time_tag.get('content'):
                        article['published_at'] = time_tag['content']
                    else:
                        article['published_at'] = time_tag.get_text(strip=True)
                        
                # Story body paragraphs
                story_body = soup.find('div', class_='story__content') or soup.find('div', class_='story-content') or soup.find('article')
                if story_body:
                    paras = [p.get_text(strip=True) for p in story_body.find_all('p') if len(p.get_text(strip=True)) > 20]
                    if paras:
                        article['content'] = " ".join(paras)
                        if not article.get('summary'):
                            article['summary'] = paras[0]
        except Exception:
            pass
        return article

    def run(self, max_enrich: int = 50) -> List[Dict]:
        print("Collecting from Business Recorder feeds & sections...")
        feed_items = self.fetch_feeds()
        section_items = self.fetch_section_pages()
        
        all_items = {item['url']: item for item in feed_items + section_items}.values()
        print(f"Discovered {len(all_items)} articles from Business Recorder.")
        
        enriched = []
        for i, item in enumerate(all_items):
            if i < max_enrich and (not item.get('content') or len(item['content']) < 100):
                item = self.enrich_article_details(item)
                time.sleep(0.1) # Respectful delay
            enriched.append(item)
            
        # Save raw batch
        batch_file = os.path.join(self.output_dir, f"brecorder_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl")
        with open(batch_file, 'w', encoding='utf-8') as f:
            for item in enriched:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"Saved {len(enriched)} Business Recorder articles to {batch_file}")
        return enriched

if __name__ == '__main__':
    collector = BRecorderCollector("PSX-prototype-/InvestOPak/news data/raw/brecorder")
    items = collector.run(max_enrich=10)
    print("Done. Sample:", items[0]['headline'] if items else 'None')
