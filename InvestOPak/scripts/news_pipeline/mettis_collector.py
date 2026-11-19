"""
Mettis Global News Collector (Fast & Direct)
Extracts articles with headlines, summaries, and URLs directly from category sections.
"""

import os
import json
import requests
from bs4 import BeautifulSoup
from datetime import datetime
from typing import List, Dict

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
}

class MettisCollector:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        
    def fetch_categories(self) -> List[Dict]:
        """Scrapes category sections from Mettis Global."""
        categories = ['Equity', 'CorporateRoundup', 'Forex', 'Commodities', 'CompanyAnalysis']
        articles = []
        seen_urls = set()
        
        for cat in categories:
            url = f"https://mettisglobal.news/{cat}"
            try:
                resp = self.session.get(url, timeout=5)
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.text, 'html.parser')
                    for a in soup.find_all('a', href=True):
                        href = a['href']
                        raw_text = a.get_text(strip=True)
                        if len(raw_text) > 30 and not href.startswith('#') and not 'mailto:' in href and not 'javascript:' in href:
                            full_url = href if href.startswith('http') else f"https://mettisglobal.news{href}"
                            if full_url in seen_urls:
                                continue
                            seen_urls.add(full_url)
                            
                            headline = raw_text
                            summary = raw_text
                            if '.' in raw_text:
                                parts = raw_text.split('.', 1)
                                headline = parts[0]
                                summary = parts[1].strip() if len(parts) > 1 else raw_text
                                
                            articles.append({
                                "news_id": f"mettis_{full_url.rstrip('/').split('/')[-1]}",
                                "source": "Mettis Global",
                                "url": full_url,
                                "headline": headline[:150],
                                "summary": summary,
                                "content": raw_text,
                                "published_at": datetime.now().strftime('%Y-%m-%d'),
                                "collected_at": datetime.now().isoformat()
                            })
            except Exception as e:
                print(f"Notice Mettis {cat}: {e}", flush=True)
                
        return articles

    def run(self, max_enrich: int = 0) -> List[Dict]:
        print("Collecting Mettis Global category articles...", flush=True)
        all_items = self.fetch_categories()
        print(f"Discovered {len(all_items)} articles from Mettis Global.", flush=True)
        
        batch_file = os.path.join(self.output_dir, f"mettis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl")
        with open(batch_file, 'w', encoding='utf-8') as f:
            for item in all_items:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"Saved {len(all_items)} Mettis articles to {batch_file}", flush=True)
        return all_items

if __name__ == '__main__':
    c = MettisCollector("PSX-prototype-/InvestOPak/news data/raw/mettis")
    res = c.run()
    print("Mettis sample:", res[0]['headline'] if res else "None")
