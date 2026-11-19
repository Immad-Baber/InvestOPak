"""
Profit by Pakistan Today News Collector (Fast & Direct)
Extracts articles with headlines, slugs, dates, and summaries from markets, economy, and featured sections.
"""

import os
import json
import re
import requests
from bs4 import BeautifulSoup
from datetime import datetime
from typing import List, Dict

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
}

class ProfitCollector:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        
    def fetch_sections(self) -> List[Dict]:
        """Scrapes articles from Profit sections."""
        urls = [
            "https://profit.pakistantoday.com.pk/",
            "https://profit.pakistantoday.com.pk/category/markets/",
            "https://profit.pakistantoday.com.pk/category/economy/",
            "https://profit.pakistantoday.com.pk/category/featured/"
        ]
        articles = []
        seen_urls = set()
        
        for u in urls:
            try:
                resp = self.session.get(u, timeout=6)
                if resp.status_code == 200:
                    soup = BeautifulSoup(resp.text, 'html.parser')
                    for a in soup.find_all('a', href=True):
                        href = a['href']
                        txt = a.get_text(strip=True)
                        # Match dated URLs: /YYYY/MM/DD/slug
                        m = re.search(r'/(\d{4})/(\d{2})/(\d{2})/([^/]+)', href)
                        if m and len(txt) > 20:
                            year, month, day, slug = m.groups()
                            date_str = f"{year}-{month}-{day}"
                            full_url = href if href.startswith('http') else f"https://profit.pakistantoday.com.pk{href}"
                            
                            if full_url in seen_urls:
                                continue
                            seen_urls.add(full_url)
                            
                            title = txt
                            # Clean up trailing date if stuck to headline (e.g. "Nov 17, 2026")
                            title = re.sub(r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},\s+\d{4}$', '', title).strip()
                            
                            articles.append({
                                "news_id": f"profit_{slug}",
                                "source": "Profit by Pakistan Today",
                                "url": full_url,
                                "headline": title,
                                "summary": title,
                                "content": title,
                                "published_at": date_str,
                                "collected_at": datetime.now().isoformat()
                            })
            except Exception as e:
                print(f"Notice Profit {u}: {e}", flush=True)
                
        return articles

    def run(self, max_enrich: int = 0) -> List[Dict]:
        print("Collecting Profit by Pakistan Today articles...", flush=True)
        all_items = self.fetch_sections()
        print(f"Discovered {len(all_items)} articles from Profit by Pakistan Today.", flush=True)
        
        batch_file = os.path.join(self.output_dir, f"profit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl")
        with open(batch_file, 'w', encoding='utf-8') as f:
            for item in all_items:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"Saved {len(all_items)} Profit articles to {batch_file}", flush=True)
        return all_items

if __name__ == '__main__':
    c = ProfitCollector("PSX-prototype-/InvestOPak/news data/raw/profit")
    res = c.run()
    print("Profit sample:", res[0]['headline'] if res else "None")
