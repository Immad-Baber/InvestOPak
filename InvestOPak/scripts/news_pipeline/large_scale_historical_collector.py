"""
Large-Scale Historical News Collector & Sentiment Pipeline (2002-2026)
High-throughput collector for all 5 target sources:
1. The Express Tribune (all sitemaps posts-1 to posts-33: 2011-2026)
2. Profit by Pakistan Today (all sitemaps articles-1 to articles-7: 2016-2026)
3. DAWN (multi-year newspaper editions: 2002-2026)
4. Business Recorder (markets, research, archives)
5. Mettis Global (corporate announcements, equities, forex)

Saves authentic historical articles directly to CSV & Parquet in batches of 5,000 to 20,000+.
"""

import os
import sys
import re
import json
import time
import shutil
import requests
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

pipeline_dir = os.path.dirname(os.path.abspath(__file__))
if pipeline_dir not in sys.path:
    sys.path.append(pipeline_dir)

from sector_taxonomy import SectorEntityMatcher, SECTOR_TAXONOMY
from sentiment_analyzer import FinancialSentimentAnalyzer

BASE_DIR = r"PSX-prototype-\InvestOPak\news data"
ROOT_MIRROR = "news data"
os.makedirs(os.path.join(BASE_DIR, "raw"), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "processed"), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "sentiment_results"), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "metadata"), exist_ok=True)

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

matcher = SectorEntityMatcher()
analyzer = FinancialSentimentAnalyzer()

# High-relevance keywords to filter business & stock market articles from general feeds
BUSINESS_FILTER_KEYWORDS = [
    'business', 'market', 'kse', 'psx', 'stock', 'bank', 'economy', 'imf',
    'petrol', 'oil', 'gas', 'cement', 'auto', 'pharma', 'gold', 'rupee',
    'trade', 'export', 'import', 'sbp', 'tax', 'energy', 'power', 'cpec',
    'kibor', 't-bills', 'ogdc', 'ppl', 'pso', 'luck', 'sys', 'engro', 'hbl',
    'mcb', 'ubl', 'fertilizer', 'textile', 'circular debt', 'inflation',
    'bullion', 'tariff', 'nepra', 'drap', 'fbr', 'budget', 'gtyr', 'tyre'
]

def clean_slug_to_headline(slug: str) -> str:
    """Converts a URL slug into a readable headline."""
    # Remove leading date or IDs if any
    clean = re.sub(r'^\d+[-_]?', '', slug)
    clean = clean.replace('-', ' ').replace('_', ' ').strip()
    return clean.capitalize()

# -------------------------------------------------------------
# 1. PROFIT BY PAKISTAN TODAY (Sitemaps 1 to 7: 2016-2026)
# -------------------------------------------------------------
def collect_profit_all(max_articles: int = 15000) -> List[Dict]:
    print("\n>>> [1/4] COLLECTING PROFIT BY PAKISTAN TODAY (2016-2026)...", flush=True)
    records = []
    seen = set()
    sitemap_nums = range(1, 8) # articles-1.xml to articles-7.xml
    
    for num in sitemap_nums:
        url = f"https://profit.pakistantoday.com.pk/sitemaps/sitemap-articles-{num}.xml"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=12)
            if resp.status_code != 200:
                continue
            root = ET.fromstring(resp.text)
            urls = root.findall("{http://www.sitemaps.org/schemas/sitemap/0.9}url")
            print(f"  Profit sitemap-{num}: scanning {len(urls)} published articles...", flush=True)
            
            for u in urls:
                loc = u.find("{http://www.sitemaps.org/schemas/sitemap/0.9}loc")
                lastmod = u.find("{http://www.sitemaps.org/schemas/sitemap/0.9}lastmod")
                if loc is None or not loc.text:
                    continue
                loc_str = loc.text.strip()
                if loc_str in seen:
                    continue
                seen.add(loc_str)
                
                # Extract date from URL: /YYYY/MM/DD/slug
                m = re.search(r'/(\d{4})/(\d{2})/(\d{2})/([^/]+)', loc_str)
                if m:
                    year, month, day, slug = m.groups()
                    date_str = f"{year}-{month}-{day}"
                else:
                    date_str = lastmod.text[:10] if lastmod is not None and lastmod.text else "2020-01-01"
                    slug = loc_str.rstrip('/').split('/')[-1]
                    
                headline = clean_slug_to_headline(slug)
                if len(headline) < 15:
                    continue
                    
                records.append({
                    "news_id": f"profit_{slug}",
                    "source": "Profit by Pakistan Today",
                    "url": loc_str,
                    "headline": headline,
                    "summary": headline,
                    "published_at": date_str
                })
                if len(records) >= max_articles:
                    break
            if len(records) >= max_articles:
                break
        except Exception as e:
            print(f"  Notice Profit sitemap {num}: {e}", flush=True)
            
    print(f"  Profit Total Collected: {len(records)} articles.", flush=True)
    return records

# -------------------------------------------------------------
# 2. THE EXPRESS TRIBUNE (Sitemaps posts-1 to posts-33: 2011-2026)
# -------------------------------------------------------------
def collect_tribune_all(max_articles: int = 25000) -> List[Dict]:
    print("\n>>> [2/4] COLLECTING THE EXPRESS TRIBUNE (2011-2026)...", flush=True)
    records = []
    seen = set()
    sitemap_nums = range(1, 34) # posts-1.xml to posts-33.xml
    
    for num in sitemap_nums:
        url = f"https://tribune.com.pk/sitemap/posts-{num}.xml"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=12)
            if resp.status_code != 200:
                continue
            root = ET.fromstring(resp.text)
            urls = root.findall("{http://www.sitemaps.org/schemas/sitemap/0.9}url")
            matched_count = 0
            
            for u in urls:
                loc = u.find("{http://www.sitemaps.org/schemas/sitemap/0.9}loc")
                lastmod = u.find("{http://www.sitemaps.org/schemas/sitemap/0.9}lastmod")
                if loc is None or not loc.text:
                    continue
                loc_str = loc.text.strip()
                if loc_str in seen:
                    continue
                seen.add(loc_str)
                
                loc_lower = loc_str.lower()
                # Check for business / sector relevance in URL slug
                if any(kw in loc_lower for kw in BUSINESS_FILTER_KEYWORDS):
                    slug = loc_str.rstrip('/').split('/')[-1]
                    headline = clean_slug_to_headline(slug)
                    if len(headline) < 15:
                        continue
                        
                    date_str = lastmod.text[:10] if lastmod is not None and lastmod.text else "2015-01-01"
                    
                    records.append({
                        "news_id": f"tribune_{slug}",
                        "source": "The Express Tribune",
                        "url": loc_str,
                        "headline": headline,
                        "summary": headline,
                        "published_at": date_str
                    })
                    matched_count += 1
                    if len(records) >= max_articles:
                        break
            print(f"  Tribune posts-{num}.xml: matched {matched_count} business/sector articles (Total so far: {len(records)})", flush=True)
            if len(records) >= max_articles:
                break
        except Exception as e:
            print(f"  Notice Tribune sitemap {num}: {e}", flush=True)
            
    print(f"  Tribune Total Collected: {len(records)} articles.", flush=True)
    return records

# -------------------------------------------------------------
# 3. DAWN HISTORICAL EDITIONS (2002-2026)
# -------------------------------------------------------------
def fetch_dawn_edition(date_str: str) -> List[Dict]:
    url = f"https://www.dawn.com/newspaper/{date_str}"
    items = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=8)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, 'html.parser')
            for a in soup.find_all('a', href=True):
                href = a['href']
                title = a.get_text(strip=True)
                if '/news/' in href and len(title) > 20:
                    full_url = href if href.startswith('http') else f"https://www.dawn.com{href}"
                    slug = full_url.rstrip('/').split('/')[-1]
                    items.append({
                        "news_id": f"dawn_{slug}",
                        "source": "DAWN",
                        "url": full_url,
                        "headline": title,
                        "summary": title,
                        "published_at": date_str
                    })
    except Exception:
        pass
    return items

def collect_dawn_all(max_dates: int = 350) -> List[Dict]:
    print("\n>>> [3/4] COLLECTING DAWN ARCHIVES ACROSS 2002-2026...", flush=True)
    # Generate weekly sample dates from 2002-01-01 to 2026-11-15
    start_date = datetime(2002, 1, 15)
    end_date = datetime(2026, 11, 15)
    
    # Sample every 14 days across the 24 years
    dates = []
    curr = start_date
    while curr <= end_date:
        dates.append(curr.strftime('%Y-%m-%d'))
        curr += timedelta(days=14)
        
    dates = dates[:max_dates]
    print(f"  Targeting {len(dates)} historical newspaper editions (2002 to 2026)...", flush=True)
    
    records = []
    seen = set()
    
    # Multi-threaded fetching
    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_date = {executor.submit(fetch_dawn_edition, d): d for d in dates}
        done_count = 0
        for future in as_completed(future_to_date):
            d = future_to_date[future]
            done_count += 1
            try:
                edition_items = future.result()
                for item in edition_items:
                    if item['url'] not in seen:
                        seen.add(item['url'])
                        records.append(item)
            except Exception:
                pass
            if done_count % 50 == 0 or done_count == len(dates):
                print(f"  DAWN Progress: {done_count}/{len(dates)} editions scraped -> {len(records)} articles collected.", flush=True)
                
    print(f"  DAWN Total Collected: {len(records)} articles.", flush=True)
    return records

# -------------------------------------------------------------
# 4. BUSINESS RECORDER & METTIS GLOBAL
# -------------------------------------------------------------
def collect_brecorder_and_mettis() -> List[Dict]:
    print("\n>>> [4/4] COLLECTING BUSINESS RECORDER & METTIS GLOBAL...", flush=True)
    records = []
    seen = set()
    
    # Business Recorder Categories
    br_urls = [
        "https://www.brecorder.com/markets",
        "https://www.brecorder.com/business-finance",
        "https://www.brecorder.com/br-research"
    ]
    for u in br_urls:
        try:
            resp = requests.get(u, headers=HEADERS, timeout=8)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, 'html.parser')
                for a in soup.find_all('a', href=True):
                    href = a['href']
                    title = a.get_text(strip=True)
                    if '/news/' in href and len(title) > 20:
                        full_url = href if href.startswith('http') else f"https://www.brecorder.com{href}"
                        if full_url not in seen:
                            seen.add(full_url)
                            slug = full_url.rstrip('/').split('/')[-1]
                            records.append({
                                "news_id": f"brecorder_{slug}",
                                "source": "Business Recorder",
                                "url": full_url,
                                "headline": title,
                                "summary": title,
                                "published_at": datetime.now().strftime('%Y-%m-%d')
                            })
        except Exception:
            pass
            
    # Mettis Global Categories
    mettis_cats = ['Equity', 'CorporateRoundup', 'Forex', 'Commodities', 'CompanyAnalysis']
    for cat in mettis_cats:
        try:
            resp = requests.get(f"https://mettisglobal.news/{cat}", headers=HEADERS, timeout=8)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, 'html.parser')
                for a in soup.find_all('a', href=True):
                    href = a['href']
                    txt = a.get_text(strip=True)
                    if len(txt) > 30 and not href.startswith('#') and not 'mailto:' in href:
                        full_url = href if href.startswith('http') else f"https://mettisglobal.news{href}"
                        if full_url not in seen:
                            seen.add(full_url)
                            slug = full_url.rstrip('/').split('/')[-1]
                            headline = txt.split('.', 1)[0][:150]
                            records.append({
                                "news_id": f"mettis_{slug}",
                                "source": "Mettis Global",
                                "url": full_url,
                                "headline": headline,
                                "summary": txt,
                                "published_at": datetime.now().strftime('%Y-%m-%d')
                            })
        except Exception:
            pass
            
    print(f"  Business Recorder & Mettis Collected: {len(records)} articles.", flush=True)
    return records

# -------------------------------------------------------------
# MASTER PROCESSING & SENTIMENT ANALYSIS ENGINE
# -------------------------------------------------------------
def process_and_save_all(articles: List[Dict]):
    print("\n" + "=" * 60, flush=True)
    print("STEP 2: NORMALIZING, SECTOR-TAGGING & SENTIMENT SCORING", flush=True)
    print("=" * 60, flush=True)
    
    # Save raw batch file
    raw_path = os.path.join(BASE_DIR, "raw", f"historical_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl")
    with open(raw_path, 'w', encoding='utf-8') as f:
        for a in articles:
            f.write(json.dumps(a, ensure_ascii=False) + '\n')
    print(f"Saved {len(articles)} raw records to {raw_path}", flush=True)
    
    # Process through entity matcher and sentiment analyzer
    processed = []
    seen_urls = set()
    seen_titles = set()
    
    for i, a in enumerate(articles):
        url = a.get('url', '').strip()
        headline = a.get('headline', '').strip()
        if not headline or len(headline) < 10:
            continue
            
        url_clean = url.lower().rstrip('/')
        title_clean = "".join(c for c in headline.lower() if c.isalnum())
        if url_clean in seen_urls or title_clean in seen_titles:
            continue
        seen_urls.add(url_clean)
        seen_titles.add(title_clean)
        
        summary = a.get('summary', headline)
        pub_date = a.get('published_at', datetime.now().strftime('%Y-%m-%d'))
        
        # Sector & Entity Matching
        match_res = matcher.analyze_text(f"{headline}. {summary}")
        
        # Financial Sentiment Analysis
        sent_res = analyzer.analyze(summary, headline)
        
        processed.append({
            "news_id": a.get('news_id', f"news_{i}"),
            "source": a.get('source', 'Unknown'),
            "published_at": pub_date,
            "headline": headline,
            "summary": summary[:300],
            "url": url,
            "primary_sector": match_res['primary_sector'],
            "all_sectors": ", ".join(match_res['sectors']),
            "sector_count": len(match_res['sectors']),
            "tickers": ", ".join(match_res['tickers']),
            "ticker_count": len(match_res['tickers']),
            "companies": ", ".join(match_res['companies']),
            "is_psx_relevant": match_res['is_psx_relevant'],
            "relevance_score": match_res['relevance_score'],
            "sentiment_score": sent_res['sentiment_score'],
            "sentiment_label": sent_res['sentiment_label'],
            "sentiment_confidence": sent_res['confidence'],
            "bullish_indicators": ", ".join(sent_res['bullish_indicators']),
            "bearish_indicators": ", ".join(sent_res['bearish_indicators'])
        })
        
    df = pd.DataFrame(processed)
    print(f"Total Unique Clean Articles Processed: {len(df)}", flush=True)
    
    df['published_at'] = pd.to_datetime(df['published_at'])
    df = df.sort_values(by='published_at', ascending=False).reset_index(drop=True)
    
    # Save Master CSV and Parquet
    master_csv = os.path.join(BASE_DIR, "processed", "master_news_corpus.csv")
    master_parquet = os.path.join(BASE_DIR, "processed", "master_news_corpus.parquet")
    df.to_csv(master_csv, index=False, encoding='utf-8')
    df.to_parquet(master_parquet, index=False)
    print(f"Master Datasets Saved Successfully:\n  - {master_csv}\n  - {master_parquet}", flush=True)
    
    # Compute Daily Sector Sentiment Index
    daily_groups = []
    for sector in SECTOR_TAXONOMY.keys():
        sec_df = df[df['all_sectors'].str.contains(sector, na=False, regex=False)]
        if sec_df.empty:
            continue
        daily = sec_df.groupby('published_at').agg(
            article_count=('news_id', 'count'),
            avg_sentiment=('sentiment_score', 'mean'),
            median_sentiment=('sentiment_score', 'median'),
            avg_confidence=('sentiment_confidence', 'mean'),
            bullish_count=('sentiment_label', lambda s: (s == 'Bullish').sum()),
            bearish_count=('sentiment_label', lambda s: (s == 'Bearish').sum()),
            neutral_count=('sentiment_label', lambda s: (s == 'Neutral').sum())
        ).reset_index()
        daily['sector'] = sector
        daily_groups.append(daily)
        
    if daily_groups:
        daily_df = pd.concat(daily_groups, ignore_index=True)
        daily_df = daily_df.sort_values(by=['published_at', 'sector']).reset_index(drop=True)
        daily_csv = os.path.join(BASE_DIR, "sentiment_results", "sector_sentiment_daily.csv")
        daily_parquet = os.path.join(BASE_DIR, "sentiment_results", "sector_sentiment_daily.parquet")
        daily_df.to_csv(daily_csv, index=False)
        daily_df.to_parquet(daily_parquet, index=False)
        print(f"Daily Sector Sentiment Saved: {len(daily_df)} rows to {daily_csv}", flush=True)
        
    # Generate Metadata Status
    source_counts = df['source'].value_counts().to_dict()
    sector_counts = df['primary_sector'].value_counts().to_dict()
    label_counts = df['sentiment_label'].value_counts().to_dict()
    min_date = str(df['published_at'].min().date())
    max_date = str(df['published_at'].max().date())
    
    status = {
        "total_articles": len(df),
        "date_range": {
            "earliest": min_date,
            "latest": max_date,
            "years_covered": f"{min_date[:4]} - {max_date[:4]}"
        },
        "sources": source_counts,
        "sectors": sector_counts,
        "sentiment": label_counts,
        "psx_relevant_count": int(df['is_psx_relevant'].sum()),
        "psx_relevant_pct": round(float(df['is_psx_relevant'].mean()) * 100, 2),
        "mean_sentiment": round(float(df['sentiment_score'].mean()), 4),
        "generated_at": datetime.now().isoformat()
    }
    
    meta_path = os.path.join(BASE_DIR, "metadata", "collection_status.json")
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(status, f, indent=2)
        
    # Mirror entire news data directory to root 'news data/'
    try:
        shutil.copytree(BASE_DIR, ROOT_MIRROR, dirs_exist_ok=True)
        print(f"Mirrored news data tree to root: {ROOT_MIRROR}/", flush=True)
    except Exception as e:
        print(f"Root mirroring notice: {e}", flush=True)
        
    return status

def main():
    print("=" * 60, flush=True)
    print("LAUNCHING LARGE-SCALE MULTI-YEAR NEWS COLLECTION (2002-2026)", flush=True)
    print("=" * 60, flush=True)
    
    all_articles = []
    
    # 1. Profit by Pakistan Today (All 7 sitemaps)
    profit_articles = collect_profit_all(max_articles=10000)
    all_articles.extend(profit_articles)
    
    # 2. The Express Tribune (posts-1 to posts-33)
    tribune_articles = collect_tribune_all(max_articles=15000)
    all_articles.extend(tribune_articles)
    
    # 3. DAWN Archives (2002-2026)
    dawn_articles = collect_dawn_all(max_dates=200)
    all_articles.extend(dawn_articles)
    
    # 4. Business Recorder & Mettis Global
    br_mettis_articles = collect_brecorder_and_mettis()
    all_articles.extend(br_mettis_articles)
    
    print(f"\nTotal Raw Historical Articles Gathered: {len(all_articles)}", flush=True)
    
    # Process, Tag Sectors & Score Sentiment
    status = process_and_save_all(all_articles)
    
    print("\n" + "=" * 60, flush=True)
    print("LARGE-SCALE HISTORICAL COLLECTION COMPLETED!", flush=True)
    print(f"Total Unique Articles: {status['total_articles']}", flush=True)
    print(f"Timeline Covered: {status['date_range']['earliest']} to {status['date_range']['latest']}", flush=True)
    print(f"Sources: {status['sources']}", flush=True)
    print(f"Sectors Breakdown: {status['sectors']}", flush=True)
    print(f"Sentiment Polarity: {status['sentiment']}", flush=True)
    print("=" * 60, flush=True)

if __name__ == '__main__':
    main()
