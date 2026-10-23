"""Script to seed historical news (2002-2026) and live news feeds into PostgreSQL."""
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.news import seed_historical_news_to_db, sync_live_news_to_db, load_live_cache, purge_irrelevant_articles_from_db
from backend.db.database import engine, text

def main():
    print("=" * 60)
    print("InvestOPak News Data Pipeline & Database Seeder")
    print("=" * 60)

    # 1. Check PostgreSQL Connection
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("[OK] PostgreSQL connection active.")
    except Exception as exc:
        print(f"[ERROR] Could not connect to PostgreSQL: {exc}")
        return

    # Purge any non-financial / non-market articles from previous runs
    print("\n[Purge] Purging non-financial / irrelevant articles from DB...")
    purged = purge_irrelevant_articles_from_db()
    print(f"Purged {purged} irrelevant non-market articles.")

    # 2. Seed Historical News
    print("\n[1/2] Seeding Historical News (2002-2026 CSV)...")
    t0 = time.time()
    hist_res = seed_historical_news_to_db()
    print(f"Historical Ingestion Result: {hist_res} (took {time.time() - t0:.2f}s)")

    # 3. Fetch and Persist Live News
    print("\n[2/2] Fetching Real Live News from Business Recorder, Tribune & Dawn...")
    t1 = time.time()
    live_res = sync_live_news_to_db()
    print(f"Live News Sync Result: {live_res} (took {time.time() - t1:.2f}s)")

    # 4. Check DB Counts
    with engine.connect() as conn:
        articles_count = conn.execute(text("SELECT count(*) FROM research.news_articles")).scalar()
        sources_count = conn.execute(text("SELECT count(*) FROM research.news_sources")).scalar()
        links_count = conn.execute(text("SELECT count(*) FROM research.article_stock_links")).scalar()
        sentiments_count = conn.execute(text("SELECT count(*) FROM research.news_sentiments")).scalar()

    print("\n" + "=" * 60)
    print("PostgreSQL Database News Summary:")
    print(f"  research.news_sources:        {sources_count} sources")
    print(f"  research.news_articles:       {articles_count} articles")
    print(f"  research.article_stock_links: {links_count} stock links")
    print(f"  research.news_sentiments:     {sentiments_count} sentiments")
    print("=" * 60)

if __name__ == "__main__":
    main()
