"""Interactive CLI helper to manually label the 250-article blind evaluation set.

Auto-saves after every single label so progress can never be lost.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

LABELS_CSV = Path(__file__).resolve().parent / "artifacts" / "labels" / "eval_v101_annotator_1.csv"
KEY_MAP = {"1": "POSITIVE", "2": "NEGATIVE", "3": "NEUTRAL"}


def main() -> None:
    if not LABELS_CSV.exists():
        print(f"Error: {LABELS_CSV} not found.")
        return

    df = pd.read_csv(LABELS_CSV)
    if "human_article_sentiment" not in df.columns:
        df["human_article_sentiment"] = ""

    filled_mask = df["human_article_sentiment"].fillna("").astype(str).str.strip().ne("")
    done = int(filled_mask.sum())
    total = len(df)
    print(f"\nLoaded {total} articles ({done} already labeled, {total - done} remaining).")
    print("Controls: [1]=POSITIVE  [2]=NEGATIVE  [3]=NEUTRAL  [s]=skip  [q]=quit\n")

    for idx, row in df.iterrows():
        existing = str(row.get("human_article_sentiment") or "").strip()
        if existing and existing.lower() != "nan":
            continue

        print("=" * 72)
        print(f"Item {row.get('eval_item_no', idx + 1)}/{total} | Source: {row.get('source')} | Date: {str(row.get('publication_timestamp'))[:10]}")
        if pd.notna(row.get("target_ticker")) and str(row.get("target_ticker")).strip():
            print(f"Target Ticker: {row.get('target_ticker')} | Sector: {row.get('detected_sectors')}")
        print(f"Headline: {row.get('headline')}")
        text = str(row.get("text_for_annotation") or "").strip()
        if text and text != str(row.get("headline") or "").strip():
            print(f"Excerpt : {text[:500]}")

        while True:
            choice = input("Label [1=POS, 2=NEG, 3=NEU, s=skip, q=quit]: ").strip().lower()
            if choice in KEY_MAP:
                df.at[idx, "human_article_sentiment"] = KEY_MAP[choice]
                df.to_csv(LABELS_CSV, index=False, encoding="utf-8")
                done += 1
                print(f"Saved {KEY_MAP[choice]} ({done}/{total} labeled).")
                break
            if choice == "s":
                print("Skipped.")
                break
            if choice == "q":
                print(f"Progress saved ({done}/{total} labeled) -> {LABELS_CSV}")
                return
            print("Invalid input. Enter 1, 2, 3, s, or q.")

    print(f"\nAll done! {done}/{total} articles labeled in {LABELS_CSV}")


if __name__ == "__main__":
    main()
