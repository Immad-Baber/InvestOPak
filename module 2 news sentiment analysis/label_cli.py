"""Blind labelling tool: each annotator labels their OWN copy of a sheet. No model label is shown.

Run from inside the Module 2 folder:

    python label_cli.py --sheet artifacts/labels/psx_fresh_test_300_labeling_sheet.csv --annotator manahil
    python label_cli.py --sheet artifacts/labels/psx_fresh_test_300_labeling_sheet.csv --annotator taha
    python label_cli.py --sheet artifacts/labels/eval_v101_annotator_1.csv --annotator taha   # 2nd opinion on the 250

Each run writes <sheet>__<annotator>.csv and saves after every label, so you can quit any time.
Then combine both annotators with:  python -m training.adjudicate_labels --sheet <sheet> --annotators manahil taha

WHY BLIND: if the annotator sees the model's suggestion they tend to agree with it, and the
"human" labels stop being an independent check of the model.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

KEY_MAP = {"1": "POSITIVE", "2": "NEGATIVE", "3": "NEUTRAL"}
# Columns that could reveal a model's opinion are never printed.
HIDDEN = {"ai_reference_label", "sentiment", "pred_label", "finbert_label", "model_label", "sentiment_confidence"}


def annotator_copy(sheet: Path, annotator: str) -> Path:
    return sheet.with_name(f"{sheet.stem}__{annotator}.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sheet", type=Path, required=True)
    ap.add_argument("--annotator", required=True, help="short name, e.g. manahil")
    args = ap.parse_args()

    out = annotator_copy(args.sheet, args.annotator)
    if out.exists():
        df = pd.read_csv(out, dtype=str)
    else:
        src = pd.read_csv(args.sheet, dtype=str)
        df = src[[c for c in src.columns if c not in HIDDEN]].copy()
        df["label"], df["off_domain"], df["labelled_at_utc"] = "", "", ""
        df.to_csv(out, index=False, encoding="utf-8")
    df = df.fillna("")
    total, done = len(df), int(df["label"].ne("").sum())
    print(f"\n{args.annotator}: {total} articles, {done} done -> saving to {out.name}")
    print("Keys: [1] POSITIVE  [2] NEGATIVE  [3] NEUTRAL  [o] off-domain (saved as NEUTRAL + flag)  [s] skip  [q] quit")
    print("Rule: judge the tone OF THE HEADLINE for a PSX investor. Open the link only if the")
    print("      headline is cut off or unclear; do not let the rest of the article change the label.\n")

    for idx, row in df.iterrows():
        if row["label"]:
            continue
        print("=" * 72)
        print(f"{done + 1}/{total} | {row.get('source', '')} | {str(row.get('publication_timestamp', ''))[:10]}")
        print(f"Headline: {row.get('headline', '')}")
        if str(row.get("url", "")).startswith("http"):
            print(f"Link    : {row['url']}  (Ctrl+click to open)")
        text = str(row.get("text_for_annotation", "")).strip()
        if text and text != str(row.get("headline", "")).strip():
            print(f"Excerpt : {text[:500]}")
        while True:
            choice = input("Label: ").strip().lower()
            if choice in KEY_MAP or choice == "o":
                df.at[idx, "label"] = KEY_MAP.get(choice, "NEUTRAL")
                df.at[idx, "off_domain"] = "1" if choice == "o" else ""
                df.at[idx, "labelled_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                df.to_csv(out, index=False, encoding="utf-8")
                done += 1
                break
            if choice == "s":
                break
            if choice == "q":
                print(f"Saved {done}/{total} -> {out}")
                return
            print("Enter 1, 2, 3, o, s or q.")
    print(f"\nFinished: {done}/{total} labelled -> {out}")


if __name__ == "__main__":
    main()
