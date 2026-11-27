"""Audit and repair fundamental publication timestamps using official PSX regulatory announcements."""
from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd

module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("investopak.repair_timestamps")

def parse_date(d_str: str) -> Optional[datetime.date]:
    if not d_str or pd.isna(d_str):
        return None
    try:
        return pd.to_datetime(d_str).date()
    except Exception:
        return None

def repair_timestamps():
    logger.info("Starting Task 2: Fundamental Publication Timestamp Audit & Repair...")

    stmts_path = module_root / "data" / "processed" / "financials" / "financial_statements_master.csv"
    raw_dir = module_root / "data" / "raw" / "psx_portal"
    reports_dir = module_root / "reports"

    df_stmts = pd.read_csv(stmts_path)
    logger.info("Loaded %d master financial statement records.", len(df_stmts))

    # Load all stored announcements
    ann_by_sym = {}
    for json_file in raw_dir.glob("*_dps.json"):
        sym = json_file.stem.replace("_dps", "").upper()
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                d = json.load(f)
                ann_by_sym[sym] = d.get("announcements", [])
        except Exception:
            pass

    date_pattern = re.compile(r"(?:ended|ending)\s+([A-Za-z]+\s+\d{1,2},?\s+20\d\d)", re.IGNORECASE)

    audited_rows = []
    verified_count = 0
    estimated_count = 0

    for idx, row in df_stmts.iterrows():
        rec = dict(row)
        sym = str(row["symbol"]).upper()
        source = str(row["source"])
        period_end_dt = parse_date(str(row["period_end"]))

        # 1. PostgreSQL statements (already contain verified database publication timestamps)
        if source == "postgresql_financial_statements":
            rec["publication_date"] = str(row["filing_date"])[:10]
            rec["timestamp_certainty"] = "verified_database_timestamp"
            rec["publication_evidence"] = "market.financial_statements official published_at timestamp"
            rec["source_url"] = "postgresql://investopak/market.financial_statements"
            rec["is_verified"] = True
            rec["days_after_period_end"] = (parse_date(rec["publication_date"]) - period_end_dt).days if period_end_dt else None
            audited_rows.append(rec)
            verified_count += 1
            continue

        # 2. Check DPS Announcements for official regulatory filings
        anns = ann_by_sym.get(sym, [])
        best_match_ann = None
        best_ann_date = None

        if period_end_dt:
            for a in anns:
                title = a.get("title", "")
                d_str = a.get("date", "")
                ann_date = parse_date(d_str)
                if not ann_date or ann_date < period_end_dt:
                    continue

                # A. Exact period end string match
                m = date_pattern.search(title)
                if m:
                    extracted_pe = parse_date(m.group(1))
                    if extracted_pe == period_end_dt:
                        best_match_ann = title
                        best_ann_date = ann_date
                        break

                # B. Keyword match within plausible reporting window (20 to 120 days post period end)
                days_diff = (ann_date - period_end_dt).days
                if 20 <= days_diff <= 140:
                    t_lower = title.lower()
                    if str(period_end_dt.year) in title:
                        if any(k in t_lower for k in ["financial results", "transmission of quarterly", "transmission of annual", "half yearly", "annual report"]):
                            best_match_ann = title
                            best_ann_date = ann_date

        if best_match_ann and best_ann_date:
            rec["publication_date"] = str(best_ann_date)
            rec["timestamp_certainty"] = "verified_psx_announcement"
            rec["publication_evidence"] = f"Official PSX Regulatory Disclosure: '{best_match_ann}'"
            rec["source_url"] = f"https://dps.psx.com.pk/company/{sym}"
            rec["is_verified"] = True
            rec["days_after_period_end"] = (best_ann_date - period_end_dt).days if period_end_dt else None
            verified_count += 1
        else:
            # Explicitly mark estimated statutory deadline
            stat_dt = parse_date(row["filing_date"])
            stat_date = str(stat_dt) if stat_dt else "2024-10-31"
            rec["publication_date"] = stat_date
            rec["timestamp_certainty"] = "unverified_statutory_estimate"
            rec["publication_evidence"] = (
                f"Statutory deadline estimate (120d annual / 45d quarterly). "
                f"Official company board disclosure headline not present in recent DPS portal announcement feed."
            )
            rec["source_url"] = f"https://dps.psx.com.pk/company/{sym}"
            rec["is_verified"] = False
            rec["days_after_period_end"] = (stat_dt - period_end_dt).days if (stat_dt and period_end_dt) else None
            estimated_count += 1

        audited_rows.append(rec)

    df_audited = pd.DataFrame(audited_rows)

    out_csv = module_root / "data" / "processed" / "financials" / "financial_statements_audited_timestamps.csv"
    df_audited.to_csv(out_csv, index=False)
    logger.info("Saved audited financial statements to %s", out_csv)

    audit_summary = {
        "audit_timestamp": datetime.now().isoformat(),
        "total_financial_statements": len(df_audited),
        "verified_timestamps_count": verified_count,
        "verified_timestamps_pct": round(verified_count / len(df_audited) * 100, 2),
        "breakdown_by_certainty": df_audited["timestamp_certainty"].value_counts().to_dict(),
        "estimated_statutory_count": estimated_count,
        "estimated_statutory_pct": round(estimated_count / len(df_audited) * 100, 2),
        "companies_with_100pct_verified_timestamps": int(df_audited.groupby("symbol")["is_verified"].all().sum()),
        "total_companies_audited": df_audited["symbol"].nunique(),
        "policy": "Separated verified from estimated dates; uncertain records marked explicitly for sensitivity gating."
    }

    out_json = reports_dir / "publication_timestamp_audit.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)
    logger.info("Saved timestamp audit summary to %s", out_json)

    print(json.dumps(audit_summary, indent=2))

if __name__ == "__main__":
    repair_timestamps()
