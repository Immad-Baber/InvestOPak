"""Category D — Independent Financial News Data Quality & Cleaning Pipeline (Section 7).

STRICT RULES:
- Completely independent of Module 2 (zero modifications to Module 2).
- Performs ZERO sentiment classification and ZERO model retraining.
- Preserves original article identifiers, financial numbers, negation, currency, and URLs.
- Flags `text_coverage` (`FULL_TEXT`, `HEADLINE_AND_SUMMARY`, `HEADLINE_ONLY`),
  normalizes timestamps to Asia/Karachi (+05:00) without fabricating missing dates,
  clusters exact + near-duplicate syndicated articles into a separate duplicate-story
  mapping table, and checks explicit synthetic markers without guessing from prose.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import pandas as pd
from bs4 import BeautifulSoup

from config.settings import Module0Settings, get_settings

PKT_TZ = timezone(timedelta(hours=5), name="PKT")
HTML_TAG_RE = re.compile(r"<[^>]+>")
MULTI_WS_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[a-z0-9\u0600-\u06FF]+")
URDU_RE = re.compile(r"[\u0600-\u06FF]")
SMASHED_TS_RE = re.compile(r"(\b\d{4})(\d{2}:\d{2}\s*(?:am|pm)?)", re.IGNORECASE)
BOILERPLATE_RE = re.compile(r"^(?:e-?paper\s*\||404\s+not\s+found|page\s+not\s+found|access\s+denied|subscribe\s+now)", re.IGNORECASE)
MOJIBAKE_RE = re.compile(r"(?:Ã.|â€.|ï¿½|\ufffd)")
TRACKING_PARAMS = frozenset({"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid", "ref"})


def _normalize_text_preserve_financials(text: Any) -> Tuple[str, bool, bool]:
    """Return (clean_text, had_html, had_encoding_artifact)."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return "", False, False
    raw = str(text)
    if raw.strip().lower() in ("nan", "none", "null", "n/a", "...", "…"):
        return "", False, False
    had_html = bool("<" in raw and ">" in raw and HTML_TAG_RE.search(raw))
    had_enc = bool(MOJIBAKE_RE.search(raw))
    cleaned = html.unescape(raw)
    if had_html:
        try:
            cleaned = BeautifulSoup(cleaned, "html.parser").get_text(separator=" ")
        except Exception:
            cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = cleaned.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"').replace("\u00a0", " ")
    cleaned = MULTI_WS_RE.sub(" ", cleaned).strip()
    return cleaned, had_html, had_enc


def _canonical_url(url: Any) -> Tuple[str, bool]:
    if not url or (isinstance(url, float) and pd.isna(url)):
        return "", False
    raw = str(url).strip()
    if not raw or raw.lower() in ("nan", "none"):
        return "", False
    try:
        p = urlparse(raw)
        valid = bool(p.scheme in ("http", "https") and p.netloc and "." in p.netloc)
        netloc = p.netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        path = re.sub(r"/+", "/", p.path).rstrip("/")
        q = urlencode(sorted((k, v) for k, v in parse_qsl(p.query) if k.lower() not in TRACKING_PARAMS))
        return urlunparse(((p.scheme or "https").lower(), netloc, path, "", q, "")), valid
    except Exception:
        return raw.lower(), False


def _parse_ts_pkt(raw_ts: Any) -> Tuple[Optional[str], Optional[str], str]:
    """Return (iso_pkt, date_ymd, precision_tag)."""
    if raw_ts is None or (isinstance(raw_ts, float) and pd.isna(raw_ts)):
        return None, None, "MISSING"
    s = str(raw_ts).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return None, None, "MISSING"
    s = SMASHED_TS_RE.sub(r"\1 \2", s)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try:
            dt = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=PKT_TZ)
            return dt.isoformat(), s, "DATE_ONLY"
        except ValueError:
            return None, None, "INVALID"
    ts = pd.to_datetime(s, errors="coerce")
    if pd.isna(ts):
        return None, None, "INVALID"
    dt = ts.to_pydatetime()
    dt = dt.replace(tzinfo=PKT_TZ) if dt.tzinfo is None else dt.astimezone(PKT_TZ)
    if dt.year < 1995 or dt.year > 2030:
        return None, None, "IMPLAUSIBLE_YEAR"
    return dt.isoformat(), dt.strftime("%Y-%m-%d"), "DATETIME"


def _detect_lang_simple(text: str) -> str:
    if not text or len(text.strip()) < 4:
        return "UNKNOWN"
    urdu_n = len(URDU_RE.findall(text))
    latin_n = sum(1 for c in text if "a" <= c.lower() <= "z")
    tot = urdu_n + latin_n
    if tot < 3:
        return "UNKNOWN"
    if urdu_n / tot >= 0.7:
        return "ur"
    if urdu_n / tot >= 0.15:
        return "MIXED"
    return "en"


def clean_news_dataframe(
    rows: List[Dict[str, Any]],
    jaccard_threshold: float = 0.80,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Clean, validate, and deduplicate news records without running any sentiment inference.

    Returns: (cleaned_df, quarantined_df, duplicate_mapping_df, stats_dict)
    """
    orig_cnt = len(rows)
    if not rows:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {"original_rows": 0, "cleaned_rows": 0}

    cleaned_records: List[Dict[str, Any]] = []
    quarantined_records: List[Dict[str, Any]] = []

    html_contaminated = 0
    encoding_artifacts = 0
    invalid_urls = 0
    missing_sources = 0
    synthetic_flagged = 0

    for idx, r in enumerate(rows):
        origin = str(r.get("dataset_origin") or "UNKNOWN")
        raw_hl = r.get("headline") or r.get("title") or ""
        raw_sum = r.get("summary") or r.get("description") or ""
        raw_body = r.get("article_text") or r.get("body") or ""
        raw_src = r.get("source") or r.get("publisher") or ""
        raw_url = r.get("url") or r.get("link") or ""
        raw_pub = r.get("published_at") or r.get("published") or r.get("date")
        raw_id = str(r.get("news_id") or r.get("article_id") or "").strip()

        clean_hl, h1, e1 = _normalize_text_preserve_financials(raw_hl)
        clean_sum, h2, e2 = _normalize_text_preserve_financials(raw_sum)
        clean_body, h3, e3 = _normalize_text_preserve_financials(raw_body)
        if h1 or h2 or h3:
            html_contaminated += 1
        if e1 or e2 or e3:
            encoding_artifacts += 1

        # Collapse summary if identical to headline
        if clean_sum and clean_hl and clean_sum.lower() == clean_hl.lower():
            clean_sum = ""
        if clean_body and clean_hl and clean_body.lower() == clean_hl.lower():
            clean_body = ""

        # Boilerplate headline rescue ONLY if real body exists
        is_boilerplate = bool(BOILERPLATE_RE.match(clean_hl))
        if is_boilerplate and (clean_body or clean_sum):
            src_txt = clean_body or clean_sum
            first_s = re.split(r"(?<=[.!?])\s+", src_txt, maxsplit=1)[0][:180].strip()
            if len(first_s) >= 20:
                clean_hl = first_s
                is_boilerplate = False

        if len(clean_body) >= 60:
            cov = "FULL_TEXT"
            full_text = f"{clean_hl}. {clean_body}".strip(". ")
        elif len(clean_sum) >= 30:
            cov = "HEADLINE_AND_SUMMARY"
            full_text = f"{clean_hl}. {clean_sum}".strip(". ")
        else:
            cov = "HEADLINE_ONLY"
            full_text = clean_hl

        canon_url, url_valid = _canonical_url(raw_url)
        if not url_valid:
            invalid_urls += 1

        pub_iso, pub_date, ts_prec = _parse_ts_pkt(raw_pub)
        clean_src, _, _ = _normalize_text_preserve_financials(raw_src)
        if not clean_src:
            clean_src = "UNKNOWN"
            missing_sources += 1

        # Stable original article identifier preserved for RAG
        if raw_id and raw_id.lower() not in ("nan", "none"):
            art_id = f"{origin}:{raw_id}" if raw_id.isdigit() else raw_id
        else:
            basis = f"{canon_url}|{clean_hl}|{pub_date or ''}"
            art_id = f"{origin}_{hashlib.sha256(basis.encode('utf-8', errors='ignore')).hexdigest()[:16]}"

        # Explicit synthetic metadata check ONLY (never infers synthetic from prose style)
        is_synthetic = any(
            k in origin.lower() or k in clean_src.lower() or k in art_id.lower()
            for k in ("synthetic", "fixture", "mock_test")
        )
        if is_synthetic:
            synthetic_flagged += 1

        lang = _detect_lang_simple(full_text)
        raw_tickers = str(r.get("tickers") or r.get("symbols_mentioned") or "").strip()
        if raw_tickers.lower() in ("nan", "none", "market_wide"):
            raw_tickers = ""

        # Existing sentiment column marked explicitly as UNVERIFIED (never ground truth)
        existing_sent = str(r.get("sentiment_label") or "").strip()
        if existing_sent.lower() in ("nan", "none"):
            existing_sent = ""

        rec = {
            "article_id": art_id,
            "dataset_origin": origin,
            "source": clean_src,
            "original_url": str(raw_url or "").strip(),
            "canonical_url": canon_url,
            "url_valid": url_valid,
            "raw_published_at": str(raw_pub) if raw_pub is not None and not (isinstance(raw_pub, float) and pd.isna(raw_pub)) else None,
            "publication_timestamp": pub_iso,
            "publication_date": pub_date,
            "timestamp_precision": ts_prec,
            "available_from_timestamp": pub_iso,
            "is_pit_eligible": pub_iso is not None,
            "original_headline": str(raw_hl or ""),
            "clean_headline": clean_hl,
            "clean_summary": clean_sum,
            "clean_body": clean_body,
            "text_coverage": cov,
            "char_length": len(full_text),
            "word_count": len(full_text.split()),
            "language": lang,
            "had_html_contamination": h1 or h2 or h3,
            "had_encoding_artifact": e1 or e2 or e3,
            "is_synthetic_record": is_synthetic,
            "raw_tickers_metadata": raw_tickers,
            "existing_unverified_sentiment": existing_sent,
            "existing_sentiment_is_verified": False,
        }

        # Quarantine genuinely invalid / empty / boilerplate / synthetic records
        if not clean_hl or len(full_text) < 12 or len(full_text.split()) < 3:
            rec["quarantine_reason"] = "missing_or_too_short_text"
            quarantined_records.append(rec)
        elif is_boilerplate:
            rec["quarantine_reason"] = "boilerplate_or_error_page"
            quarantined_records.append(rec)
        elif is_synthetic:
            rec["quarantine_reason"] = "synthetic_record_excluded_from_real_data"
            quarantined_records.append(rec)
        else:
            cleaned_records.append(rec)

    # Deduplication & syndicated cluster mapping (richest text coverage wins as canonical)
    cov_rank = {"FULL_TEXT": 3, "HEADLINE_AND_SUMMARY": 2, "HEADLINE_ONLY": 1}
    cleaned_records.sort(
        key=lambda x: (cov_rank.get(x["text_coverage"], 0), 1 if x["publication_timestamp"] else 0, x["char_length"]),
        reverse=True,
    )

    seen_url: Dict[str, Tuple[str, str]] = {}       # url -> (cluster_id, canonical_article_id)
    seen_hl_hash: Dict[str, Tuple[str, str]] = {}   # hash -> (cluster_id, canonical_article_id)
    lsh_buckets: Dict[str, List[Tuple[str, str, Set[str]]]] = defaultdict(list)
    cluster_shingles: Dict[str, Tuple[str, Set[str]]] = {}

    dup_mappings: List[Dict[str, Any]] = []
    exact_dups = 0
    near_dups = 0
    cluster_seq = 1

    for rec in cleaned_records:
        norm_hl = " ".join(TOKEN_RE.findall(rec["clean_headline"].lower()))
        hl_hash = hashlib.sha256(norm_hl.encode("utf-8")).hexdigest() if len(norm_hl) >= 20 else ""

        matched: Optional[Tuple[str, str, str]] = None  # (cluster_id, canon_id, dup_type)
        if rec["canonical_url"] and rec["canonical_url"] in seen_url:
            cid, canon_id = seen_url[rec["canonical_url"]]
            matched = (cid, canon_id, "EXACT_URL_DUPLICATE")
        elif hl_hash and hl_hash in seen_hl_hash:
            cid, canon_id = seen_hl_hash[hl_hash]
            matched = (cid, canon_id, "EXACT_HEADLINE_DUPLICATE")

        if matched:
            cid, canon_id, dtype = matched
            rec["syndication_cluster_id"] = cid
            rec["is_canonical_in_cluster"] = False
            rec["duplicate_type"] = dtype
            exact_dups += 1
            dup_mappings.append(
                {
                    "duplicate_article_id": rec["article_id"],
                    "canonical_article_id": canon_id,
                    "syndication_cluster_id": cid,
                    "duplicate_type": dtype,
                    "duplicate_source": rec["source"],
                    "duplicate_date": rec["publication_date"],
                }
            )
            continue

        # Shingle LSH near-duplicate clustering
        toks = TOKEN_RE.findall((rec["clean_headline"] + " " + rec["clean_body"][:350]).lower())
        shingles = {" ".join(toks[i : i + 4]) for i in range(max(1, len(toks) - 3))} if toks else set()
        sorted_sh = sorted(shingles)
        step = max(1, len(sorted_sh) // 6)
        probes = sorted_sh[::step][:6]

        cand_cids: Set[str] = set()
        for pk in probes:
            for cid, _, _ in lsh_buckets.get(pk, ()):
                cand_cids.add(cid)

        best_cid = None
        best_canon = None
        best_sim = 0.0
        for cid in cand_cids:
            canon_id, rep_sh = cluster_shingles[cid]
            if not shingles or not rep_sh:
                continue
            sim = len(shingles & rep_sh) / len(shingles | rep_sh)
            if sim >= jaccard_threshold and sim > best_sim:
                best_sim = sim
                best_cid = cid
                best_canon = canon_id

        if best_cid is not None:
            rec["syndication_cluster_id"] = best_cid
            rec["is_canonical_in_cluster"] = False
            rec["duplicate_type"] = "NEAR_DUPLICATE_SYNDICATED"
            near_dups += 1
            dup_mappings.append(
                {
                    "duplicate_article_id": rec["article_id"],
                    "canonical_article_id": best_canon,
                    "syndication_cluster_id": best_cid,
                    "duplicate_type": "NEAR_DUPLICATE_SYNDICATED",
                    "jaccard_similarity": round(best_sim, 4),
                    "duplicate_source": rec["source"],
                    "duplicate_date": rec["publication_date"],
                }
            )
        else:
            cid = f"news_cluster_{cluster_seq:06d}"
            cluster_seq += 1
            rec["syndication_cluster_id"] = cid
            rec["is_canonical_in_cluster"] = True
            rec["duplicate_type"] = "CANONICAL_UNIQUE"
            cluster_shingles[cid] = (rec["article_id"], shingles)
            for pk in probes:
                if len(lsh_buckets[pk]) < 40:
                    lsh_buckets[pk].append((cid, rec["article_id"], shingles))

        if rec["canonical_url"]:
            seen_url[rec["canonical_url"]] = (rec["syndication_cluster_id"], rec["article_id"] if rec["is_canonical_in_cluster"] else best_canon or rec["article_id"])
        if hl_hash:
            seen_hl_hash[hl_hash] = (rec["syndication_cluster_id"], rec["article_id"] if rec["is_canonical_in_cluster"] else best_canon or rec["article_id"])

    clean_df = pd.DataFrame(cleaned_records)
    quar_df = pd.DataFrame(quarantined_records)
    dup_df = pd.DataFrame(dup_mappings)

    stats = {
        "original_rows": orig_cnt,
        "cleaned_total_rows": len(clean_df),
        "canonical_unique_clusters": int(clean_df["is_canonical_in_cluster"].sum()) if not clean_df.empty else 0,
        "exact_duplicates": exact_dups,
        "near_duplicate_syndicated": near_dups,
        "quarantined_rows": len(quar_df),
        "html_contaminated_cleaned": html_contaminated,
        "encoding_artifacts_detected": encoding_artifacts,
        "invalid_urls": invalid_urls,
        "missing_sources": missing_sources,
        "synthetic_records_flagged": synthetic_flagged,
        "text_coverage_breakdown": clean_df["text_coverage"].value_counts().to_dict() if not clean_df.empty else {},
        "timestamp_precision_breakdown": clean_df["timestamp_precision"].value_counts().to_dict() if not clean_df.empty else {},
        "source_coverage": clean_df["source"].value_counts().to_dict() if not clean_df.empty else {},
        "language_breakdown": clean_df["language"].value_counts().to_dict() if not clean_df.empty else {},
        "pit_eligible_rows": int(clean_df["is_pit_eligible"].sum()) if not clean_df.empty else 0,
    }
    return clean_df, quar_df, dup_df, stats


def clean_all_repository_news(
    settings: Optional[Module0Settings] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Load all primary read-only news datasets and run Module 0 cleaning (NO sentiment inference)."""
    settings = settings or get_settings()
    paths = settings.key_source_paths()
    all_rows: List[Dict[str, Any]] = []
    source_counts: Dict[str, int] = {}

    for key in ("news_articles_clean", "financial_news_historical", "master_news_corpus", "live_news_cache"):
        p = paths.get(key)
        if not p or not p.exists():
            continue
        if p.suffix.lower() == ".csv":
            df = pd.read_csv(p, low_memory=False)
            recs = df.to_dict(orient="records")
        elif p.suffix.lower() == ".json":
            raw = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            recs = raw if isinstance(raw, list) else []
        else:
            recs = []
        for r in recs:
            if isinstance(r, dict):
                r["dataset_origin"] = key
                all_rows.append(r)
        source_counts[key] = len(recs)

    clean_df, quar_df, dup_df, stats = clean_news_dataframe(all_rows, jaccard_threshold=settings.news_near_dup_jaccard)
    stats["source_file_counts"] = source_counts
    return clean_df, quar_df, dup_df, stats
