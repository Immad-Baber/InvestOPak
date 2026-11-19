"""Exact duplicate and near-duplicate / syndicated article clustering.

Ensures syndicated stories reprinted across multiple Pakistani publishers
(e.g., DAWN, Business Recorder, Express Tribune, Profit) are grouped under one
`syndication_cluster_id` and NOT counted as independent evidence during aggregation.

Uses pure-Python LSH over word-shingle hashes + exact Jaccard verification (O(N) average).
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from .cleaning import CleanedArticle

TOKEN_RE = re.compile(r"[a-z0-9\u0600-\u06FF]+")


@dataclass
class DeduplicationResult:
    total_input: int
    valid_input: int
    exact_duplicates: int
    near_duplicates: int
    unique_clusters: int
    articles: List[CleanedArticle]


def _normalize_for_hash(text: str) -> str:
    return " ".join(TOKEN_RE.findall(text.lower()))


def _word_shingles(text: str, k: int = 4) -> Set[str]:
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        return set()
    if len(tokens) < k:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def _rank_richness(art: CleanedArticle) -> Tuple[int, int, int]:
    """Prefer FULL_TEXT over HEADLINE_AND_SUMMARY over HEADLINE_ONLY, then longer text & dated."""
    cov_rank = {"FULL_TEXT": 3, "HEADLINE_AND_SUMMARY": 2, "HEADLINE_ONLY": 1}.get(art.text_coverage, 0)
    ts_rank = 1 if art.publication_timestamp else 0
    return (cov_rank, ts_rank, art.char_length)


class ArticleDeduplicator:
    """Detects exact duplicates and clusters near-duplicate syndicated articles."""

    def __init__(
        self,
        jaccard_threshold: float = 0.80,
        shingle_size: int = 4,
        band_keys_per_doc: int = 6,
    ) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.shingle_size = shingle_size
        self.band_keys_per_doc = band_keys_per_doc

    def deduplicate(self, articles: List[CleanedArticle]) -> DeduplicationResult:
        # Sort stably so richest version of any duplicate URL/headline becomes canonical representative
        indexed = list(enumerate(articles))
        indexed.sort(key=lambda pair: _rank_richness(pair[1]), reverse=True)

        seen_url_to_cluster: Dict[str, str] = {}
        seen_text_hash_to_cluster: Dict[str, str] = {}

        # Inverted LSH bucket: shingle_band_hash -> list of (cluster_id, shingle_set)
        lsh_buckets: Dict[str, List[Tuple[str, Set[str]]]] = defaultdict(list)
        cluster_reps: Dict[str, Set[str]] = {}

        exact_dups = 0
        near_dups = 0
        valid_count = 0
        next_cluster_num = 1

        for _, art in indexed:
            if not art.is_valid:
                art.syndication_cluster_id = None
                art.is_canonical_in_cluster = False
                continue
            valid_count += 1

            # 1. Exact duplicate check by canonical URL or normalized headline+text hash
            norm_hl = _normalize_for_hash(art.clean_headline)
            norm_text = _normalize_for_hash(art.analysis_text[:500])
            text_hash = hashlib.sha256(f"{norm_hl}|{norm_text}".encode("utf-8")).hexdigest()
            hl_hash = hashlib.sha256(norm_hl.encode("utf-8")).hexdigest() if len(norm_hl) >= 25 else ""

            matched_cluster = None
            if art.canonical_url and art.canonical_url in seen_url_to_cluster:
                matched_cluster = seen_url_to_cluster[art.canonical_url]
            elif text_hash in seen_text_hash_to_cluster:
                matched_cluster = seen_text_hash_to_cluster[text_hash]
            elif hl_hash and hl_hash in seen_text_hash_to_cluster:
                matched_cluster = seen_text_hash_to_cluster[hl_hash]

            if matched_cluster is not None:
                art.is_exact_duplicate = True
                art.is_near_duplicate = False
                art.syndication_cluster_id = matched_cluster
                art.is_canonical_in_cluster = False
                exact_dups += 1
                if art.canonical_url:
                    seen_url_to_cluster[art.canonical_url] = matched_cluster
                continue

            # 2. Near-duplicate / syndicated article clustering via shingle LSH + exact Jaccard
            shingles = _word_shingles(art.clean_headline + " " + art.clean_body[:400], k=self.shingle_size)
            # Deterministic small set of representative shingles as LSH candidate keys
            sorted_shingles = sorted(shingles)
            step = max(1, len(sorted_shingles) // max(self.band_keys_per_doc, 1))
            probe_keys = sorted_shingles[::step][: self.band_keys_per_doc]

            candidate_clusters: Set[str] = set()
            for key in probe_keys:
                for cid, _ in lsh_buckets.get(key, ()):
                    candidate_clusters.add(cid)

            best_cluster = None
            best_sim = 0.0
            for cid in candidate_clusters:
                sim = _jaccard(shingles, cluster_reps[cid])
                if sim >= self.jaccard_threshold and sim > best_sim:
                    best_sim = sim
                    best_cluster = cid

            if best_cluster is not None:
                art.is_exact_duplicate = False
                art.is_near_duplicate = True
                art.syndication_cluster_id = best_cluster
                art.is_canonical_in_cluster = False
                near_dups += 1
            else:
                cid = f"cluster_{next_cluster_num:06d}"
                next_cluster_num += 1
                art.is_exact_duplicate = False
                art.is_near_duplicate = False
                art.syndication_cluster_id = cid
                art.is_canonical_in_cluster = True
                cluster_reps[cid] = shingles
                for key in probe_keys:
                    # Cap per-bucket length to keep runtime O(N) on ubiquitous phrases
                    if len(lsh_buckets[key]) < 40:
                        lsh_buckets[key].append((cid, shingles))

            if art.canonical_url:
                seen_url_to_cluster[art.canonical_url] = art.syndication_cluster_id
            seen_text_hash_to_cluster[text_hash] = art.syndication_cluster_id
            if hl_hash:
                seen_text_hash_to_cluster[hl_hash] = art.syndication_cluster_id

        return DeduplicationResult(
            total_input=len(articles),
            valid_input=valid_count,
            exact_duplicates=exact_dups,
            near_duplicates=near_dups,
            unique_clusters=len(cluster_reps),
            articles=articles,
        )
