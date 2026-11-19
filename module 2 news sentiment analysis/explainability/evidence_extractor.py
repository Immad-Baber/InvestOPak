"""Supporting evidence extractor for explainability, RAG retrieval, and Disconfirmation Agent.

CRITICAL SCIENTIFIC DISTINCTION (Section 13):
Extracted supporting passages are surface-level textual evidence spans that match
detected entities, events, and risk/polarity cues. They are explicitly labelled as
`EXTRACTED_SUPPORTING_PASSAGE` and MUST NOT be misrepresented as causal proofs of
the transformer model's internal attention or decision mechanics.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from entity_linking.company_matcher import CompanyMatch
from events.event_classifier import DetectedEvent

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

RISK_CUES_RE = re.compile(
    r"\b(?:loss|decline|drop|fall|slump|default|risk|debt|penalty|fine|lawsuit|shutdown|"
    r"shortage|inflation|hike|deficit|downgrade|probe|delay|halt|pressure|burden|warning|weak)\b",
    re.IGNORECASE,
)

POSITIVE_CUES_RE = re.compile(
    r"\b(?:profit|surge|jump|rally|growth|record|dividend|bonus|approval|boost|recovery|"
    r"discovery|expansion|upgrade|inflow|strong|robust|beat|surplus)\b",
    re.IGNORECASE,
)


@dataclass
class ArticleEvidence:
    article_id: str
    original_url: str
    publication_timestamp: Optional[str]
    source: str
    evidence_type: str = "EXTRACTED_SUPPORTING_PASSAGE"
    explanation_disclaimer: str = (
        "These excerpts are heuristically extracted supporting text passages for human audit "
        "and RAG grounding; they do NOT prove the internal neural reasoning of the sentiment model."
    )
    supporting_excerpts: List[str] = field(default_factory=list)
    risk_or_opposing_excerpts: List[str] = field(default_factory=list)
    entity_evidence: List[Dict[str, str]] = field(default_factory=list)
    event_evidence: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EvidenceExtractor:
    """Extracts grounded text snippets and opposing/risk excerpts from news articles."""

    def extract(
        self,
        article_id: str,
        analysis_text: str,
        original_url: str,
        publication_timestamp: Optional[str],
        source: str,
        sentiment: str,
        companies: Optional[List[CompanyMatch]] = None,
        events: Optional[List[DetectedEvent]] = None,
        max_excerpts: int = 3,
    ) -> ArticleEvidence:
        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(analysis_text or "") if s.strip()]
        if not sentences and analysis_text:
            sentences = [analysis_text[:280]]

        supporting: List[str] = []
        opposing_risk: List[str] = []

        # Pick supporting sentences aligned with detected sentiment cues + headline fallback
        for s in sentences:
            if sentiment == "POSITIVE" and POSITIVE_CUES_RE.search(s):
                supporting.append(s[:280])
            elif sentiment == "NEGATIVE" and RISK_CUES_RE.search(s):
                supporting.append(s[:280])
            if RISK_CUES_RE.search(s):
                opposing_risk.append(s[:280])

        if not supporting and sentences:
            supporting.append(sentences[0][:280])

        # Deduplicate preserving order
        supporting = list(dict.fromkeys(supporting))[:max_excerpts]
        opposing_risk = list(dict.fromkeys(opposing_risk))[:max_excerpts]

        entity_ev = [
            {
                "ticker": c.ticker,
                "relevance": c.relevance,
                "matched_text": c.matched_text,
                "excerpt": c.evidence_span[:200],
            }
            for c in (companies or [])
        ]

        event_ev = [
            {
                "event_type": e.event_type,
                "rule_name": e.rule_name,
                "matched_phrase": e.matched_phrase,
            }
            for e in (events or [])
            if e.event_type != "OTHER_UNKNOWN"
        ]

        return ArticleEvidence(
            article_id=article_id,
            original_url=original_url,
            publication_timestamp=publication_timestamp,
            source=source,
            supporting_excerpts=supporting,
            risk_or_opposing_excerpts=opposing_risk,
            entity_evidence=entity_ev,
            event_evidence=event_ev,
        )
