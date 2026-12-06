"""Target-specific sentiment input: "how is this news for COMPANY X?", not "how does the headline feel?".

WHY
---
General headline sentiment mislabels company news in two common ways:
  * "PSO receivables climb to Rs908bn as SNGPL dues exceed Rs535bn"  -> negative for SNGPL, and
    negative (unpaid money) for PSO, though "climb" reads positive;
  * "K-Electric appoints former PSO MD as new CEO" -> neutral for PSO, whatever the tone.
So each (article, target) pair is classified separately. The model receives a sentence PAIR:
    text_a = the target ("Pakistan State Oil (PSO)")
    text_b = the sentences of the article that mention the target (plus the headline)
BERT-style models (FinBERT included) are pre-trained on sentence pairs, so this needs no
architecture change: tokenizer(text_a, text_b) produces "[CLS] target [SEP] text [SEP]".
"""
from __future__ import annotations

import re
from typing import Iterable, List, Tuple

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")

MARKET_TARGET = "Pakistan Stock Exchange (KSE-100 market)"


def target_label(ticker: str = "", company_name: str = "", sector: str = "") -> str:
    """Human-readable target string used as text_a."""
    if ticker and company_name:
        return f"{company_name} ({ticker})"
    if ticker:
        return ticker
    if sector:
        return f"{sector} sector"
    return MARKET_TARGET


def target_focused_text(headline: str, body: str, aliases: Iterable[str], max_chars: int = 1200,
                        context: int = 1) -> Tuple[str, int]:
    """Headline + the body sentences that mention any alias (with `context` neighbours).

    Returns (text, n_mention_sentences). If the body never mentions the target (headline-only
    data, or the company is only in the headline), the first sentences are used instead."""
    headline = (headline or "").strip()
    body = (body or "").strip()
    if not body:
        return headline, 0
    sents = [s.strip() for s in _SENT_SPLIT.split(body) if s.strip()]
    pats = [re.compile(r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?![A-Za-z0-9])", re.I)
            for a in aliases if a and len(a) >= 3]
    hit = [i for i, s in enumerate(sents) if any(p.search(s) for p in pats)]
    keep: List[int] = []
    for i in hit:
        for j in range(max(0, i - context), min(len(sents), i + context + 1)):
            if j not in keep:
                keep.append(j)
    if not keep:
        keep = list(range(min(3, len(sents))))
    chosen = " ".join(sents[i] for i in sorted(keep))
    text = f"{headline}. {chosen}" if headline else chosen
    return text[:max_chars], len(hit)
