"""Financial-domain text normalization that preserves sentiment & numerical signals.

Explicitly preserves:
- Negation words (not, no, never, neither, decline, drop, fall, loss, default)
- Financial percentages (e.g., 14.5%, -3.2%)
- Currency expressions (Rs, Rs., PKR, $, USD, bn, mn, trillion, crore, lakh)
- Company names, tickers, and numerical figures
"""

from __future__ import annotations

import html
import re
import unicodedata

from bs4 import BeautifulSoup

SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", flags=re.IGNORECASE | re.DOTALL)
HTML_TAG_RE = re.compile(r"<[^>]+>")
MULTI_WS_RE = re.compile(r"\s+")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")

# Normalize curly quotes / fancy dashes to standard ASCII without losing minus signs
CHAR_TRANSLATIONS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": " - ",
        "\u2212": "-",
        "\u00a0": " ",
    }
)


def strip_html(text: str) -> str:
    """Safely remove HTML/XML markup while preserving textual content."""
    if not text:
        return ""
    text = html.unescape(text)
    if "<" in text and ">" in text:
        text = SCRIPT_STYLE_RE.sub(" ", text)
        try:
            soup = BeautifulSoup(text, "html.parser")
            text = soup.get_text(separator=" ")
        except Exception:
            text = HTML_TAG_RE.sub(" ", text)
    return text


def normalize_financial_text(text: str) -> str:
    """Normalize Unicode, markup, and whitespace while keeping financial tokens intact."""
    if not text:
        return ""
    cleaned = strip_html(text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = cleaned.translate(CHAR_TRANSLATIONS)
    # Remove non-printable control characters except standard spaces
    cleaned = "".join(ch if (ch.isprintable() or ch in ("\n", "\t")) else " " for ch in cleaned)
    cleaned = MULTI_WS_RE.sub(" ", cleaned).strip()
    return cleaned
