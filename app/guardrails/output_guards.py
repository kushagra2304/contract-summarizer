"""Checks on what the model returns (Phase 6).

The most damaging failure of a legal assistant is a confident quote that is
not in the contract. Every quote (in answers and risk findings) is checked
against the clause text it claims to come from.
"""
import re

from rapidfuzz import fuzz

QUOTE_MATCH_THRESHOLD = 90   # 0-100; tolerates small differences (spacing, punctuation)


def _norm(s: str) -> str:
    """Normalize what models change harmlessly: curly quotes, dashes, spacing, case."""
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .\"'").lower()


def quote_is_supported(quote: str, source_text: str) -> bool:
    """True if `quote` appears in `source_text`, exactly or nearly.

    partial_ratio finds the best-matching substring of the source and scores
    its similarity to the quote, so a quote with a changed comma still passes
    while an invented sentence does not.
    """
    q, t = _norm(quote), _norm(source_text)
    if not q:
        return False
    if q in t:
        return True
    if len(q) < 12:   # very short quotes: require an exact match
        return False
    return fuzz.partial_ratio(q, t) >= QUOTE_MATCH_THRESHOLD
