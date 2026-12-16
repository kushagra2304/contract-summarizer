"""Clean per-page text before splitting.

WHY clean at all: page headers ("ACME SERVICES AGREEMENT — CONFIDENTIAL"),
footers and page numbers repeat on every page. Left in, they end up inside
clauses, confuse the clause splitter, and add the same noise to every
embedding, which makes unrelated chunks look similar in Phase 2.

Line breaks are kept on purpose: the clause splitter finds headings line by line.
"""
import re
import unicodedata
from collections import Counter

from app.schemas import PageText

# Lines that are only a page number: "3", "- 3 -", "Page 3", "Page 3 of 12", "3/12".
PAGE_NUMBER_LINE = re.compile(
    r"^\s*(?:page\s*)?[-–—]?\s*\d{1,4}\s*(?:(?:of|/)\s*\d{1,4})?\s*[-–—]?\s*$",
    re.IGNORECASE,
)
# How many lines at the top and bottom of a page count as header/footer zone.
EDGE_LINES = 3
# A line counts as a repeated header/footer if it appears on at least this
# share of pages (and on at least 3 pages).
REPEAT_SHARE = 0.6


def _normalize(text: str) -> str:
    """Unicode and whitespace normalization.

    NFKC turns compatibility characters into plain ones: the ligature "ﬁ" -> "fi",
    non-breaking spaces -> normal spaces, full-width digits -> 0-9. Without it,
    "ﬁnal" and "final" are different strings to search, BM25 and embeddings.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")              # soft hyphens (invisible)
    text = re.sub(r"[ \t ]+", " ", text)       # runs of spaces -> one space
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(lines)


def _edge_indices(lines: list[str]) -> list[int]:
    """Indices of the header/footer zone: the first and last few non-empty lines.

    The zone is at most a third of the page, so on a short page body text
    is never mistaken for a header or footer.
    """
    non_empty = [i for i, line in enumerate(lines) if line]
    k = min(EDGE_LINES, max(1, len(non_empty) // 3))
    return sorted(set(non_empty[:k] + non_empty[-k:]))


def _edge_key(line: str) -> str:
    """Compare header/footer lines ignoring digits ("Page 3" == "Page 4")."""
    return re.sub(r"\d+", "#", line.lower()).strip()


def find_repeated_edge_lines(pages: list[list[str]]) -> set[str]:
    """Return keys of lines that repeat in the header/footer zone of most pages."""
    if len(pages) < 3:
        return set()  # too few pages to tell a header from content
    counts: Counter[str] = Counter()
    for lines in pages:
        counts.update({_edge_key(lines[i]) for i in _edge_indices(lines)})  # set: count once per page
    threshold = max(3, int(len(pages) * REPEAT_SHARE))
    return {key for key, n in counts.items() if n >= threshold and key}


def clean_pages(pages: list[PageText]) -> list[PageText]:
    """Return new PageText objects with normalized text and noise lines removed."""
    split_pages = [_normalize(p.text).split("\n") for p in pages]
    repeated = find_repeated_edge_lines(split_pages)

    cleaned: list[PageText] = []
    for page, lines in zip(pages, split_pages):
        # Only lines in the header/footer zone may be removed. A line saying "3"
        # in the middle of a page may be a table cell or a list number, and a
        # body sentence may happen to equal a header: both must stay.
        edge_idx = set(_edge_indices(lines))
        kept = [
            line
            for i, line in enumerate(lines)
            if i not in edge_idx
            or not (PAGE_NUMBER_LINE.match(line) or _edge_key(line) in repeated)
        ]
        text = "\n".join(kept)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()  # at most one blank line
        cleaned.append(page.model_copy(update={"text": text}))
    return cleaned
