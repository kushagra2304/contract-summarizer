"""Split contract text into clauses, with numbers, headings and page ranges.

WHY clauses instead of fixed 1,000-character chunks (v1):
- A clause is the unit of legal meaning. "Termination" is one idea; cutting it
  at character 1,000 gives the risk model half a clause.
- Clause numbers and headings make results readable ("Clause 7.2") and give the
  embedding model context in Phase 2.
- Page ranges make citations possible.

HOW it works, in four steps:
1. Scan line by line for heading candidates: numbered lines ("7.2 Termination",
   "8. Fees. The Client shall..."), keyword lines ("ARTICLE IV", "Section 5"),
   and short ALL-CAPS lines ("CONFIDENTIALITY").
2. Accept a numbered candidate only if it is a plausible NEXT number after the
   previous accepted heading (7 -> 7.1 -> 7.2 -> 8). This stops numbered lists
   inside a clause ("1. the Client shall...") and wrapped lines that begin with
   a number ("30 days after...") from being mistaken for new clauses.
3. Cut the text between accepted headings into clauses, and map character
   offsets back to page numbers.
4. Split clauses that are too long for the embedding model into parts, keeping
   number and heading on every part. If too few headings are found at all, fall
   back to plain recursive splitting so ingestion never fails.

Limitations to know (and to mention in interviews): unusual numbering styles
("(1)", "A.", "§ 4"), headings split over two lines, multi-column layouts and
tables can confuse it. The unit tests in tests/test_clause_splitter.py pin down
what is supported; add a test for every real contract that breaks it.
"""
import re
from bisect import bisect_right
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.schemas import Clause, PageText, SplitMethod

# --- Patterns ----------------------------------------------------------------
# Optional keyword, then a number ("7", "7.2", "7.2.1") or, after a keyword,
# a Roman numeral ("ARTICLE IV"), then a separator, then the rest of the line.
NUMBERED = re.compile(
    r"""^(?P<kw>article|section|clause)?\s*
        (?P<num>\d{1,3}(?:\.\d{1,3}){0,2}|[ivxlcdm]{1,7})
        (?P<sep>[.):]?)\s+
        (?P<rest>\S.*)$""",
    re.IGNORECASE | re.VERBOSE,
)
# A short ALL-CAPS line such as "CONFIDENTIALITY" or "GOVERNING LAW".
ALL_CAPS = re.compile(r"^[A-Z][A-Z0-9&,'’()\- ]{2,60}$")
# Split an inline heading from its body: "Fees. The Client shall..." -> "Fees", "The Client shall..."
INLINE_TITLE = re.compile(r"^(?P<title>[A-Z\"“(][^.:]{1,60}?)[.:]\s+(?P<body>\S.*)$")

MAX_DEPTH = 2          # split at "7" and "7.2"; "7.2.1" stays inside clause 7.2
MAX_STEP = 2           # tolerate one skipped number (7 -> 9), e.g. a deleted clause
MIN_HEADINGS = 3       # fewer accepted headings than this -> fallback splitting
TITLE_MAX_WORDS = 10

ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}


def roman_to_int(s: str) -> int | None:
    s = s.lower()
    if not s or any(ch not in ROMAN for ch in s):
        return None
    total = 0
    for i, ch in enumerate(s):
        value = ROMAN[ch]
        total += -value if i + 1 < len(s) and ROMAN[s[i + 1]] > value else value
    return total


@dataclass
class _Heading:
    line_start: int        # offset of the heading line in the full text
    body_start: int        # offset where the clause body starts
    number: str            # as written: "7.2", "IV", or ""
    levels: tuple[int, ...] | None   # (7, 2) for numbered headings, None for ALL CAPS
    title: str
    inline_body: str       # body text on the same line as the heading


# --- Step 1 + 2: heading detection --------------------------------------------
def is_successor(prev: tuple[int, ...] | None, cand: tuple[int, ...]) -> bool:
    """Is `cand` a plausible next heading number after `prev`?

    Examples with prev = (7, 2):  (7, 3) yes · (8,) yes · (8, 1) yes · (7, 2, 1) no
    (too deep) · (3,) no (going backwards = a list inside the clause).
    With prev = (7,): (7, 1) yes (first sub-clause) · (8,) yes · (12,) no.
    """
    if len(cand) > MAX_DEPTH or any(n == 0 for n in cand[1:]):
        return False
    if prev is None:
        # The first heading should look like the start of a contract: 1, 1.1, 2...
        return cand[0] <= 2
    # Descend one level: 7 -> 7.1
    if len(cand) == len(prev) + 1 and cand[:-1] == prev and cand[-1] == 1:
        return True
    # Increment at some level k, keeping everything above k the same: 7.2 -> 7.3, 7.2 -> 8, 7.2 -> 8.1
    for k in range(len(prev)):
        if (
            cand[:k] == prev[:k]
            and len(cand) > k
            and 1 <= cand[k] - prev[k] <= MAX_STEP
            and len(cand) <= k + 2
            and all(n == 1 for n in cand[k + 1:])
        ):
            return True
    return False


def _split_title(rest: str) -> tuple[str, str]:
    """Separate a heading title from body text on the same line.

    "Termination for Cause"                 -> ("Termination for Cause", "")
    "Fees. The Client shall pay INR 5,000"  -> ("Fees", "The Client shall pay INR 5,000")
    "This Agreement starts on 1 May 2026."  -> ("", "This Agreement starts on 1 May 2026.")
    """
    rest = rest.strip()
    words = rest.split()
    # A short line with no sentence inside it is a title on its own. But a line
    # of 5+ words ending in "." is a sentence ('"Services" means the software
    # services in Schedule A.'), not a title, even though it is short.
    is_sentence = rest.endswith(".") and len(words) > 4
    if len(words) <= TITLE_MAX_WORDS and not is_sentence and not re.search(r"[.:]\s+\S", rest):
        return rest.rstrip(".: "), ""
    m = INLINE_TITLE.match(rest)
    if m and len(m.group("title").split()) <= 8:
        return m.group("title").strip(), m.group("body").strip()
    return "", rest


def _parse_numbered(line: str) -> tuple[str, tuple[int, ...], str] | None:
    """Return (number_as_written, levels, rest) for a numbered-looking line."""
    m = NUMBERED.match(line)
    if not m:
        return None
    num, sep, rest, kw = m.group("num"), m.group("sep"), m.group("rest"), m.group("kw")

    if num[0].isdigit():
        levels = tuple(int(x) for x in num.split("."))
        # "30 days after..." (a wrapped sentence) has no separator and no keyword.
        # Accept a bare "7 Title" only for multi-level numbers ("7.2 Title").
        if not sep and not kw and len(levels) == 1:
            return None
    else:
        if not kw:
            return None  # Roman numerals only after ARTICLE/SECTION/CLAUSE ("I agree" is not clause I)
        value = roman_to_int(num)
        if value is None:
            return None
        levels = (value,)

    # Real headings start with a capital letter, quote or bracket; numbered list
    # items inside a clause often don't ("1. the Client shall ...").
    if not (rest[0].isupper() or rest[0] in "\"“(") and not kw:
        return None
    return num, levels, rest


def find_headings(text: str) -> list[_Heading]:
    headings: list[_Heading] = []
    prev_levels: tuple[int, ...] | None = None
    offset = 0
    for line in text.split("\n"):
        line_end = offset + len(line)
        stripped = line.strip()

        numbered = _parse_numbered(stripped) if stripped else None
        if numbered:
            number, levels, rest = numbered
            if is_successor(prev_levels, levels):
                title, inline_body = _split_title(rest)
                headings.append(_Heading(offset, line_end + 1, number, levels, title, inline_body))
                prev_levels = levels
        elif stripped and ALL_CAPS.match(stripped) and len(stripped.split()) <= 8 and sum(c.isalpha() for c in stripped) >= 4:
            headings.append(_Heading(offset, line_end + 1, "", None, stripped.title(), ""))

        offset = line_end + 1  # +1 for the "\n" removed by split
    return headings


# --- Step 3 + 4: build clauses -------------------------------------------------
def _join_pages(pages: list[PageText]) -> tuple[str, list[int], list[int]]:
    """Join page texts with blank lines; return (text, start_offsets, page_numbers)."""
    parts, starts, numbers, offset = [], [], [], 0
    for page in pages:
        if not page.text:
            continue
        starts.append(offset)
        numbers.append(page.page_number)
        parts.append(page.text)
        offset += len(page.text) + 2  # the "\n\n" separator
    return "\n\n".join(parts), starts, numbers


def split_into_clauses(
    doc_id: str,
    pages: list[PageText],
    max_chars: int = 2000,
    overlap_chars: int = 200,
) -> tuple[list[Clause], SplitMethod]:
    """Return (clauses, method). method is "clauses" or "fallback".

    max_chars ~ 2,000 characters is roughly 500 tokens, inside the 512-token
    input limit of small embedding models like bge-small. Phase 2 will measure
    length in real tokens with the embedding model's own tokenizer.
    """
    text, page_starts, page_numbers = _join_pages(pages)

    def page_at(offset: int) -> int:
        return page_numbers[max(0, bisect_right(page_starts, offset) - 1)]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=overlap_chars,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )

    headings = find_headings(text)
    raw: list[dict] = []  # sections before splitting long ones

    if len(headings) < MIN_HEADINGS:
        # Not a numbered contract (or a layout we can't read). Plain splitting
        # still works; it just has no clause numbers or headings.
        method: SplitMethod = "fallback"
        raw.append({"number": "", "heading": "", "start": 0, "end": len(text), "body": text})
    else:
        method = "clauses"
        # Text before the first heading: title, parties, recitals.
        if text[: headings[0].line_start].strip():
            raw.append({"number": "", "heading": "Preamble", "start": 0,
                        "end": headings[0].line_start, "body": text[: headings[0].line_start]})

        # Top-level titles, so "7.2 For Cause" can become "Termination › For Cause".
        top_titles: dict[int, str] = {}
        for i, h in enumerate(headings):
            end = headings[i + 1].line_start if i + 1 < len(headings) else len(text)
            body = "\n".join(x for x in (h.inline_body, text[h.body_start:end].strip()) if x)
            if h.levels is not None and len(h.levels) == 1 and h.title:
                top_titles[h.levels[0]] = h.title
            title = h.title
            if not body.strip():
                if h.levels is not None and len(title.split()) > 4:
                    # Safety net: a "title" this long with nothing under it is
                    # really the clause's only sentence. Keep it as the body.
                    body, title = title, ""
                else:
                    continue  # heading-only line ("7. TERMINATION"): its title lives on via top_titles
            heading = title
            if h.levels is not None and len(h.levels) > 1:
                parent = top_titles.get(h.levels[0])
                heading = f"{parent} › {title}" if parent and title else (title or parent or "")
            raw.append({"number": h.number, "heading": heading, "start": h.line_start, "end": end, "body": body})

    clauses: list[Clause] = []
    for section_no, section in enumerate(raw):
        body = section["body"].strip()
        if not body:
            continue
        pieces = splitter.split_text(body) if len(body) > max_chars else [body]
        cursor = section["start"]
        for part, piece in enumerate(pieces, start=1):
            if len(pieces) == 1:
                start, end = section["start"], section["end"]
            else:
                # Find where this piece sits in the full text, searching forward
                # from the previous piece so repeated wording maps to the right
                # place, and give each piece its own page range.
                found = text.find(piece[:60].strip(), cursor, section["end"])
                start = found if found >= 0 else cursor
                end = min(start + len(piece), section["end"])
                cursor = start + 1
            index = len(clauses)
            clauses.append(
                Clause(
                    doc_id=doc_id,
                    clause_id=f"{doc_id}:{index}",
                    index=index,
                    clause_number=section["number"],
                    heading=section["heading"],
                    # All parts of one clause share this id, so retrieval can fetch
                    # the whole clause when it finds one part (Phase 4).
                    section_id=f"{doc_id}:s{section_no}",
                    page_start=page_at(start),
                    page_end=page_at(max(start, end - 1)),
                    part=part,
                    parts=len(pieces),
                    text=piece.strip(),
                )
            )
    return clauses, method
