"""Mask personal data before contract text goes to an external LLM (Phase 6).

WHY: the LLM is a third-party API. Contracts contain emails, phone numbers,
PAN, Aadhaar, bank details. Masking means the provider never receives them
(OWASP LLM02 "sensitive information disclosure"; India's DPDP Act).

HOW:
1. At upload, find every PII value in the whole document and give each unique
   value a stable placeholder: the first PAN is <PAN_1>, the second <PAN_2>...
   The map {placeholder: original} is stored with the document.
2. Before an LLM call: replace originals with placeholders (mask).
3. After the call: replace placeholders back (unmask) for display.
Stable placeholders keep the text readable for the model ("<PAN_1> shall pay"),
and the same value always gets the same placeholder across all calls.

Embeddings are computed locally (Phase 2), so they use the original text;
nothing leaves your machine for indexing.

LIMITATION: regexes catch structured identifiers, not names or addresses.
Names need an NER model (e.g. Microsoft Presidio + spaCy); that is the next
step if you need it. Phone/account patterns can also catch other long numbers
(false positives are safer than false negatives here).
"""
import re
from typing import Any

# Order matters: longer/more specific patterns first. GSTIN contains a PAN
# inside it, so GSTIN is masked before PAN; account numbers (found by a nearby
# keyword) before Aadhaar, which is also a 12-digit number.
PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("GSTIN", re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    # Only the number is captured (group 1), the keyword stays readable.
    ("ACCOUNT", re.compile(r"(?i)(?:a/c|account)\s*(?:no\.?|number|#)?\s*[:\-]?\s*(\d{9,18})\b")),
    ("AADHAAR", re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\d)")),
]


def build_pii_map(text: str) -> dict[str, str]:
    """Find PII in `text`; return {placeholder: original}, numbered per type."""
    mapping: dict[str, str] = {}
    seen: dict[str, str] = {}          # original -> placeholder
    counters: dict[str, int] = {}
    working = text
    for kind, pattern in PATTERNS:
        for m in pattern.finditer(working):
            value = m.group(1) if pattern.groups else m.group(0)
            value = value.strip()
            if not value or value in seen:
                continue
            counters[kind] = counters.get(kind, 0) + 1
            placeholder = f"<{kind}_{counters[kind]}>"
            seen[value] = placeholder
            mapping[placeholder] = value
        # Hide what this pattern found before the next pattern runs, so a PAN
        # inside a GSTIN is not detected twice.
        for value, placeholder in seen.items():
            working = working.replace(value, placeholder)
    return mapping


def mask(text: str, mapping: dict[str, str]) -> str:
    # Longest originals first, so "ABCDE1234F" inside a longer value can't be
    # replaced before the longer value is.
    for placeholder, original in sorted(mapping.items(), key=lambda kv: -len(kv[1])):
        text = text.replace(original, placeholder)
    return text


def unmask(text: str, mapping: dict[str, str]) -> str:
    for placeholder, original in mapping.items():
        text = text.replace(placeholder, original)
    return text


def unmask_obj(obj: Any, mapping: dict[str, str]) -> Any:
    """Unmask every string inside dicts/lists (e.g. a model_dump())."""
    if not mapping:
        return obj
    if isinstance(obj, str):
        return unmask(obj, mapping)
    if isinstance(obj, list):
        return [unmask_obj(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: unmask_obj(v, mapping) for k, v in obj.items()}
    return obj
