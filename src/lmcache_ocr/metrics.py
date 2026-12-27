"""OCR accuracy metrics (CER, Word F1, Key-Field Exact Match) and serving cost math."""

from __future__ import annotations

import re


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def char_error_rate(pred: str, ref: str) -> float:
    p = normalize_text(pred)
    r = normalize_text(ref)
    if not r:
        return 0.0 if not p else 1.0
    return levenshtein(p, r) / len(r)


def word_f1(pred: str, ref: str) -> float:
    p_toks = normalize_text(pred).split()
    r_toks = normalize_text(ref).split()
    if not p_toks and not r_toks:
        return 1.0
    if not p_toks or not r_toks:
        return 0.0
    r_counts: dict[str, int] = {}
    for w in r_toks:
        r_counts[w] = r_counts.get(w, 0) + 1
    overlap = 0
    for w in p_toks:
        if r_counts.get(w, 0) > 0:
            overlap += 1
            r_counts[w] -= 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def key_field_recall(pred: str, key_fields: dict[str, str]) -> float:
    """Fraction of labeled fields with one unambiguous, complete value."""
    if not key_fields:
        return 1.0
    references = ("invoice", "invoice number", "master services agreement",
                  "incident postmortem", "reporting quarter", "ref", "doc ref")
    aliases = {
        "doc_ref": references, "ref": references,
        "account": ("account", "customer", "affected customer", "business unit"),
        "total": ("total", "total due", "total due usd", "total usd"),
        "sla": ("sla", "uptime sla commitment"),
        "margin": ("margin", "gross margin"),
        "duration": ("duration", "total duration minutes"),
    }
    text = "\n".join(normalize_text(line) for line in pred.replace("*", "").replace("`", "").splitlines())
    hits = 0
    for key, value in key_fields.items():
        names = aliases.get(key, (key.replace("_", " "),))
        labels = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
        label = rf"(?<![\w-])(?:{labels})"
        starts = list(re.finditer(label + r"(?:\s*[:|=]\s*|\s+)", text))
        if key == "account":
            # Ignore prose such as "all customer payloads".
            starts = [m for m in starts if re.search(r"[:|=]", m.group())
                      or not text[:m.start()].split("\n")[-1].strip()]
        target = normalize_text(value)
        boundary = r"(?![\w%/-]|[.,]\d)"
        if key == "account":
            # Business units can have a parenthesized region. A further
            # company name token is part of the value, not a match.
            boundary = r"(?=$|\n| *(?:[|(]|(?:region|tax|total|customer|account)\s*[:=]))"
        if target and starts and all(
            re.match(re.escape(target) + boundary, text[m.end():])
            for m in starts
        ):
            hits += 1
    return hits / len(key_fields)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(len(s) * p))
    return s[idx]
