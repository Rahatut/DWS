"""Pull a place out of a model's reply. The parser is separate from the run so replies can be re-scored later.

Never score by "the gold place appears somewhere in the reply": step-by-step replies mention many places.

Rules that keep the score honest:
- a reply that names more than one place where one answer was asked for is ambiguous, not "right if the first matches";
- a direct (no reasoning) reply is the FIRST answer: anything a base model goes on to write after it is not part of it;
- a step-by-step reply is judged on its LAST answer line;
- text after a made-up next "Question:/Story:/Example" block, and <think> blocks, are not part of the answer;
- a reply cut off by the token budget is never rescued by "the last place mentioned so far".
Methods that are not a clean read of the requested format (marker_first, last_line, fallback_last) come back with
strict=False so the analysis can report accuracy with and without them.
"""
from __future__ import annotations

import re

_THINK = re.compile(r"<think>.*?</think>", flags=re.S | re.I)
_RUNON = re.compile(r"\n[ \t]*(?:question|story|example\s*\d*|reasoning)\s*:", flags=re.I)


def find_places(text: str, places: list[str]) -> list[tuple[int, str]]:
    hits = []
    for p in places:
        for m in re.finditer(r"(?<!\w)" + re.escape(p) + r"(?!\w)", text, flags=re.I):
            hits.append((m.start(), p))
    return sorted(hits)


def _distinct(hits: list[tuple[int, str]]) -> list[str]:
    seen: list[str] = []
    for _, p in hits:
        if p not in seen:
            seen.append(p)
    return seen


def _exact(s: str, places: list[str]) -> str | None:
    s = re.sub(r"^(the|a|an)\s+", "", s.strip().strip("\"'`.!,;:()[]{} ").lower())
    for p in places:
        if s == p.lower():
            return p
    return None


def clean(output: str, cot: bool = True) -> str:
    """Drop <think> blocks (an unclosed one removes the rest) and anything after an invented next block."""
    out = _THINK.sub("", output or "")
    out = re.sub(r"<think>.*", "", out, flags=re.S | re.I)
    m = _RUNON.search(out)
    if m:
        out = out[: m.start()]
    return out.strip()


def parse(output: str, places: list[str], fmt: str, letters: dict[str, str] | None = None,
          cot: bool = True, truncated: bool = False) -> tuple[str | None, str, bool]:
    """Returns (place in shown names or None, method, strict).
    strict is True when the reply followed the requested format; False for fallbacks.
    cot: the reply is allowed to reason first, so the last answer line counts; otherwise the first one does.
    truncated: the reply hit the token budget, so only an explicit answer marker may be read."""
    out = clean(output, cot)
    if not out:
        return None, ("truncated" if truncated else "empty"), False

    def pick(seq):
        return seq[-1] if cot else seq[0]

    if fmt == "json":
        found = re.findall(r'"answer"\s*:\s*"([^"]*)"', out)
        if found:
            p = _exact(pick(found), places)
            if p:
                return p, "json", True

    if fmt == "letter" and letters:
        # a label must stand alone: "Answer: B", "Answer: (B)", "Answer: B." but not "Answer: A man ..."
        m = re.findall(r"answer\s*:\s*\(?([A-Za-z])(?:\)|\.|,|;|:|[ \t]*$|[ \t]*\n)", out, flags=re.I | re.M)
        m = m or re.findall(r"^\W*\(?([A-Za-z])\)?\W*$", out)
        if m and pick(m).upper() in letters:
            return letters[pick(m).upper()], "letter", True

    parts = re.split(r"answer\s*:", out, flags=re.I)
    if len(parts) > 1:
        chosen = pick(parts[1:])
        first_line = chosen.strip().splitlines()[0] if chosen.strip() else ""
        p = _exact(first_line, places)
        if p:
            return p, "marker", fmt in ("marker", "letter")
        names = _distinct(find_places(chosen.split("\n\n")[0], places))
        if len(names) == 1:
            return names[0], "marker_first", False
        if len(names) > 1:
            return None, "ambiguous", False     # "attic or bin": no credit for hedging

    if truncated:
        return None, "truncated", False

    p = _exact(out, places)
    if p:
        return p, "exact", fmt in ("bare", "marker")

    lines = [l for l in out.splitlines() if l.strip()]
    hits = find_places(lines[-1] if cot else lines[0], places) if lines else []
    if hits:
        names = _distinct(hits)
        # a one-line reply that names exactly one place counts as following the sentence format
        strict = fmt == "sentence" and len(lines) == 1 and len(names) == 1
        if not cot and len(names) > 1:
            return None, "ambiguous", False
        return hits[-1][1], "last_line", strict

    hits = find_places(out, places)
    if hits and cot:
        return hits[-1][1], "fallback_last", False
    if hits:
        names = _distinct(hits)
        return (names[0], "fallback_first", False) if len(names) == 1 else (None, "ambiguous", False)
    return None, "none", False
