"""Deterministic personal-dictionary correction.

STT mangles names and jargon ("low lab" for "Lolaab", "cooper netties" for "Kubernetes").
Small LLMs are unreliable at fixing that, so we do it here with fuzzy matching
over 1-3 word windows, before the text goes to the cleanup model.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

_WORD = re.compile(r"[A-Za-z0-9']+")
_VOWELS = re.compile(r"[aeiouy]")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _skeleton(s: str) -> str:
    n = _norm(s)
    return n[:1] + _VOWELS.sub("", n[1:])


def _score(cand: str, word: str) -> float:
    a, b = _norm(cand), _norm(word)
    if not a or not b or a[0] != b[0]:
        return 0.0
    if abs(len(a) - len(b)) > max(2, len(b) // 2):
        return 0.0
    full = SequenceMatcher(None, a, b).ratio()
    skel = SequenceMatcher(None, _skeleton(cand), _skeleton(word)).ratio()
    return max(full, skel)


def apply_dictionary(text: str, words: list[str], threshold: float = 0.72) -> str:
    words = [w for w in words if len(_norm(w)) >= 4]
    if not text or not words:
        return text
    tokens = list(_WORD.finditer(text))
    if not tokens:
        return text
    lowers = {_norm(w): w for w in words}
    replacements: list[tuple[int, int, str]] = []
    i = 0
    while i < len(tokens):
        best: tuple[float, int, str] | None = None  # (score, span_len, word)
        for span in (1, 2, 3):
            if i + span > len(tokens):
                break
            start, end = tokens[i].start(), tokens[i + span - 1].end()
            cand = text[start:end]
            if "\n" in cand:
                break
            n = _norm(cand)
            if n in lowers:  # exact (case-insensitive) hit: just fix the casing
                best = (2.0, span, lowers[n])
                break
            for w in words:
                s = _score(cand, w)
                # multi-word spans must match more convincingly
                need = threshold if span == 1 else threshold + 0.08
                if s >= need and (best is None or s > best[0]):
                    best = (s, span, w)
        if best:
            _, span, w = best
            start, end = tokens[i].start(), tokens[i + span - 1].end()
            if text[start:end] != w:
                replacements.append((start, end, w))
            i += span
        else:
            i += 1
    for start, end, w in reversed(replacements):
        text = text[:start] + w + text[end:]
    return text
