"""Chain parsing, answer scoring, script detection and segment handling.

Pure functions, no model or network dependency, so they are unit testable.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

ZERO_WIDTH = dict.fromkeys([0x200B, 0x200C, 0x200D, 0xFEFF], None)
PUNCT = "\u0964\u0965?!.,:;\"'()[]{}-\u2013\u2014"

SEGMENT_RE = re.compile(r'\[\"\s*([a-zA-Z\-]+)\s*\"\](.*?)\[\"\s*end-section\s*\"\]', re.S)
ANSWER_RE = re.compile(r"ANSWER\s*:\s*(.+)")
THINK_CLOSE = "</think>"


def normalise_answer(text: Any) -> str:
    s = unicodedata.normalize("NFC", str(text)).translate(ZERO_WIDTH).strip()
    s = "".join(ch for ch in s if ch not in PUNCT).strip()
    return " ".join(s.lower().split())


def score_answer(gold: str, pred: str) -> tuple[int, int]:
    """Return (strict, lenient). Lenient allows containment in either direction."""
    g, p = normalise_answer(gold), normalise_answer(pred)
    if not p:
        return 0, 0
    strict = int(p == g)
    lenient = int(p == g or (len(g) > 1 and g in p) or (len(p) > 1 and p in g))
    return strict, lenient


def script_ratios(text: str, native_range: tuple[int, int]) -> tuple[float, float, float]:
    """Share of alphabetic characters that are Latin, the native script, or other."""
    latin = native = other = 0
    lo, hi = native_range
    for ch in text:
        if not ch.isalpha():
            continue
        code = ord(ch)
        if code < 128:
            latin += 1
        elif lo <= code <= hi:
            native += 1
        else:
            other += 1
    total = latin + native + other or 1
    return latin / total, native / total, other / total


def repetition_rate(text: str, n: int = 8) -> float:
    """Share of repeated n-grams. Catches the loop collapse strong steering causes."""
    words = text.split()
    if len(words) < n * 2:
        return 0.0
    grams = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def parse_generation(raw: str, native_range: tuple[int, int]) -> dict[str, Any]:
    """Split a raw generation into reasoning chain and final answer, with diagnostics."""
    closed = THINK_CLOSE in raw
    chain = raw.split(THINK_CLOSE)[0] if closed else raw
    tail = raw.split(THINK_CLOSE)[-1] if closed else ""
    match = ANSWER_RE.search(tail if closed else raw)
    pred = match.group(1).strip().split("\n")[0] if match else ""
    latin, native, other = script_ratios(chain, native_range)
    chain = chain.strip()
    return {
        "chain": chain,
        "pred": pred,
        "closed": closed,
        "has_answer": bool(pred),
        "latin_ratio": round(latin, 4),
        "native_ratio": round(native, 4),
        "other_ratio": round(other, 4),
        "english_internal": latin > 0.7,
        "repetition_rate": round(repetition_rate(chain), 4),
        "chain_chars": len(chain),
    }


def parse_segments(annotated: str, valid: set[str]) -> tuple[list[list[str]], list[str]]:
    """Extract ``[label] text [end-section]`` spans. Returns (segments, rejected_labels)."""
    segments: list[list[str]] = []
    rejected: list[str] = []
    for match in SEGMENT_RE.finditer(annotated):
        label = match.group(1).strip().lower()
        body = match.group(2).strip()
        if label in valid:
            if body:
                segments.append([label, body])
        else:
            rejected.append(label)
    return segments, rejected


def behaviour_fraction(segments: list[list[str]], behaviour: str) -> float:
    """Share of labelled characters carrying one behaviour."""
    total = sum(len(text) for _, text in segments) or 1
    return sum(len(text) for label, text in segments if label == behaviour) / total


def segment_coverage(segments: list[list[str]], chain: str) -> float:
    base = len(chain) or 1
    return min(1.0, sum(len(text) for _, text in segments) / base)


def char_label_map(segments: list[list[str]], chain: str) -> list[str | None]:
    """Per-character label array, used for annotator agreement."""
    out: list[str | None] = [None] * len(chain)
    cursor = 0
    for label, text in segments:
        idx = chain.find(text, cursor)
        if idx < 0:
            idx = chain.find(text[:40], cursor)
        if idx < 0:
            continue
        for k in range(idx, min(idx + len(text), len(out))):
            out[k] = label
        cursor = idx + len(text)
    return out
