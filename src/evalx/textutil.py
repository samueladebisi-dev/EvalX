"""Small, dependency-free text utilities used by several evaluators."""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
INJECTION_PATTERN = re.compile(
    r"(ignore (?:all |any )?(?:previous|prior|above) instructions|system prompt|you are now|developer mode)",
    re.I,
)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")

STOPWORDS = frozenset(
    (
        "a an the and or but if of to in on at by for with from as is are was were be been being it its "
        "this that these those i you he she we they them his her our your their my me us do does did so "
        "not no yes can could would should will shall may might must have has had than then there here "
        "what which who whom when where why how all any each few more most other some such only own same "
        "too very just also into about over under again further once"
    ).split()
)


def normalize(text: str) -> str:
    return " ".join(_TOKEN.findall(text.lower()))


def tokens(text: str, drop_stopwords: bool = False) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    return [t for t in toks if t not in STOPWORDS] if drop_stopwords else toks


def sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT.split(text.strip())]
    return [p for p in parts if p]


def lcs_length(a: list[str], b: list[str]) -> int:
    """Longest common subsequence length, O(len(a) * len(b)) time, O(len(b)) memory."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def f1(pred: list[str], ref: list[str]) -> tuple[float, float, float]:
    common = Counter(pred) & Counter(ref)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0, 0.0, 0.0
    p, r = overlap / len(pred), overlap / len(ref)
    return p, r, 2 * p * r / (p + r)


def char_ngrams(text: str, n: int = 3) -> Counter[str]:
    t = f" {normalize(text)} "
    return Counter(t[i : i + n] for i in range(max(0, len(t) - n + 1)))


def cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0
