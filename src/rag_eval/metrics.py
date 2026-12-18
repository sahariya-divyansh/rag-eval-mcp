"""Scoring answers and retrieval.

Answer metrics (SQuAD-style normalisation: lowercase, punctuation and articles removed):
    exact_match   the whole answer equals a reference answer
    token_f1      word overlap with the best reference (partial credit)
    contains      a reference answer appears inside the answer. This is the main
                  correctness signal here, because good RAG answers are full
                  sentences ("Employees receive 24 days of paid leave [1]"),
                  which never exactly match "24 days".

Retrieval metrics, using the labelled source document:
    a retrieved chunk is relevant if it comes from the source document and
    contains a reference answer
    hit@k         at least one relevant chunk in the top k
    reciprocal rank   1 / rank of the first relevant chunk (MRR when averaged)
"""

import re
import string
from collections import Counter

_PUNCT = re.compile(f"[{re.escape(string.punctuation)}°€£]")
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\[\d+\]", " ", text)   # citation markers are not part of the answer
    text = _PUNCT.sub(" ", text)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, answers: list[str]) -> float:
    p = normalize(prediction)
    return float(any(p == normalize(a) for a in answers))


def token_f1(prediction: str, answers: list[str]) -> float:
    p_tokens = normalize(prediction).split()
    best = 0.0
    for a in answers:
        a_tokens = normalize(a).split()
        common = sum((Counter(p_tokens) & Counter(a_tokens)).values())
        if common == 0:
            continue
        precision, recall = common / len(p_tokens), common / len(a_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def _contains_phrase(haystack: str, needle: str) -> bool:
    """Whole-word phrase match on normalised text, so "5" doesn't match "15"."""
    h, n = f" {normalize(haystack)} ", f" {normalize(needle)} "
    return n.strip() != "" and n in h


def contains(prediction: str, answers: list[str], match: str = "any") -> float:
    if not answers:
        return 0.0
    found = [_contains_phrase(prediction, a) for a in answers]
    return float(all(found) if match == "all" else any(found))


def is_relevant(chunk_text: str, chunk_source: str, answers: list[str], source: str | None) -> bool:
    if not answers:
        return False
    if source and not chunk_source.replace("\\", "/").endswith(source):
        return False
    return any(_contains_phrase(chunk_text, a) for a in answers)


def reciprocal_rank(relevance: list[bool]) -> float:
    for i, rel in enumerate(relevance, 1):
        if rel:
            return 1.0 / i
    return 0.0


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0
