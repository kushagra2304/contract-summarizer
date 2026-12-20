"""Retrieval and classification metrics, implemented by hand (Phase 7, Day 26).

Written out instead of imported so every formula is visible and unit-tested
(tests/test_metrics.py). `ranked` is the list of retrieved ids, best first;
`relevant` is the set of correct ids for that question.
"""
import math


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Share of the top-k results that are relevant. "How much of what I retrieved is useful?" """
    top = ranked[:k]
    return sum(r in relevant for r in top) / k if k else 0.0


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Share of all relevant items found in the top k. "Did I find what was needed?" """
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def hit_rate_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """1 if at least one relevant item is in the top k, else 0."""
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant result (1st -> 1.0, 2nd -> 0.5, none -> 0). Averaged = MRR."""
    for i, r in enumerate(ranked, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain with binary relevance.

    DCG = sum over positions i of rel_i / log2(i + 1): a relevant hit at rank 1
    counts 1.0, at rank 3 only 0.5. Dividing by the best possible DCG (all
    relevant items at the top) gives a score from 0 to 1.
    """
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(ranked[:k], start=1) if r in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Precision, recall and F1 from counts of true/false positives and false negatives."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1
