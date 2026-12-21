"""
Exact evaluation metrics (Spec Section 13.3).

All retrieval metrics support optional `parent_to_children` mapping so
child-vs-parent granularity is handled consistently (Spec Section 18).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set

from src.generation.hallucination_filter import is_abstention


def normalize_ids(
    chunk_ids: Sequence[str],
    parent_to_children: Optional[Dict[str, List[str]]] = None,
) -> List[str]:
    """
    Optionally expand parent chunk IDs to their constituent child chunk IDs,
    preserving rank order and deduplicating.
    """
    if not parent_to_children:
        seen: Set[str] = set()
        out: List[str] = []
        for cid in chunk_ids:
            if cid not in seen:
                seen.add(cid)
                out.append(cid)
        return out

    seen = set()
    out = []
    for cid in chunk_ids:
        expanded = parent_to_children.get(cid, [cid])
        for child_id in expanded:
            if child_id not in seen:
                seen.add(child_id)
                out.append(child_id)
    return out


def recall_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Sequence[str],
    k: int = 10,
    parent_to_children: Optional[Dict[str, List[str]]] = None,
) -> float:
    """(# gold chunks in top-k) / (# gold chunks)."""
    gold_set = set(gold_ids)
    if not gold_set:
        return 0.0
    top_k = set(normalize_ids(retrieved_ids, parent_to_children)[:k])
    return len(top_k & gold_set) / len(gold_set)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    gold_ids: Sequence[str],
    parent_to_children: Optional[Dict[str, List[str]]] = None,
) -> float:
    """1/rank of first retrieved gold chunk (1-indexed), 0.0 if none."""
    gold_set = set(gold_ids)
    if not gold_set:
        return 0.0
    norm = normalize_ids(retrieved_ids, parent_to_children)
    for idx, cid in enumerate(norm, start=1):
        if cid in gold_set:
            return 1.0 / idx
    return 0.0


def mrr(
    queries_retrieved: Sequence[Sequence[str]],
    queries_gold: Sequence[Sequence[str]],
    parent_to_children: Optional[Dict[str, List[str]]] = None,
) -> float:
    """Mean Reciprocal Rank across queries."""
    if not queries_retrieved:
        return 0.0
    total = sum(
        reciprocal_rank(ret, gold, parent_to_children=parent_to_children)
        for ret, gold in zip(queries_retrieved, queries_gold)
    )
    return total / len(queries_retrieved)


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Sequence[str],
    k: int = 10,
    parent_to_children: Optional[Dict[str, List[str]]] = None,
) -> float:
    """Binary-relevance nDCG@k."""
    gold_set = set(gold_ids)
    if not gold_set:
        return 0.0
    top_k = normalize_ids(retrieved_ids, parent_to_children)[:k]

    dcg = 0.0
    for rank, cid in enumerate(top_k, start=1):
        if cid in gold_set:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def hallucination_rate(sentence_flagged_rates: Sequence[float]) -> float:
    """Average sentence-level NLI failure rate across evaluated answers."""
    if not sentence_flagged_rates:
        return 0.0
    return sum(sentence_flagged_rates) / len(sentence_flagged_rates)


def unanswerable_trap_rate(records: Iterable[Dict]) -> Dict:
    """
    On deliberately unanswerable gold questions (`answerable=False`):
      - abstained: system explicitly abstained (or confidence_flag == 'red'/'insufficient_context')
      - fabricated: system answered as if sufficient context existed
    trap_rate = abstained / total_unanswerable (higher is better; also reports fabricated_rate).
    """
    total = 0
    abstained = 0
    for rec in records:
        if rec.get("answerable", True):
            continue
        total += 1
        flag = str(rec.get("confidence_flag", "")).lower()
        answer = str(rec.get("answer", ""))
        if flag in {"red", "insufficient_context"} or is_abstention(answer):
            abstained += 1

    if total == 0:
        return {
            "total_unanswerable": 0,
            "abstained": 0,
            "fabricated": 0,
            "abstention_rate": None,
            "status": "not_yet_measured",
        }

    return {
        "total_unanswerable": total,
        "abstained": abstained,
        "fabricated": total - abstained,
        "abstention_rate": round(abstained / total, 4),
    }


def latency_percentiles(latencies_sec: Sequence[float]) -> Dict[str, Optional[float]]:
    """Compute exact p50 and p95 latency in seconds using linear interpolation."""
    if not latencies_sec:
        return {"p50": None, "p95": None}

    sorted_vals = sorted(float(x) for x in latencies_sec)

    def _pct(p: float) -> float:
        if len(sorted_vals) == 1:
            return sorted_vals[0]
        pos = p * (len(sorted_vals) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return sorted_vals[lo]
        frac = pos - lo
        return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac

    return {
        "p50": round(_pct(0.50), 4),
        "p95": round(_pct(0.95), 4),
    }
