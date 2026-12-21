"""
CRAG fallback decision logic (Spec Section 10).

Enforces a hard retry cap (default max_retries=1) to prevent unbounded latency
loops when retrieval quality is Ambiguous or Incorrect.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CRAGDecision:
    action: str  # "generate" | "expand_to_parent" | "broaden_retrieval" | "abstain"
    next_retry_count: int
    reason: str


def resolve_crag_decision(
    label: str,
    retry_count: int,
    max_retries: int = 1,
) -> CRAGDecision:
    """
    Map a CRAG evaluator label and current retry count to the next pipeline action.

    - Correct -> generate
    - Ambiguous -> expand_to_parent (if retries remain), else generate with current context
    - Incorrect -> broaden_retrieval (if retries remain), else abstain
    """
    normalized = (label or "").strip().capitalize()

    if normalized == "Correct":
        return CRAGDecision(
            action="generate",
            next_retry_count=retry_count,
            reason="Top chunk graded Correct.",
        )

    if normalized == "Ambiguous":
        if retry_count < max_retries:
            return CRAGDecision(
                action="expand_to_parent",
                next_retry_count=retry_count + 1,
                reason="Top chunk graded Ambiguous; expanding to parent chunk.",
            )
        return CRAGDecision(
            action="generate",
            next_retry_count=retry_count,
            reason="Ambiguous after reaching max_retries; generating with best available context.",
        )

    if normalized == "Incorrect":
        if retry_count < max_retries:
            return CRAGDecision(
                action="broaden_retrieval",
                next_retry_count=retry_count + 1,
                reason="Top chunk graded Incorrect; broadening retrieval once.",
            )
        return CRAGDecision(
            action="abstain",
            next_retry_count=retry_count,
            reason="Still Incorrect after max_retries; abstaining.",
        )

    # Unknown label fails safe to generate without retrying
    return CRAGDecision(
        action="generate",
        next_retry_count=retry_count,
        reason=f"Unrecognized CRAG label '{label}'; proceeding without retry.",
    )
