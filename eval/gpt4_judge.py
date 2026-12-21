"""
Blind, order-randomized pairwise LLM judge (Spec Section 13.3 & Section 18).

Default provider/model: OpenRouter `openai/gpt-4o`.
Unblinds only after collecting verdicts to avoid positional bias.
"""

from __future__ import annotations

import json
import random
from typing import Dict, List, Optional

from src.generation.llm_client import LLMClient
from src.utils.logger import setup_logger

logger = setup_logger("rags.eval.judge")

JUDGE_SYSTEM_PROMPT = """You are an impartial evaluator comparing two RAG system answers to the same question.
Judge strictly on factual accuracy, completeness relative to the reference answer, clarity, and absence of hallucination.
Do NOT favor longer answers just for length.

Respond strictly as JSON with no extra text:
{"winner": "A" | "B" | "tie", "reasoning": "<one concise sentence>"}"""

JUDGE_USER_TEMPLATE = """Question: {question}

Reference answer: {gold_answer}

Answer A:
{answer_a}

Answer B:
{answer_b}

Which answer is better?"""


def _parse_verdict(text: str) -> Dict[str, str]:
    raw = (text or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Malformed judge JSON: {raw[:120]}")
    data = json.loads(raw[start : end + 1])
    winner = str(data.get("winner", "")).strip()
    if winner not in {"A", "B", "tie", "TIE"}:
        raise ValueError(f"Invalid winner '{winner}' in judge output")
    return {
        "winner": "tie" if winner.lower() == "tie" else winner,
        "reasoning": str(data.get("reasoning", "")).strip(),
    }


def unblind_winner(blind_winner: str, swapped: bool) -> str:
    """
    Convert blind verdict ('A'|'B'|'tie') back to ('baseline'|'candidate'|'tie').
    If swapped=False: A=baseline, B=candidate.
    If swapped=True:  A=candidate, B=baseline.
    """
    if blind_winner == "tie":
        return "tie"
    if not swapped:
        return "baseline" if blind_winner == "A" else "candidate"
    return "candidate" if blind_winner == "A" else "baseline"


def run_pairwise_judge(
    items: List[Dict],
    baseline_name: str = "naive",
    candidate_name: str = "full",
    provider: str = "openrouter",
    model: Optional[str] = "openai/gpt-4o",
    seed: int = 42,
    llm_client: Optional[LLMClient] = None,
) -> Dict:
    """
    Run blinded pairwise judging over `items`.

    Each item must contain: `qid`, `question`, `gold_answer`,
    `baseline_answer`, `candidate_answer`.
    """
    rng = random.Random(seed)
    llm = llm_client or LLMClient(provider=provider, model=model)
    verdicts: List[Dict] = []

    counts = {"candidate": 0, "baseline": 0, "tie": 0, "error": 0}

    for item in items:
        swapped = bool(rng.getrandbits(1))
        if swapped:
            ans_a = item["candidate_answer"]
            ans_b = item["baseline_answer"]
        else:
            ans_a = item["baseline_answer"]
            ans_b = item["candidate_answer"]

        prompt = JUDGE_USER_TEMPLATE.format(
            question=item["question"],
            gold_answer=item.get("gold_answer", ""),
            answer_a=ans_a,
            answer_b=ans_b,
        )

        parsed = None
        last_err = None
        for _attempt in range(2):
            try:
                resp = llm.generate(JUDGE_SYSTEM_PROMPT, prompt, temperature=0.0, max_tokens=200)
                parsed = _parse_verdict(resp.text)
                break
            except Exception as e:
                last_err = str(e)

        if parsed is None:
            counts["error"] += 1
            verdicts.append(
                {
                    "qid": item["qid"],
                    "swapped": swapped,
                    "blind_winner": None,
                    "winner": "error",
                    "reasoning": last_err,
                }
            )
            continue

        actual = unblind_winner(parsed["winner"], swapped=swapped)
        counts[actual] += 1
        verdicts.append(
            {
                "qid": item["qid"],
                "swapped": swapped,
                "blind_winner": parsed["winner"],
                "winner": actual,
                "reasoning": parsed["reasoning"],
            }
        )

    decided = counts["candidate"] + counts["baseline"] + counts["tie"]
    win_rate = (counts["candidate"] / decided) if decided > 0 else None
    delta = ((counts["candidate"] - counts["baseline"]) / decided) if decided > 0 else None

    return {
        "judge_provider": llm.provider,
        "judge_model": llm._default_model(),
        "baseline": baseline_name,
        "candidate": candidate_name,
        "seed": seed,
        "total": len(items),
        "counts": counts,
        "win_rate": round(win_rate, 4) if win_rate is not None else None,
        "win_rate_delta": round(delta, 4) if delta is not None else None,
        "verdicts": verdicts,
    }
