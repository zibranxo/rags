import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from eval.ablation_runner import load_variant_config, run_ablation
from eval.gold_set_generation import compute_type_counts, create_disjoint_crag_split
from eval.gpt4_judge import run_pairwise_judge, unblind_winner
from eval.metrics import (
    hallucination_rate,
    latency_percentiles,
    mrr,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    unanswerable_trap_rate,
)
from src.generation.generator import QueryResponse
from src.generation.llm_client import LLMResponse


def test_recall_mrr_ndcg_hand_calculated():
    retrieved = ["x", "g1", "y", "g2"]
    gold = ["g1", "g2"]

    assert recall_at_k(retrieved, gold, k=2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, gold, k=4) == pytest.approx(1.0)
    assert reciprocal_rank(retrieved, gold) == pytest.approx(0.5)
    assert mrr([retrieved, ["a", "b"]], [gold, gold]) == pytest.approx(0.25)

    dcg = 1.0 / math.log2(2 + 1) + 1.0 / math.log2(4 + 1)
    idcg = 1.0 / math.log2(1 + 1) + 1.0 / math.log2(2 + 1)
    assert ndcg_at_k(retrieved, gold, k=10) == pytest.approx(dcg / idcg)


def test_parent_to_children_granularity_normalization():
    p2c = {"p1": ["c1", "c2"]}
    assert recall_at_k(["p1", "c3"], ["c1", "c2"], k=2, parent_to_children=p2c) == pytest.approx(1.0)


def test_hallucination_and_trap_rate_and_latency():
    assert hallucination_rate([0.0, 0.5, 1.0]) == pytest.approx(0.5)

    recs = [
        {"answerable": True, "answer": "Answer [c1].", "confidence_flag": "sufficient"},
        {"answerable": False, "answer": "Insufficient context in the corpus.", "confidence_flag": "insufficient_context"},
        {"answerable": False, "answer": "Made up fact [c1].", "confidence_flag": "sufficient"},
    ]
    trap = unanswerable_trap_rate(recs)
    assert trap["total_unanswerable"] == 2
    assert trap["abstained"] == 1
    assert trap["fabricated"] == 1
    assert trap["abstention_rate"] == pytest.approx(0.5)

    lat = latency_percentiles([1.0, 2.0, 3.0, 4.0, 5.0])
    assert lat["p50"] == pytest.approx(3.0)
    assert lat["p95"] == pytest.approx(4.8)


def test_variant_configs_enforce_query_rewrite_false():
    for name in ("naive", "partial", "full"):
        cfg = load_variant_config(name)
        assert cfg["flags"]["use_query_rewrite"] is False


def test_unblind_winner_and_pairwise_judge():
    assert unblind_winner("A", swapped=False) == "baseline"
    assert unblind_winner("B", swapped=False) == "candidate"
    assert unblind_winner("A", swapped=True) == "candidate"
    assert unblind_winner("B", swapped=True) == "baseline"
    assert unblind_winner("tie", swapped=True) == "tie"

    mock_llm = MagicMock()
    mock_llm.provider = "mock"
    mock_llm._default_model.return_value = "mock-judge"
    mock_llm.generate.return_value = LLMResponse(
        text='{"winner": "A", "reasoning": "More accurate."}',
        provider="mock",
        model="mock-judge",
    )
    items = [
        {
            "qid": "q1",
            "question": "What is attention?",
            "gold_answer": "Weighted sum of values.",
            "baseline_answer": "Base ans.",
            "candidate_answer": "Cand ans.",
        }
    ]
    res = run_pairwise_judge(items, seed=0, llm_client=mock_llm)
    assert res["total"] == 1
    assert res["counts"]["error"] == 0
    assert res["win_rate"] in (0.0, 1.0)


def test_gold_set_type_counts_and_disjoint_split(tmp_path: Path):
    counts = compute_type_counts(250)
    assert sum(counts.values()) == 250
    assert counts["single_hop"] == 100
    assert counts["multi_hop"] == 75

    gold = tmp_path / "gold.jsonl"
    gold.write_text(
        "\n".join(json.dumps({"qid": f"q{i:03d}"}) for i in range(20)) + "\n",
        encoding="utf-8",
    )
    split = create_disjoint_crag_split(str(gold), crag_fraction=0.25, out_dir=str(tmp_path))
    assert len(split["crag_train_ids"]) == 5
    assert len(split["eval_ids"]) == 15
    assert set(split["crag_train_ids"]).isdisjoint(set(split["eval_ids"]))


def test_ablation_runner_writes_complete_artifacts(tmp_path: Path):
    gold = tmp_path / "gold.jsonl"
    gold.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "qid": "q001",
                        "type": "single_hop",
                        "question": "What is attention?",
                        "gold_answer": "Self-attention.",
                        "gold_chunk_ids": ["c1"],
                        "answerable": True,
                    }
                ),
                json.dumps(
                    {
                        "qid": "q002",
                        "type": "unanswerable",
                        "question": "What is the authors favorite food?",
                        "gold_answer": "",
                        "gold_chunk_ids": [],
                        "answerable": False,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    def factory(flags):
        pipe = MagicMock()
        if flags.get("use_crag"):
            pipe.crag_evaluator = MagicMock(loaded=True)
        pipe.query.side_effect = lambda q, history=None: QueryResponse(
            answer="Insufficient context." if "food" in q else "Self-attention [c1].",
            sources=[{"chunk_id": "c1", "text": "Self-attention", "paper_id": "p1", "page_num": 1}],
            confidence_flag="insufficient_context" if "food" in q else "sufficient",
        )
        return pipe

    run_dir = run_ablation(
        gold_set_path=str(gold),
        variants=["naive", "partial"],
        out_dir=str(tmp_path / "run"),
        skip_judge=True,
        skip_nli=True,
        pipeline_factory=factory,
    )
    assert (run_dir / "config_snapshot.json").exists()
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "ablation_report.md").exists()
    assert (run_dir / "predictions_naive.jsonl").exists()
    assert (run_dir / "predictions_partial.jsonl").exists()

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["variants"]["naive"]["recall_at_10"] == pytest.approx(1.0)
    assert summary["variants"]["naive"]["hallucination_rate"] == "not_yet_measured"
    assert summary["variants"]["partial"]["relevance_win_rate_vs_naive"] == "not_yet_measured"
