import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from src.crag.bootstrap_data import parse_bootstrap_response
from src.crag.evaluator_model import CRAGEvaluator
from src.crag.fallback_logic import resolve_crag_decision
from src.crag.train_evaluator import load_crag_records, split_crag_records


def test_resolve_crag_decision_correct():
    d = resolve_crag_decision("Correct", retry_count=0, max_retries=1)
    assert d.action == "generate"
    assert d.next_retry_count == 0


def test_resolve_crag_decision_ambiguous_caps_retry():
    first = resolve_crag_decision("Ambiguous", retry_count=0, max_retries=1)
    assert first.action == "expand_to_parent"
    assert first.next_retry_count == 1

    second = resolve_crag_decision("Ambiguous", retry_count=first.next_retry_count, max_retries=1)
    assert second.action == "generate"
    assert second.next_retry_count == 1


def test_resolve_crag_decision_incorrect_broadens_then_abstains():
    first = resolve_crag_decision("Incorrect", retry_count=0, max_retries=1)
    assert first.action == "broaden_retrieval"
    assert first.next_retry_count == 1

    second = resolve_crag_decision("Incorrect", retry_count=first.next_retry_count, max_retries=1)
    assert second.action == "abstain"
    assert second.next_retry_count == 1


@patch("src.crag.evaluator_model.AutoTokenizer")
def test_crag_evaluator_strict_raises_when_missing(mock_tok_cls):
    mock_tok_cls.from_pretrained.side_effect = OSError("not found")
    with pytest.raises(FileNotFoundError, match="Failed to load CRAG model"):
        CRAGEvaluator(model_path="missing/crag_model", strict=True)


@patch("src.crag.evaluator_model.AutoTokenizer")
@patch("src.crag.evaluator_model.AutoModelForSequenceClassification")
def test_crag_evaluator_predict_with_scores_reads_config_id2label(mock_model_cls, mock_tok_cls):
    mock_model = MagicMock()
    mock_model.config.id2label = {0: "Incorrect", 1: "Correct", 2: "Ambiguous"}
    mock_model.to.return_value = mock_model
    mock_out = MagicMock()
    mock_out.logits = torch.tensor([[-2.0, 0.0, 4.0]])
    mock_model.return_value = mock_out
    mock_model_cls.from_pretrained.return_value = mock_model

    mock_tok = MagicMock()
    mock_inputs = MagicMock()
    mock_inputs.to.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
    mock_tok.return_value = mock_inputs
    mock_tok_cls.from_pretrained.return_value = mock_tok

    ev = CRAGEvaluator(model_path="dummy/path")
    res = ev.predict_with_scores("query", "chunk")
    assert res["label"] == "Ambiguous"
    assert set(res["scores"].keys()) == {"Incorrect", "Correct", "Ambiguous"}
    assert abs(sum(res["scores"].values()) - 1.0) < 1e-4


def test_parse_bootstrap_response():
    text = (
        "[Correct] What attention mechanism is used?\n"
        "[Ambiguous] How does scaling affect long sequences?\n"
        "[Incorrect] What optimizer was used for ResNet-50?\n"
    )
    parsed = parse_bootstrap_response(text)
    assert len(parsed) == 3
    assert [p[0] for p in parsed] == ["Correct", "Ambiguous", "Incorrect"]


def test_load_crag_records_empty_file_raises(tmp_path: Path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no training records"):
        load_crag_records(str(empty))


def test_split_crag_records_grouped_prevents_chunk_leakage():
    records = []
    for i in range(10):
        for label in ("Correct", "Ambiguous", "Incorrect"):
            records.append(
                {
                    "query": f"q_{i}_{label}",
                    "chunk_id": f"c_{i}",
                    "chunk_text": f"text_{i}",
                    "label": label,
                }
            )
    train, val = split_crag_records(records, val_size=0.3, seed=42)
    train_chunks = {r["chunk_id"] for r in train}
    val_chunks = {r["chunk_id"] for r in val}
    assert train_chunks.isdisjoint(val_chunks)
    assert len(train) + len(val) == len(records)
