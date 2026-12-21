import pytest
import torch
from unittest.mock import MagicMock, patch

from src.generation.hallucination_filter import (
    HallucinationFilter,
    extract_citations,
    is_abstention,
    resolve_label_indices,
    split_sentences,
)


def test_extract_citations_deduplicates_in_order():
    sent = "Transformers use self-attention [1706.03762_c00001] and positional encoding [1706.03762_c00003] [1706.03762_c00001]."
    assert extract_citations(sent) == ["1706.03762_c00001", "1706.03762_c00003"]


def test_resolve_label_indices_handles_arbitrary_order():
    assert resolve_label_indices({0: "contradiction", 1: "entailment", 2: "neutral"}) == {
        "contradiction": 0,
        "entailment": 1,
        "neutral": 2,
    }
    assert resolve_label_indices({0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"}) == {
        "entailment": 0,
        "neutral": 1,
        "contradiction": 2,
    }


def test_resolve_label_indices_raises_without_entailment():
    with pytest.raises(ValueError, match="entailment"):
        resolve_label_indices({0: "foo", 1: "bar"})


def test_is_abstention():
    assert is_abstention("Insufficient context in the corpus to answer this question.") is True
    assert is_abstention("I'm sorry, but I couldn't find sufficient context.") is True
    assert is_abstention("RAG combines dense retrieval with generation [2005.11401_c00001].") is False


def test_split_sentences():
    text = "First claim [c1]. Second claim [c2]!"
    sents = split_sentences(text)
    assert len(sents) == 2


def test_verify_answer_skips_abstention_without_loading_model():
    filt = HallucinationFilter(model_name="dummy/nli")
    res = filt.verify_answer("Insufficient context in the corpus to answer this question.", [])
    assert res.skipped_reason == "abstention"
    assert res.hallucination_rate == 0.0
    assert filt.loaded is False


@patch("src.generation.hallucination_filter.AutoTokenizer")
@patch("src.generation.hallucination_filter.AutoModelForSequenceClassification")
def test_verify_answer_strips_contradicted_sentence(mock_model_cls, mock_tok_cls):
    mock_tok = MagicMock()
    mock_batch = MagicMock()
    mock_batch.to.return_value = {"input_ids": torch.tensor([[1, 2], [3, 4]])}
    mock_tok.return_value = mock_batch
    mock_tok_cls.from_pretrained.return_value = mock_tok

    mock_model = MagicMock()
    mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
    mock_model.to.return_value = mock_model
    # Row 0: strongly entailed; Row 1: strongly contradicted
    mock_out = MagicMock()
    mock_out.logits = torch.tensor([[-3.0, 5.0, -2.0], [5.0, -3.0, -2.0]])
    mock_model.return_value = mock_out
    mock_model_cls.from_pretrained.return_value = mock_model

    filt = HallucinationFilter(
        model_name="dummy/nli",
        entailment_threshold=0.5,
        strip_unsupported=True,
        batch_size=8,
    )
    sources = [
        {"chunk_id": "c1", "text": "Transformers rely on self-attention mechanisms."},
        {"chunk_id": "c2", "text": "RAG retrieves passages from a document index."},
    ]
    answer = "Transformers use self-attention [c1]. RAG never retrieves any passages [c2]."

    res = filt.verify_answer(answer, sources)
    assert res.total_sentences == 2
    assert res.flagged_count == 1
    assert res.hallucination_rate == pytest.approx(0.5)
    assert "self-attention [c1]." in res.filtered_answer
    assert "never retrieves" not in res.filtered_answer
    assert res.verifications[0].kept is True
    assert res.verifications[1].kept is False
    assert res.verifications[1].label == "contradiction"


@patch("src.generation.hallucination_filter.AutoTokenizer")
@patch("src.generation.hallucination_filter.AutoModelForSequenceClassification")
def test_verify_answer_flag_only_keeps_all_sentences(mock_model_cls, mock_tok_cls):
    mock_tok = MagicMock()
    mock_batch = MagicMock()
    mock_batch.to.return_value = {"input_ids": torch.tensor([[1, 2]])}
    mock_tok.return_value = mock_batch
    mock_tok_cls.from_pretrained.return_value = mock_tok

    mock_model = MagicMock()
    mock_model.config.id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}
    mock_model.to.return_value = mock_model
    mock_out = MagicMock()
    mock_out.logits = torch.tensor([[-3.0, 0.0, 4.0]])
    mock_model.return_value = mock_out
    mock_model_cls.from_pretrained.return_value = mock_model

    filt = HallucinationFilter(
        model_name="dummy/nli",
        entailment_threshold=0.5,
        strip_unsupported=False,
    )
    res = filt.verify_answer(
        "Unsupported claim [c1].",
        [{"chunk_id": "c1", "text": "Completely unrelated fact."}],
    )
    assert res.flagged_count == 1
    assert res.hallucination_rate == pytest.approx(1.0)
    assert "Unsupported claim [c1]." in res.filtered_answer
    assert res.verifications[0].kept is True


@patch("src.generation.hallucination_filter.AutoTokenizer")
def test_verify_answer_strict_raises_on_load_failure(mock_tok_cls):
    mock_tok_cls.from_pretrained.side_effect = OSError("missing model")
    filt = HallucinationFilter(model_name="missing/model", strict=True)
    with pytest.raises(RuntimeError, match="Failed to load NLI model"):
        filt.verify_answer("Some factual claim [c1].", [{"chunk_id": "c1", "text": "Context."}])
