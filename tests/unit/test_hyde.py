import pytest
from unittest.mock import MagicMock
from src.query_processing.hyde import generate_hyde_passage
from src.generation.llm_client import LLMResponse

def test_generate_hyde_passage_success():
    mock_llm = MagicMock()
    mock_llm.generate.return_value = LLMResponse(text="This is a hypothetical passage about X.", provider="mock", model="mock")

    passage = generate_hyde_passage("Tell me about X", mock_llm)
    assert passage == "This is a hypothetical passage about X."

def test_generate_hyde_passage_refusal():
    mock_llm = MagicMock()
    mock_llm.generate.return_value = LLMResponse(text="I am sorry, I cannot fulfill this request.", provider="mock", model="mock")

    passage = generate_hyde_passage("Tell me about X", mock_llm)
    assert passage == ""

def test_generate_hyde_passage_empty():
    mock_llm = MagicMock()
    mock_llm.generate.return_value = LLMResponse(text="", provider="mock", model="mock")

    passage = generate_hyde_passage("Tell me about X", mock_llm)
    assert passage == ""

def test_generate_hyde_passage_exception():
    mock_llm = MagicMock()
    mock_llm.generate.side_effect = Exception("API failure")

    passage = generate_hyde_passage("Tell me about X", mock_llm)
    assert passage == ""
