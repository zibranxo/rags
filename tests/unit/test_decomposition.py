import pytest
from unittest.mock import MagicMock
from src.query_processing.decomposition import is_multi_hop, decompose_query
from src.generation.llm_client import LLMResponse

def test_is_multi_hop():
    # True cases
    assert is_multi_hop("What is the difference between A and B?") is True
    assert is_multi_hop("Compare method A with method B.") is True
    assert is_multi_hop("A vs B") is True
    assert is_multi_hop("Who is the CEO and when was the company founded?") is True
    assert is_multi_hop("What is X? How does it work?") is True
    
    # False cases
    assert is_multi_hop("What is the capital of France?") is False
    assert is_multi_hop("Explain how the system works.") is False
    # "and" alone shouldn't trigger unless followed by wh-word
    assert is_multi_hop("I like apples and bananas.") is False

def test_decompose_query_success():
    mock_llm = MagicMock()
    mock_llm.generate.return_value = LLMResponse(text="What is X?\nHow does X work?\n", provider="mock", model="mock")

    sub_queries = decompose_query("What is X and how does it work?", mock_llm)
    
    assert len(sub_queries) == 2
    assert sub_queries == ["What is X?", "How does X work?"]

def test_decompose_query_malformed():
    mock_llm = MagicMock()
    mock_llm.generate.return_value = LLMResponse(text="Just one question?", provider="mock", model="mock")

    sub_queries = decompose_query("What is X and how does it work?", mock_llm)
    
    # Should fallback to raw query
    assert sub_queries == ["What is X and how does it work?"]

def test_decompose_query_exception():
    mock_llm = MagicMock()
    mock_llm.generate.side_effect = Exception("API failure")

    sub_queries = decompose_query("What is X and how does it work?", mock_llm)
    
    # Should fallback to raw query
    assert sub_queries == ["What is X and how does it work?"]
