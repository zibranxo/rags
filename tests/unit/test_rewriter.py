import pytest
from unittest.mock import MagicMock
from src.query_processing.rewriter import rewrite_query
from src.generation.llm_client import LLMResponse

def test_rewrite_query_empty_history():
    mock_llm = MagicMock()
    
    query = "What is it?"
    rewritten = rewrite_query(query, [], mock_llm)
    
    # Should return raw query directly without LLM call
    assert rewritten == query
    mock_llm.generate.assert_not_called()

def test_rewrite_query_success():
    mock_llm = MagicMock()
    mock_llm.generate.return_value = LLMResponse(text="What is the concept of RAG?", provider="mock", model="mock")

    history = [{"role": "user", "content": "Tell me about RAG."}]
    query = "What is it?"
    
    rewritten = rewrite_query(query, history, mock_llm)
    assert rewritten == "What is the concept of RAG?"

def test_rewrite_query_refusal():
    mock_llm = MagicMock()
    mock_llm.generate.return_value = LLMResponse(text="I cannot rewrite that.", provider="mock", model="mock")

    history = [{"role": "user", "content": "Tell me about RAG."}]
    query = "What is it?"
    
    rewritten = rewrite_query(query, history, mock_llm)
    assert rewritten == query

def test_rewrite_query_exception():
    mock_llm = MagicMock()
    mock_llm.generate.side_effect = Exception("API Error")

    history = [{"role": "user", "content": "Tell me about RAG."}]
    query = "What is it?"
    
    rewritten = rewrite_query(query, history, mock_llm)
    assert rewritten == query
