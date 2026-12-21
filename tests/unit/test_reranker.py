import pytest
from unittest.mock import patch, MagicMock
from src.retrieval.reranker import rerank

@patch("src.retrieval.reranker._get_model")
def test_rerank_empty(mock_get_model):
    assert rerank("query", []) == []
    mock_get_model.assert_not_called()

@patch("src.retrieval.reranker._get_model")
def test_rerank_success(mock_get_model):
    mock_model = MagicMock()
    # Assume 3 candidate hits
    # The model predicts scores for the pairs
    mock_model.predict.return_value = [0.1, 0.9, 0.5]
    mock_get_model.return_value = mock_model
    
    hits = [
        {'id': 'c1', 'text': 'text 1', 'score': 0.01}, # RRF score 0.01
        {'id': 'c2', 'text': 'text 2', 'score': 0.02}, # RRF score 0.02
        {'id': 'c3', 'text': 'text 3', 'score': 0.03}  # RRF score 0.03
    ]
    
    reranked = rerank("test query", hits, top_k=2)
    
    # c2 should be first (score 0.9)
    # c3 should be second (score 0.5)
    # length should be 2 because top_k=2
    assert len(reranked) == 2
    assert reranked[0]['id'] == 'c2'
    assert reranked[0]['score'] == 0.9
    assert reranked[0]['rrf_score'] == 0.02
    
    assert reranked[1]['id'] == 'c3'
    assert reranked[1]['score'] == 0.5
    assert reranked[1]['rrf_score'] == 0.03
