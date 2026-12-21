import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from src.retrieval.compression import compress_chunks

@patch("src.retrieval.compression.embed_texts")
def test_compress_chunks_empty(mock_embed):
    assert compress_chunks("query", []) == []

@patch("src.retrieval.compression.embed_texts")
def test_compress_chunks_success(mock_embed):
    # Mock embeddings to simulate cosine similarity matching
    # Query embedding
    query_emb = np.array([1.0, 0.0])
    
    # We will return the query emb first (for the query),
    # then embeddings for the sentences.
    # We have 3 sentences in the hit:
    # S1 matches query perfectly (sim=1.0)
    # S2 doesn't match at all (sim=0.0)
    # S3 matches somewhat (sim=0.6)
    
    def side_effect(texts, **kwargs):
        if len(texts) == 1 and texts[0] == "test query":
            return [query_emb]
        else:
            return [
                np.array([1.0, 0.0]), # S1
                np.array([0.0, 1.0]), # S2
                np.array([0.6, 0.8])  # S3 (cos sim 0.6)
            ]
            
    mock_embed.side_effect = side_effect
    
    hits = [{
        'id': 'c1',
        'text': 'This is sentence one. This is sentence two. This is sentence three.'
    }]
    
    # With threshold 0.5, S1 (1.0) and S3 (0.6) should be kept. S2 (0.0) removed.
    compressed = compress_chunks("test query", hits, threshold=0.5, min_sentences=1)
    
    assert len(compressed) == 1
    new_text = compressed[0]['text']
    assert "This is sentence one." in new_text
    assert "This is sentence two." not in new_text
    assert "This is sentence three." in new_text

@patch("src.retrieval.compression.embed_texts")
def test_compress_chunks_min_sentences(mock_embed):
    query_emb = np.array([1.0, 0.0])
    
    def side_effect(texts, **kwargs):
        if len(texts) == 1 and texts[0] == "query":
            return [query_emb]
        else:
            # Both sentences fail threshold of 0.9
            return [
                np.array([0.5, 0.5]),
                np.array([0.1, 0.9])
            ]
            
    mock_embed.side_effect = side_effect
    
    hits = [{
        'id': 'c1',
        'text': 'Sentence A. Sentence B.'
    }]
    
    # With threshold 0.9, none qualify, but min_sentences=1 ensures top 1 is kept
    # S1 has sim=0.5, S2 has sim=0.1 -> S1 should be kept
    compressed = compress_chunks("query", hits, threshold=0.9, min_sentences=1)
    
    assert len(compressed) == 1
    assert "Sentence A." in compressed[0]['text']
    assert "Sentence B." not in compressed[0]['text']
