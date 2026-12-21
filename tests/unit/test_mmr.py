import pytest
import numpy as np
from src.retrieval.mmr import cosine_similarity, apply_mmr

def test_cosine_similarity():
    v1 = np.array([1.0, 0.0])
    v2 = np.array([0.0, 1.0])
    v3 = np.array([2.0, 0.0])
    
    assert cosine_similarity(v1, v2) == 0.0
    assert cosine_similarity(v1, v3) == 1.0
    assert cosine_similarity(v1, np.array([0.0, 0.0])) == 0.0

def test_apply_mmr_empty_or_small():
    assert apply_mmr([]) == []
    
    hits = [{'score': 0.9}]
    assert apply_mmr(hits, top_k=5) == hits
    
    hits2 = [{'score': 0.8}, {'score': 0.9}]
    # Should sort by score descending
    res = apply_mmr(hits2, top_k=5)
    assert res[0]['score'] == 0.9
    assert res[1]['score'] == 0.8

def test_apply_mmr_diversity():
    # Setup hits with embeddings
    # h1 and h2 are identical in embedding (highly redundant)
    # h3 is orthogonal (diverse)
    hits = [
        {'id': 'h1', 'score': 0.9, 'embedding': [1.0, 0.0]},
        {'id': 'h2', 'score': 0.85, 'embedding': [1.0, 0.0]},
        {'id': 'h3', 'score': 0.8, 'embedding': [0.0, 1.0]}
    ]
    
    # Relevance only (lambda = 1.0)
    res_rel = apply_mmr(hits, lambda_mult=1.0, top_k=2)
    assert res_rel[0]['id'] == 'h1'
    assert res_rel[1]['id'] == 'h2'
    
    # Balanced (lambda = 0.5)
    # h1 is picked first. Then h2 similarity to h1 is 1.0 -> mmr_score = 0.5*0.5 - 0.5*1.0
    # h3 similarity to h1 is 0.0 -> mmr_score = 0.5*0 - 0.5*0.0 = 0
    # h3 should beat h2 because h2 gets penalized heavily for redundancy
    res_div = apply_mmr(hits, lambda_mult=0.5, top_k=2)
    assert res_div[0]['id'] == 'h1'
    assert res_div[1]['id'] == 'h3'
