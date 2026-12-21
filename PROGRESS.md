# RAGS Project Progress

## Phase 0: Baseline dense-only RAG pipeline
- **Date**: 2026-07-06
- **What was built**: Baseline pipeline with fixed-size chunking (1024 tokens), `bge-m3` dense embeddings, ChromaDB vector store, and LLM text generation via NVIDIA NIM/OpenRouter.
- **Verification Command**: `python -m pytest tests/unit/`
- **Output**: 
  ```text
  ====================== 11 passed, 18 warnings in 17.69s =======================
  ```

## Phase 1: Semantic Chunking, Hierarchical Index, Dual BM25/Dense
- **Date**: 2026-07-06
- **What was built**: 
  - Semantic chunking (embedding-based breakpoint detection using 95th percentile).
  - Hierarchical structure (child chunks linked to LLM-generated parent summaries).
  - Dual indexing (Dense ChromaDB + Sparse BM25) with identical ID space mapping.
  - Hybrid retrieval using Reciprocal Rank Fusion (RRF).
  - CLI flag support (`use_semantic_chunking=True/False`) in `RAGPipeline`.
- **Verification Command**: `python -m pytest tests/unit/ tests/integration/`
- **Output**: 
  ```text
  ====================== 11 passed, 18 warnings in 17.69s =======================
  ```

## Phase 2: RRF (Reciprocal Rank Fusion) and Hybrid Retrieval
- **Date**: 2026-07-06
- **What was built**: 
  - True RRF formula ($1/(k + rank)$) implementation across Dense (ChromaDB) and Sparse (BM25) modalities.
  - Split retrieval parameters explicitly into `candidate_k` (depth per modality) and `fused_top_n` (final fused output size).
  - Empty-modality fallback tested (graceful degradation to one active modality).
  - Runtime assertions to ensure fused output chunk_ids resolve to valid metadata.
- **Verification Command 1**: `python eval/test_rrf_queries.py` (Manual validation of query distribution)
- **Output 1**: Validated that `1706.03762` and `2005.11401` return sane dense vs sparse overlaps and get properly bumped via RRF.
- **Verification Command 2**: `python -m pytest tests/`
- **Output 2**:
  ```text
  ====================== 12 passed, 18 warnings in 19.68s =======================
  ```

## Phase 3: Query Processing (Decomposition, HyDE, Rewriting)
- **Date**: 2026-07-07
- **What was built**:
  - Query decomposition heuristic (`is_multi_hop`) with regex matching `\b(compare|difference between|differences between|versus)\b|\bvs\b\.?`.
  - Conversation history rewriter (`rewrite_query`) to resolve pronouns and context.
  - Hypothetical Document Embeddings (`generate_hyde_passage`) to surface semantic chunks using zero-shot generation.
  - Integrated into `RAGPipeline.query` in order: `Rewriter -> Decomposition -> HyDE`, gated by flags (`use_query_rewrite`, `use_decomposition`, `use_hyde`).
  - LLM calls implement graceful fallbacks on API/auth errors or refusals (e.g., returning the raw query or empty string).
- **Verification Command 1**: `python eval/test_decomposition_heuristic.py`
- **Output 1**: Multi-hop Recall 94% (15/16), Single-hop FPR 0% (0/15).
- **Verification Command 2**: `python eval/test_chained_pipeline.py`
- **Output 2**: Executed successfully, gracefully degraded due to missing API keys while logging attempts.
- **Verification Command 3**: `pytest tests/`
- **Output 3**: 12/12 passed (19.81s).

## Phase 4: Advanced Retrieval (Reranker, MMR, Contextual Compression)
- **Date**: 2026-07-07
- **What was built**:
  - BGE Reranker integration (`bge-reranker-v2-m3`) with batching to refine hybrid retrieval results.
  - Maximal Marginal Relevance (MMR) diversification (`lambda=0.7`) to reduce redundancy in retrieved top-K.
  - Contextual compression for sentence-level filtering to ensure higher density of relevant information per token.
- **Verification Command 1**: `python eval/test_phase4.py`
- **Output 1**: Validated pipeline logic against 2 local PDFs (attention/RAG papers).
- **Verification Command 2**: `pytest tests/`
- **Output 2**: 12/12 passed (82.88s).

## Phase 5: CRAG Evaluator (Correct/Ambiguous/Incorrect)
- **Date**: 2026-07-07 (status corrected 2026-12-22)
- **Status on this checkout**: Code implemented; **training data (`data/crag_bootstrap.jsonl`) is 0 bytes and `models/crag_evaluator/` is not present on this checkout** (experiments run on another device; awaiting artifact drop-in).
- **What was built**:
  - `bootstrap_data.py`: Generates 3-class `(query, chunk, label)` pairs via LLM.
  - `train_evaluator.py`: Fine-tunes a DistilBERT 3-class classifier with metrics and confusion matrix.
  - `evaluator_model.py`: Wraps the DistilBERT model to classify chunk relevance.
  - Pipeline Fallbacks:
    - **Ambiguous**: Automatically expands to the parent chunk.
    - **Incorrect**: Broadens retrieval once (`candidate_k=40`), then abstains if still insufficient.
    - **Hard cap**: Retries explicitly capped at 1 to prevent latency loops.
- **Verification Command**: `python eval/crag_eval.py`
- **Output**: Fallback-logic smoke test only (mocked evaluator); held-out classifier accuracy = `"status": "not_yet_measured"` on this checkout.

## Remediation Pass (2026-12-22 — Code & Pipeline Implementation Only)
- **Scope**: Implemented all missing modules, bug fixes, CLI commands, configs, eval harness scripts, and tests without re-running experiments or fabricating metrics.
- **Changes**:
  - Repaired `.gitignore`; untracked `.env`, `chroma_db/`, `logs/rags.log`, and `*.pyc` (local files preserved).
  - Fixed Phase 3 `LLMResponse.answer` → `LLMResponse.text` bug in `decomposition.py`, `hyde.py`, `rewriter.py`, and their unit tests.
  - Added `use_hybrid` flag and `load_existing_index()` for single-codebase `Naive` vs `Partial` vs `Full` runs.
  - Implemented `src/generation/hallucination_filter.py` (NLI entailment filter) and wired `use_nli_filter` into `RAGPipeline` and `config/config.yaml`.
  - Hardened CRAG pipeline (`bootstrap_data.py` flush/resume/CLI, `train_evaluator.py` Transformers 5.x `eval_strategy` + grouped split + metrics/model card, `evaluator_model.py` `strict` mode + `predict_with_scores()`, `fallback_logic.py`, dual-mode `eval/crag_eval.py`).
  - Completed `main.py` interactive CLI (`ingest`, `query` auto-load, `chat` REPL with `/reset`, `/stats`, `/switch`, `/ingest`, `/help`, `/quit`, `stats`).
  - Added `config/variants/{naive,partial,full}.yaml` (`use_query_rewrite: false`), `eval/metrics.py`, `eval/gold_set_generation.py`, `eval/gpt4_judge.py`, `eval/ablation_runner.py`, and `eval/README.md`.
- **Verification**: Full `pytest tests/` + `python eval/crag_eval.py --mode fallback-smoke`. Real corpus metrics remain `"status": "not_yet_measured"` on this checkout pending drop-in of artifacts from the other device.
