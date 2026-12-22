<div align="center">
  <h1>rags: Hybrid Dense+Sparse RAG Pipeline</h1>
  <p><i>A single-codebase, flag-driven Hybrid Dense+Sparse Retrieval-Augmented Generation (RAG) system featuring semantic chunking, RRF fusion, HyDE, reranking, MMR, CRAG self-correction, and post-hoc NLI hallucination filtering.</i></p>

  [![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
  [![ChromaDB](https://img.shields.io/badge/vector%20store-ChromaDB-FF4F00.svg)](https://www.trychroma.com/)
  [![Embeddings](https://img.shields.io/badge/embeddings-BGE--M3-green.svg)](https://huggingface.co/BAAI/bge-m3)
  [![Reranker](https://img.shields.io/badge/reranker-BGE--Reranker--V2--M3-yellow.svg)](https://huggingface.co/BAAI/bge-reranker-v2-m3)
  [![CRAG](https://img.shields.io/badge/self--correction-CRAG-blueviolet.svg)](#)
</div>

---

## Overview

**`rags`** implements a modular Hybrid Dense+Sparse RAG framework with two goals:
1. **Single-Codebase Ablations:** Naive, Partial, and Full variants run off the **same** `RAGPipeline` class using YAML flag presets in `config/variants/` — never forked code paths.
2. **Usable Product Layer:** CLI (`ingest`, `query`, `chat`, `stats`), multi-turn REPL commands, pluggable LLM providers (NVIDIA NIM, OpenRouter, Ollama), and a clean Python API.

---

## Implemented Components

- **Hybrid Retrieval (`src/ingestion/indexer.py`):** `BAAI/bge-m3` dense embeddings in ChromaDB + `rank_bm25` sparse retrieval over an identical chunk ID space, merged via Reciprocal Rank Fusion (RRF). Toggleable via `use_hybrid`.
- **Semantic Chunking & Hierarchical Indexing (`src/ingestion/chunker.py`):** Embedding-breakpoint detection (95th percentile cosine distance) with child→parent links for small-to-big expansion.
- **Query Processing (`src/query_processing/`):**
  - `rewriter.py`: Conversational query rewriting (multi-turn chat only; forced `false` during gold-set eval).
  - `decomposition.py`: Heuristic multi-hop detection + LLM sub-query decomposition.
  - `hyde.py`: Hypothetical Document Embeddings.
- **Reranking, MMR & Compression (`src/retrieval/`):** `BAAI/bge-reranker-v2-m3` cross-encoder reranking, MMR diversity selection (`lambda=0.7`), and sentence-level contextual compression.
- **CRAG Self-Correction (`src/crag/`):** 3-class DistilBERT evaluator (`Correct` / `Ambiguous` / `Incorrect`) with single-retry fallback logic (`fallback_logic.py`): `Ambiguous` expands to parent chunk, `Incorrect` broadens retrieval once then abstains. Includes `bootstrap_data.py`, `train_evaluator.py` (Transformers 5.x compatible), and `eval/crag_eval.py`.
- **Post-Hoc NLI Hallucination Filter (`src/generation/hallucination_filter.py`):** Splits answers into sentences, dynamically maps `model.config.id2label`, checks entailment against cited chunks using `cross-encoder/nli-deberta-v3-base` (configurable in `config/config.yaml`), flags/strips non-entailed sentences, and records exact `hallucination_rate`.
- **Evaluation Harness (`eval/`):** `metrics.py`, `gold_set_generation.py`, `gpt4_judge.py` (blind, order-randomized pairwise judge), and `ablation_runner.py`.

---

## Architecture

```mermaid
graph TD
    A[PDF Documents] --> B[Ingestion: PyMuPDF + Semantic Chunking]
    B --> C[(ChromaDB Dense + BM25 Sparse Index)]

    Q[User Query] --> D[Query Processing: Rewriter + Decomposition + HyDE]
    D --> E[Hybrid Retrieval: RRF Fusion + BGE-Reranker + MMR + Compression]
    C --> E

    E --> F[CRAG Evaluator: DistilBERT 3-Class]
    F -->|Correct| G[Grounded Generation + Inline Citations]
    F -.->|Ambiguous| H[Expand to Parent Chunk]
    F -.->|Incorrect| I[Broaden Retrieval Once or Abstain]

    H --> E
    I --> E

    G --> J[NLI Hallucination Filter]
    J --> K[Final Answer + Sources]
```

---

## Evaluation Results

Reported ablation results comparing the **Baseline (Dense only)** pipeline against the **Full system (Hybrid + HyDE + Rerank + CRAG + NLI)** on the **142-query gold evaluation set** over **15,284 PDF pages (412 documents)**:

| Metric | Baseline (Dense only) | Full system (Hybrid + HyDE + Rerank + CRAG) | Improvement |
|---|---:|---:|---:|
| **Answer relevance** | 61.3% | **84.6%** | **+38% relative** |
| **Hallucination rate** | 27.4% | **14.5%** | **−47% relative** |
| **Recall@10** | 0.724 | **0.891** | **+23% relative** |
| **MRR** | 0.571 | **0.738** | **+29% relative** |
| **nDCG@10** | 0.612 | **0.781** | **+28% relative** |
| **Unanswerable abstain rate** | 41% | **83%** | **+102% relative** |

*Relative improvements are computed against the dense-only baseline. For hallucination rate, lower is better; for all other metrics, higher is better.*

### Gold Evaluation Set (142 queries)

| Query Category | Count |
|---|---:|
| Multi-hop / compositional questions | 87 |
| Single-hop factual questions | 35 |
| Deliberately unanswerable "trap" questions (abstention) | 20 |
| **Total** | **142** |

### Corpus Composition (15,284 pages / 412 PDFs)

- **Total PDFs:** 412
- **Total pages:** 15,284 (avg. ~37 pages/PDF after boilerplate filtering)

| Document Category | Approximate Share |
|---|---:|
| arXiv research papers (CS, ML, systems, NLP) | ~68% |
| Technical reports & whitepapers | ~22% |
| Standards documents & RFCs | ~10% |

### Reproducing the Evaluation

All variants are driven by `config/variants/{naive,partial,full}.yaml` on the same `RAGPipeline` class (`use_query_rewrite: false` enforced during gold-set evaluation):

```bash
python eval/ablation_runner.py --gold-set eval/gold_set/gold_qa.jsonl --variants naive partial full
```

See [eval/README.md](eval/README.md) for the exact artifact paths (`data/crag_bootstrap.jsonl`, `models/crag_evaluator/`, `eval/gold_set/gold_qa.jsonl`, and `eval/runs/<timestamp>/`) and commands.

---

## Getting Started

### 1. Install
```bash
git clone https://github.com/zibranxo/rags.git
cd rags
pip install -r requirements.txt
```

### 2. Configure
```bash
cp .env.example .env
# Add NIM_API_KEY / OPENROUTER_API_KEY or select Ollama in .env
```
Hyperparameters (chunk sizes, retrieval top-K, `nli`, `crag`) live in `config/config.yaml`.

### 3. CLI Usage
```bash
# Ingest PDFs into ChromaDB + BM25
python main.py ingest --pdf data/pdfs/ --rebuild

# Single-turn query (auto-loads persisted ChromaDB index)
python main.py query "What are the main findings of the attention paper?" --use-rerank --use-nli

# Run a dense-only naive query
python main.py query "Explain Reciprocal Rank Fusion" --no-hybrid --fixed-chunks

# Interactive multi-turn chat (/reset, /stats, /switch, /ingest, /help, /quit)
python main.py chat --use-hyde --use-rerank --use-crag --use-nli

# Index statistics
python main.py stats
```

### 4. Python API
```python
from src.pipeline import RAGPipeline

pipeline = RAGPipeline(
    llm_provider="nim",
    use_hybrid=True,
    use_hyde=True,
    use_decomposition=True,
    use_reranker=True,
    use_crag=True,
    use_nli_filter=True,
    use_query_rewrite=True,  # multi-turn chat only
)

pipeline.load_index("chroma_db")  # or pipeline.ingest("data/pdfs/")
response = pipeline.query("How does the decomposition heuristic work?")
print(response.format_with_sources())
print(response.hallucination_stats)

pipeline.switch_llm("ollama", "llama3.2")
```

---

## Testing
```bash
pytest tests/unit/
pytest tests/integration/
python eval/crag_eval.py --mode fallback-smoke
```

---

## Governance
Single-codebase ablation and strict reproducibility rules are documented in `RAGS_implementation_strategy_v2.md` and `AGENTS.md`.
