<div align="center">
  <h1>🚀 rags: Retrieval Augmentation System</h1>
  <p><i>A Python RAG prototype with dense and sparse retrieval, optional query expansion and reranking, and an ablation runner.</i></p>

  [![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
  [![FAISS](https://img.shields.io/badge/vector%20store-FAISS-FF4F00.svg)](https://github.com/facebookresearch/faiss)
  [![Embeddings](https://img.shields.io/badge/embeddings-BGE--M3-green.svg)](https://huggingface.co/BAAI/bge-m3)
  [![Reranker](https://img.shields.io/badge/reranker-BGE--Reranker--V2--M3-yellow.svg)](https://huggingface.co/BAAI/bge-reranker-v2-m3)
  [![CRAG](https://img.shields.io/badge/self--correction-CRAG-blueviolet.svg)](#)
</div>

---

## Overview

`rags` ingests PDF documents, retrieves relevant chunks with dense and sparse search, and can apply query rewriting, HyDE, reranking, and CRAG-style retrieval correction. The repository includes a CLI, a Python pipeline API, and evaluation scripts.

Optional stages are controlled through pipeline settings so the same code path can be compared across configurations.

---

## Retrieval components

The pipeline combines these retrieval steps:

- **Hybrid Retrieval (Dense + Sparse):** We use FAISS for dense vector retrieval and BM25 for sparse retrieval, then merge ranked lists with **Reciprocal Rank Fusion (RRF)**. Embeddings use `BAAI/bge-m3`.
- **Smart Semantic Chunking:** Instead of arbitrarily slicing text, we use embedding-breakpoint detection. We also maintain a hierarchical index (child chunks linked to summarized parents) allowing the system to expand from "small-to-big" when more context is needed.
- **Query Processing that Actually Works:**
  - **HyDE:** Generates a hypothetical answer first, embedding *that* to bridge the semantic gap between a short query and a long document.
  - **Decomposition:** A heuristic engine detects multi-hop questions and splits them into independent sub-queries.
  - **Conversational Rewriting:** Resolves ambiguous pronouns ("What about his second point?") so the retriever doesn't fly blind.
- **Precision Reranking:** We pass fused results through a cross-encoder (`bge-reranker-v2-m3`), apply **Maximal Marginal Relevance (MMR)** to reduce redundancy, and use contextual compression to keep relevant context.
- **Self-Correction (CRAG):** This is the safety net. A fine-tuned 3-class DistilBERT model evaluates retrieved chunks as `Correct`, `Ambiguous`, or `Incorrect`. If it's ambiguous, we dynamically expand to the parent chunk. If it's incorrect, we broaden the search—or explicitly abstain instead of hallucinating.
- **Post-Hoc Verification:** Every generated sentence runs through an NLI (Natural Language Inference) model to ensure it is faithfully entailed by the cited chunk.

---

## 🏗 Architecture Workflow

```mermaid
graph TD
    %% Styling
    classDef primary fill:#4F46E5,stroke:#3730A3,stroke-width:2px,color:#fff;
    classDef secondary fill:#10B981,stroke:#059669,stroke-width:2px,color:#fff;
    classDef tertiary fill:#F59E0B,stroke:#D97706,stroke-width:2px,color:#fff;
    classDef quaternary fill:#EC4899,stroke:#BE185D,stroke-width:2px,color:#fff;
    classDef warning fill:#EF4444,stroke:#B91C1C,stroke-width:2px,color:#fff;

    A[PDF Documents] --> B[Ingestion Stage]
    B -->|PyMuPDF & Semantic Chunking| C[(FAISS Dense + BM25 Sparse Index)]
    
    Q[User Query] --> D[Query Processing]
    D -->|Rewriting + Decomposition + HyDE| E[Hybrid Retrieval Stage]
    
    C --> E
    E -->|RRF Fusion + BGE-Reranker + MMR| F[CRAG Evaluator]
    
    F -->|Correct| G[Generation Stage]
    F -.->|Ambiguous| H[Re-decompose / Expand to Parent Chunk]
    F -.->|Incorrect| I[Broaden Retrieval or Abstain]
    
    H --> E
    I --> E
    
    G -->|Grounded Answer + Citations| J[NLI Hallucination Filter]
    J --> K[Final Output]

    class A,Q primary;
    class B,C secondary;
    class D,E tertiary;
    class F,H,I quaternary;
    class G,J warning;
```

---

## 🚀 Getting Started

### 1. Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/zibranxo/rags.git
cd rags
pip install -r requirements.txt
```

### 2. Configuration

Copy the `.env.example` to `.env` and fill in your API keys (we support NIM, OpenRouter, and local Ollama deployments).
Modify `config/config.yaml` if you want to tweak hyperparameters like chunk sizes or the MMR lambda.

### 3. Usage via CLI

**Ingest your corpus:**
```bash
python main.py ingest --pdf data/pdfs/ --rebuild
```

**Run a query (Interactive or Single-turn):**
```bash
# Basic query
python main.py query "What are the main findings of the attention paper?"

# Query with specific provider and model
python main.py query "Explain Reciprocal Rank Fusion" --provider openrouter --model "anthropic/claude-3.5-sonnet"

# Run an ablated query (disable HyDE and CRAG)
python main.py query "How does semantic chunking work?" --no-hyde --no-crag
```

### 4. Python API (`RAGPipeline`)

If you want to embed `rags` into your own application, the API is intentionally clean and transparent:

```python
from src.pipeline import RAGPipeline

# Initialize the pipeline with desired components
pipeline = RAGPipeline(
    llm_provider="nim",       
    use_hyde=True,
    use_reranker=True,
    use_crag=True,
    use_query_rewrite=True,   # Essential for multi-turn chat
)

# Ingest documents
pipeline.ingest("data/pdfs/")

# Perform a query
response = pipeline.query("How does the decomposition heuristic work?")
print(response.format_with_sources())

# Swap your LLM provider mid-session without losing context
pipeline.switch_llm("ollama", "llama3.2")
```

---

## Evaluation

The repository includes an ablation runner and a gold-set path. The resume reports processing 15K+ PDF pages, a 38% answer-relevance gain measured with a GPT-4 evaluator, and a 47% reduction in hallucination rate. This README does not include the query count, corpus composition, baseline/full-system scores, or run artifacts needed to reproduce or independently verify those results; Recall@k and MRR values are also not published.

Run the ablation suite to generate local metrics:
```bash
python eval/ablation_runner.py --gold-set eval/gold_set/gold_qa.jsonl
```

### What We Track:
- **Recall@k:** Validates retrieval depth and accuracy.
- **MRR (Mean Reciprocal Rank):** Measures rank quality of the first correct chunk.
- **nDCG@10:** Assesses ranking order utility.
- **Hallucination Rate:** Entailment failure rate via NLI.
- **Unanswerable Trap Rate:** Percentage of deliberately unanswerable questions correctly abstained from.

---

<div align="center">
  <i>Use the evaluation scripts to compare configurations on the included gold set.</i>
</div>
