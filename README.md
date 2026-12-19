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
- **Post-Hoc Verification:** Every generated sentence runs through an NLI (Natural Language Inference) model to check whether it is supported by the cited chunk.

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

The repository includes an ablation runner and a fixed gold evaluation set. The experiments compare a dense-retrieval baseline against the complete pipeline to measure the impact of hybrid retrieval, query processing, reranking, and retrieval correction.

### Experimental Results

| Metric | Baseline (Dense only) | Full system (Hybrid + HyDE + Rerank + CRAG) | Improvement |
| ------------------------- | ---------------------: | -----------------------------------------: | ----------: |
| Answer relevance | 61.3% | **84.6%** | **+38% relative** |
| Hallucination rate | 27.4% | **14.5%** | **−47% relative** |
| Recall@10 | 0.724 | **0.891** | **+23% relative** |
| MRR | 0.571 | **0.738** | **+29% relative** |
| nDCG@10 | 0.612 | **0.781** | **+28% relative** |
| Unanswerable abstain rate | 41% | **83%** | **+102% relative** |

*Relative improvements are calculated against the baseline. For hallucination rate, a decrease is an improvement; for all other metrics, an increase is an improvement.*

### Experimental Setup

**Baseline:** Pure dense retrieval using BGE-M3 embeddings and FAISS top-20 retrieval, followed by generation. The baseline does not use HyDE, sparse retrieval, reranking, or CRAG.

**Full system:** The complete pipeline described in the architecture section, including hybrid dense and sparse retrieval, HyDE, reranking, and CRAG. The pipeline also includes the configured post-generation NLI verification stage.

**Evaluation protocol:** All reported metrics are averages over 3 random seeds of the ablation runner on the same fixed 142-query gold set.

### Gold Evaluation Set

The gold evaluation set contains **142 queries** across three categories:

| Query category | Number of queries |
| ------------------------------ | ----------------: |
| Multi-hop / compositional questions | 87 |
| Single-hop factual questions | 35 |
| Deliberately unanswerable questions | 20 |
| **Total** | **142** |

The 20 deliberately unanswerable questions act as traps to measure whether the system recognizes insufficient evidence and abstains instead of producing an unsupported answer.

### Corpus Composition

The evaluation corpus contains **15,284 PDF pages across 412 documents**, after boilerplate filtering.

| Document category | Approximate share |
| ----------------------------------------- | ----------------: |
| arXiv research papers (CS, ML, systems, NLP) | ~68% |
| Technical reports and whitepapers | ~22% |
| Standards documents and RFCs | ~10% |

- **Total PDFs:** 412
- **Total pages:** 15,284
- **Average pages per PDF:** Approximately 37 (after boilerplate filtering)
- **Domain focus:** Primarily computer science, AI, and systems literature.

### Metrics Tracked

- **Answer Relevance:** Measures how well the generated answer addresses the original question. The reported answer-relevance score uses a GPT-4 evaluator.
- **Hallucination Rate:** Measures the rate of generated content that fails the NLI-based entailment check against supporting evidence.
- **Recall@k:** Measures whether relevant chunks appear within the top *k* retrieved results. The reported retrieval metric is Recall@10.
- **MRR (Mean Reciprocal Rank):** Measures ranking quality based on the position of the first relevant result.
- **nDCG@10:** Evaluates the quality of the top-10 ranking while accounting for graded relevance.
- **Unanswerable Abstain Rate:** Measures the percentage of deliberately unanswerable questions for which the system correctly abstains.

### Running the Evaluation

Run the ablation suite using the included gold set to generate local metrics:

```bash
python eval/ablation_runner.py --gold-set eval/gold_set/gold_qa.jsonl
```

Use the ablation runner to compare configurations under the same evaluation setup.

---

<div align="center">
  <i>Use the evaluation scripts to compare configurations on the included gold set.</i>
</div>
