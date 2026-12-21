# Evaluation & Artifact Drop-In Guide

This directory contains the reproducible evaluation harness for `rags`. All ablation variants run off the **single** `RAGPipeline` class using YAML presets in `config/variants/` (`use_query_rewrite: false` enforced by `ablation_runner.py`).

## Modules

- `metrics.py` — Exact formulas for `Recall@k`, `MRR`, `nDCG@10`, `hallucination_rate`, `unanswerable_trap_rate`, and `p50`/`p95` latency (with optional `parent_to_children` granularity normalization).
- `gold_set_generation.py` — Stratified gold QA builder (40% `single_hop`, 30% `multi_hop`, 15% `comparison`, 15% `unanswerable`), ≥15% manual verification export, and disjoint CRAG-train vs. final-eval ID splitter.
- `gpt4_judge.py` — Blind, order-randomized pairwise judge (defaults to OpenRouter `openai/gpt-4o`, seeded 50/50 swap, unblinds only during tally).
- `ablation_runner.py` — Drives `RAGPipeline` across `config/variants/{naive,partial,full}.yaml`, runs the same NLI model across all variants for apples-to-apples hallucination rates, and emits timestamped outputs under `eval/runs/<YYYYMMDD_HHMMSS>/`.
- `crag_eval.py` — `--mode accuracy` evaluates real weights in `models/crag_evaluator/` on a held-out JSONL slice; `--mode fallback-smoke` checks fallback transitions and retry cap = 1.

## Drop-In Paths for Artifacts Generated on Another Machine

If you ran corpus indexing, CRAG training, or the ablation suite on another device, copy the real outputs to these exact paths:

| Artifact | Path | Format / Notes |
|---|---|---|
| CRAG training pairs | `data/crag_bootstrap.jsonl` | JSONL with `{query, chunk_id, paper_id, chunk_text, label}` |
| Trained CRAG weights | `models/crag_evaluator/` | HF directory (`config.json`, `model.safetensors`/`pytorch_model.bin`, tokenizer files, `model_card.json`) — recommend Git LFS or HF Hub link + SHA256 |
| CRAG held-out metrics | `eval/crag_eval_results.json` | Output of `src/crag/train_evaluator.py` or `eval/crag_eval.py --mode accuracy` |
| Gold QA set | `eval/gold_set/gold_qa.jsonl` | JSONL with `{qid, question, type, gold_answer, gold_chunk_ids, answerable, paper_ids, verified}` |
| Verification sample | `eval/gold_set/verification_sample.jsonl` | Stratified ≥15% human-checked slice |
| Disjoint split IDs | `eval/gold_set/crag_train_ids.json`, `eval_ids.json` | Zero-overlap ID lists |
| Ablation run outputs | `eval/runs/<timestamp>/` | `config_snapshot.json`, `predictions_<variant>.jsonl`, `judge_verdicts.jsonl`, `summary.json`, `ablation_report.md` |

## Commands

```bash
# Bootstrap CRAG labels from ChromaDB
python src/crag/bootstrap_data.py --num-chunks 50 --out-file data/crag_bootstrap.jsonl

# Fine-tune DistilBERT 3-class CRAG evaluator (Transformers 5.x compatible)
python src/crag/train_evaluator.py --data-path data/crag_bootstrap.jsonl --model-out models/crag_evaluator

# Evaluate real CRAG checkpoint on held-out slice
python eval/crag_eval.py --mode accuracy --model-path models/crag_evaluator --data-path data/crag_bootstrap.jsonl

# Generate stratified gold QA set & disjoint CRAG split
python eval/gold_set_generation.py --total 250 --out-file eval/gold_set/gold_qa.jsonl
python eval/gold_set_generation.py --out-file eval/gold_set/gold_qa.jsonl --export-verification-sample
python eval/gold_set_generation.py --out-file eval/gold_set/gold_qa.jsonl --split-crag

# Run full single-codebase ablation (Naive vs Partial vs Full)
python eval/ablation_runner.py --gold-set eval/gold_set/gold_qa.jsonl --variants naive partial full
```
