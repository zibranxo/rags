"""
CRAG evaluator verification script.

Modes:
  --mode accuracy       Evaluate a real saved CRAG checkpoint on a held-out JSONL slice.
  --mode fallback-smoke Verify pipeline fallback transitions & retry cap = 1 (mocked evaluator).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.crag.evaluator_model import CRAGEvaluator
from src.crag.train_evaluator import LABEL2ID, load_crag_records
from src.generation.llm_client import LLMResponse
from src.pipeline import RAGPipeline


def run_accuracy_eval(model_path: str, data_path: str, out_path: str) -> dict:
    """Evaluate real trained weights against a labeled CRAG JSONL file."""
    records = load_crag_records(data_path)
    evaluator = CRAGEvaluator(model_path=model_path, strict=True)

    y_true = []
    y_pred = []
    for rec in records:
        y_true.append(LABEL2ID[rec["label"]])
        pred_label = evaluator.evaluate(rec["query"], rec["chunk_text"])
        y_pred.append(LABEL2ID[pred_label])

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=["Correct", "Ambiguous", "Incorrect"],
        output_dict=True,
        zero_division=0,
    )

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_path": model_path,
        "data_path": data_path,
        "num_samples": len(records),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "labels": ["Correct", "Ambiguous", "Incorrect"],
        "confusion_matrix": cm,
        "classification_report": report,
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def run_fallback_smoke() -> None:
    """Verify Ambiguous -> expand_to_parent and Incorrect -> broaden -> abstain (retry cap = 1)."""
    print("Testing CRAG Fallback Logic (smoke test, mocked evaluator)...")

    import src.ingestion.embedder as embedder

    class MockLLMClient:
        provider = "mock"

        def _default_model(self):
            return "mock"

        def generate(self, system_prompt, user_prompt, **kwargs):
            return LLMResponse(text="This is a mocked answer for the test query.", provider="mock", model="mock")

    class MockCollection:
        def query(self, *args, **kwargs):
            return {
                "ids": [["chunk1", "chunk2", "chunk3", "chunk4", "chunk5"]],
                "distances": [[0.1, 0.2, 0.3, 0.4, 0.5]],
                "documents": [["text1", "text2", "text3", "text4", "text5"]],
                "metadatas": [[{"paper_id": "1", "page_num": 1, "is_parent": False, "parent_id": "parent1"} for _ in range(5)]],
                "embeddings": [[[] for _ in range(5)]],
            }

        def count(self):
            return 5

        def get(self, ids, **kwargs):
            if "parent1" in ids:
                return {
                    "ids": ids,
                    "documents": ["PARENT EXPANDED TEXT"],
                    "metadatas": [{"paper_id": "1", "page_num": 1, "is_parent": True, "parent_id": ""}],
                    "embeddings": [],
                }
            return {
                "ids": ids,
                "documents": [f"text for {i}" for i in ids],
                "metadatas": [{"paper_id": "1", "page_num": 1, "is_parent": False, "parent_id": "parent1"} for _ in ids],
                "embeddings": [[0] for _ in ids],
            }

    class MockBM25:
        def get_scores(self, *args, **kwargs):
            return [1.0, 0.5]

    pipeline = RAGPipeline(use_crag=False)
    mock_llm = MockLLMClient()
    pipeline.llm_client = mock_llm
    pipeline.generator.llm = mock_llm
    pipeline.collection = MockCollection()
    pipeline.bm25_index = MockBM25()
    pipeline.bm25_id_map = ["chunk1", "chunk2"]
    pipeline.use_crag = True

    orig_embed = embedder.embed_texts
    embedder.embed_texts = lambda texts, **kw: np.zeros((len(texts), 1024))
    try:
        class MockAmbiguous:
            loaded = True

            def evaluate(self, query, text):
                return "Ambiguous"

        pipeline.crag_evaluator = MockAmbiguous()
        resp1 = pipeline.query("Test Ambiguous")
        assert resp1.pipeline_context.get("crag_action") == "expanded_to_parent"
        print(f"Ambiguous -> action={resp1.pipeline_context.get('crag_action')} [OK]")

        class MockIncorrect:
            loaded = True
            calls = 0

            def evaluate(self, query, text):
                self.calls += 1
                return "Incorrect"

        mock_inc = MockIncorrect()
        pipeline.crag_evaluator = mock_inc
        resp2 = pipeline.query("Test Incorrect")
        assert resp2.pipeline_context.get("crag_action") == "broadened_retrieval"
        assert resp2.confidence_flag == "red"
        assert mock_inc.calls == 2, f"Expected 2 CRAG calls (initial + 1 retry), got {mock_inc.calls}"
        print(f"Incorrect -> action={resp2.pipeline_context.get('crag_action')}, calls={mock_inc.calls}, flag={resp2.confidence_flag} [OK]")
    finally:
        embedder.embed_texts = orig_embed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CRAG evaluator accuracy or fallback logic.")
    parser.add_argument("--mode", choices=["accuracy", "fallback-smoke"], default="fallback-smoke")
    parser.add_argument("--model-path", default="models/crag_evaluator")
    parser.add_argument("--data-path", default="data/crag_bootstrap.jsonl")
    parser.add_argument("--out", default="eval/crag_eval_results.json")
    args = parser.parse_args()

    if args.mode == "accuracy":
        run_accuracy_eval(args.model_path, args.data_path, args.out)
    else:
        run_fallback_smoke()


if __name__ == "__main__":
    main()
